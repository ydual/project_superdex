/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Finite-difference checks of back-propagation through soft actors: a block thrown with an initial
// velocity or placed with a displacement, in the air, sliding on a static plane, or sliding on a
// soft slab with an IMLS collider. The loss is a weighted sum of the block's final node
// positions.

#include "mochi_differentiable_deformable_test_utils.h"
#include "mochi_differentiable_friction_anchor_test_utils.h"

#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_physics/mochi_physics_experimental.h>

#include <algorithm>
#include <cmath>
#include <tuple>
#include <utility>
#include <vector>

using namespace mochi;
using namespace mochi::diffsim;
using namespace mochi::experimental;

// The finite-difference tolerances below assume double precision.
#if MOCHI_USE_DOUBLE_PRECISION

namespace {

using test::Rollout;

class SoftGradient : public test::DeformableGradientTest {
 public:
  // A box of the given size divided into cells[0] x cells[1] x cells[2] cubes, with its lowest
  // corner at corner, rotated about it, with velocity-regularized friction, and optionally an IMLS
  // collider.
  Actor* CreateBlock(
      Int3 cells,
      Real3 size,
      Real3 corner,
      bool imls = false,
      real youngsModulus = 1e5_r,
      Quaternion rotation = Quaternion::Identity()) {
    auto&& [coordinates, connectivity] = UniformCubeTetMeshData(cells, size);
    SoftActorParams params;
    params.name = "Block";
    params.shape = _mochiContext->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), test::ExpectOK{});
    params.material.density = 1000_r;
    params.material.type = SoftMaterialType::NeoHookean;
    params.material.neoHookean.youngsModulus = youngsModulus;
    params.material.neoHookean.poissonRatio = 0.3_r;
    params.worldFromLocal.SetTranslation(corner);
    params.worldFromLocal.SetRotation(rotation);
    params.contact.coulombFrictionCoefficient = 0.5_r;
    params.contact.preferElastoPlasticFriction = false;
    ExperimentalSoftActorParams experimentalParams;
    // Other actors detect contact with soft actors that have a collider, which the IMLS surface
    // replaces.
    experimentalParams.colliderType = imls ? ColliderType::Sdf : ColliderType::None;
    Actor* block = CreateSoftActor(_scene, params, experimentalParams, test::ExpectOK{});
    if (imls) {
      real const cellSize = std::min({size[0] / cells[0], size[1] / cells[1], size[2] / cells[2]});
      EnableImlsCollider(block, ImlsColliderParams{.radius = 2.5_r * cellSize}, test::ExpectOK{});
    }
    block->RegisterQueryAndCompute(QueryType::NodePositions, test::ExpectOK{});
    RecenteringParams recentering = block->GetRecenteringParams();
    recentering.useRecentering = false;
    block->SetRecenteringParams(recentering, test::ExpectOK{});
    return block;
  }

  // A block with an IMLS collider thrown at another, without gravity, which it strikes with a
  // glancing blow and sets spinning in 40 steps: the target, the thrown block, and the rollout of
  // the thrown block's initial velocity.
  std::tuple<Actor*, Actor*, Rollout> GlancingBlow() {
    _scene->SetGravity(Real3{});
    Actor* target = CreateBlock(
        Int3{3, 3, 3},
        Real3{0.09_r, 0.09_r, 0.09_r},
        Real3{0.005_r, 0_r, 0_r},
        true,
        1e5_r,
        Quaternion::FromRotationVector(Real3{0.1_r, 0.3_r, 0.05_r}));
    Actor* block = CreateBlock(
        Int3{3, 3, 3},
        Real3{0.09_r, 0.09_r, 0.09_r},
        Real3{-0.095_r, 0.02_r, 0.05_r},
        true,
        1e5_r,
        Quaternion::FromRotationVector(Real3{-0.2_r, 0.1_r, 0.15_r}));
    MakeDifferentiable();
    std::vector<real> field(static_cast<size_t>(block->GetNumDofs()), 0_r);
    for (size_t i = 0; i < field.size(); i += 3) {
      field[i] = 0.7_r;
      field[i + 2] = -0.5_r;
    }
    auto rollout = InitialVelocityRollout(block, field);
    rollout.numSteps = 40;
    return {target, block, rollout};
  }

  // A soft C, open toward +x, without gravity, with an IMLS collider with self-contact: a back two
  // cells long and two arms one cell thick, across a gap four cells wide, of cells of 2.5 cm, 8
  // cells long and 2 deep. Its upper arm is swung down at theta times a velocity that grows to 2
  // m/s at its tip, and along z at theta times slide there, onto the lower arm, which it hits after
  // about 5 steps: the samples of each arm collide with the surface of the other, which is farther
  // from them at rest than the exclusion distance. Returns the C and the rollout.
  std::pair<Actor*, Rollout> SetUpSoftC(bool elastoPlastic, real slide);
  // The gap between the free ends of the arms of the C, see its definition.
  real SoftCGap(Actor const* c) const;
  void CheckSoftC(bool elastoPlastic, real slide, bool directInnerSolver = false);
  // The nodes of the free ends of the arms of the C.
  std::vector<int> _softCUpperTip;
  std::vector<int> _softCLowerTip;

  // Sets the velocities of a block at the first step to theta times a field, given per DoF.
  static Rollout InitialVelocityRollout(Actor* block, std::vector<real> field) {
    Rollout rollout;
    rollout.apply = [=](real theta, int step) {
      if (step == 0) {
        std::vector<real> velocities(field);
        for (real& v : velocities) {
          v *= theta;
        }
        block->SetNodeVelocitiesLocal(velocities, test::ExpectOK{});
      }
    };
    rollout.backward = [=](int step) {
      if (step != 0) {
        return 0_r;
      }
      std::vector<real> grad(field.size());
      SetNodeVelocitiesLocalBackward(block, grad, test::ExpectOK{});
      real dot = 0_r;
      for (size_t i = 0; i < field.size(); ++i) {
        dot += grad[i] * field[i];
      }
      return dot;
    };
    return rollout;
  }

  // A uniform velocity field along x, of 1 m/s.
  static std::vector<real> SlideField(Actor const* block) {
    std::vector<real> field(static_cast<size_t>(block->GetNumDofs()), 0_r);
    for (size_t i = 0; i < field.size(); i += 3) {
      field[i] = 1_r;
    }
    return field;
  }

  void Settle(int numSteps) {
    for (int i = 0; i < numSteps; ++i) {
      _scene->Step(kDt);
    }
  }

  // A block on a rigid plate that slides on a frictionless plane, with friction between the block
  // and the plate. The block, or the plate, is launched along x: slowly, the block sticks to the
  // plate; the fast block slides on it, and the block slides on the faster plate until it catches
  // up with it. The friction of the block depends on the poses of the plate at the start and at the
  // end of each step; with elasto-plastic friction, its anchors are in the frame of the plate, whose
  // pose moves them.
  void CheckFrictionOnMovingRigidPlate(bool elastoPlastic) {
    Actor* ground = test::CreateGroundPlane(_mochiContext, _scene);
    ContactParams groundContact = ground->GetContactParams(test::ExpectOK{});
    groundContact.coulombFrictionCoefficient = 0_r;
    ground->SetContactParams(groundContact, test::ExpectOK{});

    auto&& [plateCoordinates, plateConnectivity] =
        UniformCubeTetMeshData(Int3{1, 1, 1}, Real3{0.4_r, 0.02_r, 0.4_r});
    RigidActorParams plateParams;
    plateParams.name = "Plate";
    plateParams.shape = _mochiContext->CreateTetMeshShape(
        Flatten(MakeSpan(plateCoordinates)), Flatten(MakeSpan(plateConnectivity)), test::ExpectOK{});
    plateParams.colliderType = ColliderType::Box;
    plateParams.density = 1000_r;
    plateParams.worldFromLocal.SetTranslation(Real3{-0.2_r, 1e-3_r, -0.2_r});
    plateParams.contact.coulombFrictionCoefficient = 0.5_r;
    plateParams.contact.preferElastoPlasticFriction = elastoPlastic;
    plateParams.contact.preslidingDisplacement = 2e-3_r;
    Actor* plate = _scene->CreateRigidActor(plateParams, test::ExpectOK{});

    Actor* block =
        CreateBlock(Int3{3, 3, 3}, Real3{0.09_r, 0.09_r, 0.09_r}, Real3{-0.06_r, 0.0225_r, -0.03_r});
    ContactParams contact = block->GetContactParams(test::ExpectOK{});
    contact.preferElastoPlasticFriction = true;
    contact.preslidingDisplacement = 2e-3_r;
    block->SetContactParams(contact, test::ExpectOK{});
    MakeDifferentiable();
    auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
    params.verbosity = VerbosityLevel::Silent;
    SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
    Settle(30);

    // The plate launched along x at theta.
    Rollout plateRollout;
    plateRollout.apply = [=](real theta, int step) {
      if (step == 0) {
        plate->SetVelocity(Real3{theta, 0_r, 0_r}, Real3{}, test::ExpectOK{});
      }
    };
    plateRollout.backward = [=](int step) {
      if (step != 0) {
        return 0_r;
      }
      std::vector<real> linear(3);
      std::vector<real> angular(3);
      SetVelocityBackward(plate, linear, angular, test::ExpectOK{});
      return linear[0];
    };

    auto const blockRollout = InitialVelocityRollout(block, SlideField(block));
    StateHandle const start = _scene->CaptureState(test::ExpectOK{});
    MOCHI_DEFER(_scene->ReleaseState(start));
    struct Case {
      Rollout const* rollout;
      real theta;
    };
    Case const cases[] = {
        {&blockRollout, 0.02_r},
        {&blockRollout, 0.5_r},
        {&plateRollout, 0.02_r},
        {&plateRollout, 0.1_r},
        {&plateRollout, 0.5_r}};
    for (real const fdStep : {1e-4_r, 1e-5_r}) {
      for (Case const& c : cases) {
        _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
        ExpectMatch(Run(block, *c.rollout, {c.theta}, fdStep), 5e-5_r);
      }
    }
  }
};

std::pair<Actor*, Rollout> SoftGradient::SetUpSoftC(bool elastoPlastic, real slide) {
  _scene->SetGravity(Real3{});
  // Direct linear solves, see ShellGradient::SetUpFoldedStrip.
  auto solverParams = _scene->GetSolverParams();
  solverParams.linearSolver.solverType = LinearSolverType::LDLT;
  solverParams.linearSolver.preconditionerType = PreconditionerType::None;
  _scene->SetSolverParams(solverParams, test::ExpectOK{});
  real constexpr kCell = 0.025_r;
  real constexpr kBack = 2_r * kCell;
  real constexpr kArm = kCell;
  real constexpr kGap = 4_r * kCell;
  real constexpr kLength = 8_r * kCell;
  auto&& [cubeCoordinates, cubeConnectivity] =
      UniformCubeTetMeshData(Int3{8, 6, 2}, Real3{kLength, 2_r * kArm + kGap, 2_r * kCell});
  // The tetrahedra of the cells outside the gap, and the nodes they use, renumbered.
  std::vector<int> nodeOf(cubeCoordinates.size(), -1);
  std::vector<Real3> coordinates;
  std::vector<Int4> connectivity;
  for (Int4 const& tet : cubeConnectivity) {
    Real3 center = {};
    for (int k = 0; k < 4; ++k) {
      center += 0.25_r * cubeCoordinates[static_cast<size_t>(tet[k])];
    }
    if (center[0] > kBack && center[1] > kArm && center[1] < kArm + kGap) {
      continue;
    }
    Int4 renumbered;
    for (int k = 0; k < 4; ++k) {
      int& node = nodeOf[static_cast<size_t>(tet[k])];
      if (node < 0) {
        node = isize(coordinates);
        coordinates.push_back(cubeCoordinates[static_cast<size_t>(tet[k])]);
      }
      renumbered[k] = node;
    }
    connectivity.push_back(renumbered);
  }
  SoftActorParams params;
  params.name = "C";
  params.shape = _mochiContext->CreateTetMeshShape(
      Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), test::ExpectOK{});
  params.material.density = 1000_r;
  params.material.type = SoftMaterialType::NeoHookean;
  params.material.neoHookean.youngsModulus = 3e4_r;
  params.material.neoHookean.poissonRatio = 0.3_r;
  params.contact.penaltyCoefficient = 1e8_r;
  params.contact.coulombFrictionCoefficient = 0.5_r;
  params.contact.preferElastoPlasticFriction = elastoPlastic;
  params.contact.preslidingDisplacement = 5e-3_r;
  ExperimentalSoftActorParams experimentalParams;
  experimentalParams.colliderType = ColliderType::Sdf;
  Actor* c = CreateSoftActor(_scene, params, experimentalParams, test::ExpectOK{});
  EnableImlsCollider(
      c,
      ImlsColliderParams{
          .radius = 2_r * kCell, .selfContact = true, .selfContactExclusionRadius = 3_r * kCell},
      test::ExpectOK{});
  c->RegisterQueryAndCompute(QueryType::NodePositions, test::ExpectOK{});
  RecenteringParams recentering = c->GetRecenteringParams();
  recentering.useRecentering = false;
  c->SetRecenteringParams(recentering, test::ExpectOK{});
  MakeDifferentiable();
  auto backpropParams = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  backpropParams.verbosity = VerbosityLevel::Silent;
  SetBackPropagationSolverParams(_scene, backpropParams, test::ExpectOK{});

  std::vector<real> field(3 * coordinates.size(), 0_r);
  _softCUpperTip.clear();
  _softCLowerTip.clear();
  for (int n = 0; n < isize(coordinates); ++n) {
    Real3 const& x = coordinates[static_cast<size_t>(n)];
    if (x[1] >= kArm + kGap - 1e-6_r && x[0] > kBack) {
      real const share = (x[0] - kBack) / (kLength - kBack);
      field[static_cast<size_t>(3 * n + 1)] = -2_r * share;
      field[static_cast<size_t>(3 * n + 2)] = 2_r * slide * share;
    }
    if (x[0] > kLength - kCell - 1e-6_r) {
      if (x[1] < 1e-6_r + kArm && x[1] > kArm - 1e-6_r) {
        _softCLowerTip.push_back(n);
      } else if (x[1] < kArm + kGap + 1e-6_r && x[1] > kArm + kGap - 1e-6_r) {
        _softCUpperTip.push_back(n);
      }
    }
  }
  auto rollout = InitialVelocityRollout(c, field);
  rollout.numSteps = 30;
  return {c, rollout};
}

// The mean height of the bottom of the free end of the upper arm above the top of that of the lower
// one: 10 cm at rest.
real SoftGradient::SoftCGap(Actor const* c) const {
  auto const positions = c->GetNodePositionsLocal(test::ExpectOK{});
  auto meanHeight = [&](std::vector<int> const& nodes) {
    real sum = 0_r;
    for (int const n : nodes) {
      sum += positions[3 * n + 1];
    }
    return sum / static_cast<real>(nodes.size());
  };
  return meanHeight(_softCUpperTip) - meanHeight(_softCLowerTip);
}

// Checks the gradients of the rollout of SetUpSoftC at theta = 1, at two finite-difference steps.
// They agree with the gradient to about 1e-7 at steps from 3e-6 to 1e-4.
void SoftGradient::CheckSoftC(bool elastoPlastic, real slide, bool directInnerSolver) {
  auto const [c, rollout] = SetUpSoftC(elastoPlastic, slide);
  auto backpropParams = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  backpropParams.useDirectInnerSolver = directInnerSolver;
  SetBackPropagationSolverParams(_scene, backpropParams, test::ExpectOK{});
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  // The upper arm comes within 1 cm of the lower one, and bounces off it: without self-contact, it
  // passes 7 cm through it.
  real minGap = SoftCGap(c);
  for (int i = 0; i < rollout.numSteps; ++i) {
    rollout.apply(1_r, i);
    _scene->Step(kDt);
    minGap = std::min(minGap, SoftCGap(c));
  }
  EXPECT_GT(minGap, 5e-3_r);
  EXPECT_LT(minGap, 1e-2_r);
  _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
  ExpectMatch(Run(c, rollout, {1_r}, 3e-5_r), 2e-4_r);
  _scene->RestoreState(start, /*releaseImmediately*/ true, test::ExpectOK{});
  ExpectMatch(Run(c, rollout, {1_r}, 1e-5_r), 2e-4_r);
}

} // namespace

// The upper arm of a soft C swung onto its lower arm, with velocity-regularized friction or
// elasto-plastic friction, straight down and sliding along z.
TEST_F(SoftGradient, SoftCHitsItself) {
  CheckSoftC(/*elastoPlastic*/ false, /*slide*/ 0_r);
}

TEST_F(SoftGradient, SoftCSlidesOnItself) {
  CheckSoftC(/*elastoPlastic*/ false, /*slide*/ 0.1_r);
}

TEST_F(SoftGradient, ElastoPlasticSoftCHitsItself) {
  CheckSoftC(/*elastoPlastic*/ true, /*slide*/ 0_r);
}

TEST_F(SoftGradient, ElastoPlasticSoftCSlidesOnItself) {
  CheckSoftC(/*elastoPlastic*/ true, /*slide*/ 0.1_r);
}

// A block thrown with a spinning velocity field scaled by theta, under gravity.
TEST_F(SoftGradient, InitialVelocity) {
  Actor* block = CreateBlock(Int3{2, 2, 2}, Real3{0.1_r, 0.1_r, 0.1_r}, Real3{0_r, 1_r, 0_r});
  MakeDifferentiable();
  auto const rest = block->GetNodePositionsLocal(test::ExpectOK{});
  std::vector<real> field(rest.size());
  for (size_t n = 0; n < field.size(); n += 3) {
    real const x = rest[n] - 0.05_r;
    real const y = rest[n + 1] - 0.05_r;
    real const z = rest[n + 2] - 0.05_r;
    field[n] = -z + 0.3_r * y * y;
    field[n + 1] = 0.5_r + x;
    field[n + 2] = x;
  }
  ExpectMatch(Run(block, InitialVelocityRollout(block, field), {1_r, 3_r}));
}

// As InitialVelocity, with mass damping, which also depends on the previous step.
TEST_F(SoftGradient, InitialVelocityWithMassDamping) {
  Actor* block = CreateBlock(Int3{2, 2, 2}, Real3{0.1_r, 0.1_r, 0.1_r}, Real3{0_r, 1_r, 0_r});
  SoftMaterialParams material = block->GetSoftMaterialParams(test::ExpectOK{});
  material.massDampingCoefficient = 0.5_r;
  block->SetSoftMaterialParams(material, test::ExpectOK{});
  MakeDifferentiable();
  auto const rest = block->GetNodePositionsLocal(test::ExpectOK{});
  std::vector<real> field(rest.size());
  for (size_t n = 0; n < field.size(); n += 3) {
    field[n] = rest[n + 1];
    field[n + 1] = 0.5_r;
    field[n + 2] = -rest[n];
  }
  ExpectMatch(Run(block, InitialVelocityRollout(block, field), {1_r, 3_r}));
}

// A block placed with its rest positions sheared by theta, then left to spring back.
TEST_F(SoftGradient, InitialPositions) {
  Actor* block = CreateBlock(Int3{2, 2, 2}, Real3{0.1_r, 0.1_r, 0.1_r}, Real3{0_r, 1_r, 0_r});
  MakeDifferentiable();
  std::vector<real> const rest = [&] {
    auto const positions = block->GetNodePositionsLocal(test::ExpectOK{});
    return std::vector<real>(positions.begin(), positions.end());
  }();
  int const numDofs = block->GetNumDofs();
  std::vector<real> shear(static_cast<size_t>(numDofs), 0_r);
  for (int n = 0; n < numDofs / 3; ++n) {
    real const y = rest[static_cast<size_t>(3 * n + 1)];
    shear[static_cast<size_t>(3 * n)] = y * y;
  }
  Rollout rollout;
  rollout.apply = [&](real theta, int step) {
    if (step == 0) {
      std::vector<real> positions(rest);
      for (int i = 0; i < numDofs; ++i) {
        positions[static_cast<size_t>(i)] += theta * shear[static_cast<size_t>(i)];
      }
      block->SetNodePositionsLocal(positions, test::ExpectOK{});
    }
  };
  rollout.backward = [&](int step) {
    if (step != 0) {
      return 0_r;
    }
    std::vector<real> grad(static_cast<size_t>(numDofs));
    SetNodePositionsLocalBackward(block, grad, test::ExpectOK{});
    real dot = 0_r;
    for (int i = 0; i < numDofs; ++i) {
      dot += grad[static_cast<size_t>(i)] * shear[static_cast<size_t>(i)];
    }
    return dot;
  };
  ExpectMatch(Run(block, rollout, {0.5_r, 1_r}));
}

// A block resting on a static plane, launched along x: friction slows it down and stops it.
// Exercises the gradient of the contact forces wrt the stage-start state.
TEST_F(SoftGradient, SlideOnGround) {
  test::CreateGroundPlane(_mochiContext, _scene);
  Actor* block = CreateBlock(Int3{2, 2, 2}, Real3{0.1_r, 0.1_r, 0.1_r}, Real3{0_r, 1e-3_r, 0_r});
  MakeDifferentiable();
  Settle(30);
  ExpectMatch(Run(block, InitialVelocityRollout(block, SlideField(block)), {0.2_r, 0.5_r}));
}

// A block resting on a soft slab with an IMLS collider, lying on a static plane: the points of the
// block collide with the smooth surface of the slab. The block is launched along x and stops on the
// slab, which friction with the plane holds. The slab is as soft as the block, so it bends under it,
// and the friction plane, the stage-start distances and the material points of the contacts move
// with its stage-start state. Finite differences of several steps agree with the gradient.
TEST_F(SoftGradient, SlideOnImlsSlab) {
  test::CreateGroundPlane(_mochiContext, _scene);
  CreateBlock(Int3{6, 4, 6}, Real3{0.3_r, 0.1_r, 0.3_r}, Real3{-0.15_r, 1e-3_r, -0.15_r}, true);
  Actor* block =
      CreateBlock(Int3{4, 4, 4}, Real3{0.1_r, 0.1_r, 0.1_r}, Real3{-0.08_r, 0.103_r, -0.04_r});
  MakeDifferentiable();
  // See ShellGradient.PushOnGround.
  auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  params.verbosity = VerbosityLevel::Silent;
  SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
  Settle(30);
  auto const rollout = InitialVelocityRollout(block, SlideField(block));
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(start));
  for (real const fdStep : {1e-3_r, 1e-4_r, 1e-5_r}) {
    _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
    ExpectMatch(Run(block, rollout, {0.5_r, 0.8_r}, fdStep), 1e-3_r);
  }
}

// A block with an IMLS collider, tilted on an edge, thrown onto a soft slab with an IMLS collider,
// so that friction fades with the alignment of the normals of the slab and of the block, which
// change with the stage-start state of both. Finite differences of several steps agree with the
// gradient to 1e-5; without the derivative of the fading they disagreed by 5e-4.
TEST_F(SoftGradient, TiltedBlockOnImlsSlab) {
  test::CreateGroundPlane(_mochiContext, _scene);
  CreateBlock(Int3{6, 4, 6}, Real3{0.3_r, 0.1_r, 0.3_r}, Real3{-0.15_r, 1e-3_r, -0.15_r}, true);
  Actor* block = CreateBlock(
      Int3{3, 3, 3},
      Real3{0.09_r, 0.09_r, 0.09_r},
      Real3{-0.06_r, 0.104_r, -0.04_r},
      true,
      1e5_r,
      Quaternion::FromRotationVector(Real3{0.25_r, 0_r, 0.35_r}));
  MakeDifferentiable();
  auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  params.verbosity = VerbosityLevel::Silent;
  SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
  Settle(10);
  auto const rollout = InitialVelocityRollout(block, SlideField(block));
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(start));
  for (real const fdStep : {1e-4_r, 1e-5_r}) {
    _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
    ExpectMatch(Run(block, rollout, {0.5_r}, fdStep), 1e-4_r);
  }
}

// As SlideOnImlsSlab, with elasto-plastic friction between the block and the slab, and between the
// slab and the plane: the anchors of the block are on the IMLS surface of the slab, which moves
// them with its material points, and those of the slab on the static plane. The block sticks at the
// slow launch, within the presliding displacement, and slides at the fast one. Finite differences
// agree with the gradient to a few 1e-5; without the anchor adjoints, they disagreed by 3x and 50%.
TEST_F(SoftGradient, ElastoPlasticFrictionOnImlsSlab) {
  test::CreateGroundPlane(_mochiContext, _scene);
  Actor* slab =
      CreateBlock(Int3{6, 4, 6}, Real3{0.3_r, 0.1_r, 0.3_r}, Real3{-0.15_r, 1e-3_r, -0.15_r}, true);
  Actor* block =
      CreateBlock(Int3{4, 4, 4}, Real3{0.1_r, 0.1_r, 0.1_r}, Real3{-0.08_r, 0.103_r, -0.04_r});
  for (Actor* actor : {slab, block}) {
    ContactParams contact = actor->GetContactParams(test::ExpectOK{});
    contact.preferElastoPlasticFriction = true;
    contact.preslidingDisplacement = 2e-3_r;
    actor->SetContactParams(contact, test::ExpectOK{});
  }
  MakeDifferentiable();
  auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  params.verbosity = VerbosityLevel::Silent;
  SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
  Settle(30);
  auto const rollout = InitialVelocityRollout(block, SlideField(block));
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(start));
  for (real const fdStep : {1e-4_r, 1e-5_r}) {
    for (real const theta : {0.02_r, 0.5_r}) {
      _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
      ExpectMatch(Run(block, rollout, {theta}, fdStep), 2e-4_r);
    }
  }
}

// As TiltedBlockOnImlsSlab, with elasto-plastic friction: both actors have IMLS colliders, so the
// anchors of each are on the IMLS surface of the other, and those of the slab on the surface of the
// block, which turns. Anchors that slide are pulled back to the presliding displacement in the
// plane of the stage-start normal of the surface, which moves with the stage-start state. Finite
// differences agree with the gradient to 2e-4; with the normal held fixed, they disagreed by 12%
// and 4%.
TEST_F(SoftGradient, ElastoPlasticFrictionBetweenImlsSurfaces) {
  test::CreateGroundPlane(_mochiContext, _scene);
  Actor* slab =
      CreateBlock(Int3{6, 4, 6}, Real3{0.3_r, 0.1_r, 0.3_r}, Real3{-0.15_r, 1e-3_r, -0.15_r}, true);
  Actor* block = CreateBlock(
      Int3{3, 3, 3},
      Real3{0.09_r, 0.09_r, 0.09_r},
      Real3{-0.06_r, 0.104_r, -0.04_r},
      true,
      1e5_r,
      Quaternion::FromRotationVector(Real3{0.25_r, 0_r, 0.35_r}));
  for (Actor* actor : {slab, block}) {
    ContactParams contact = actor->GetContactParams(test::ExpectOK{});
    contact.preferElastoPlasticFriction = true;
    contact.preslidingDisplacement = 2e-3_r;
    actor->SetContactParams(contact, test::ExpectOK{});
  }
  MakeDifferentiable();
  auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  params.verbosity = VerbosityLevel::Silent;
  SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
  Settle(10);
  auto const rollout = InitialVelocityRollout(block, SlideField(block));
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(start));
  for (real const fdStep : {1e-4_r, 1e-5_r}) {
    for (real const theta : {0.02_r, 0.5_r}) {
      _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
      ExpectMatch(Run(block, rollout, {theta}, fdStep), 2e-4_r);
    }
  }
}

// A block with an IMLS collider thrown in the air at another, which it strikes with a glancing
// blow and sets spinning, with velocity-regularized and elasto-plastic friction. Velocity friction
// changes from sticking to sliding over a slip of 1e-4 m, frictionFalloffVel times the time step,
// with a kink at zero slip, which the finite-difference Hessian-vector products of the back
// propagation cross for contacts that nearly stick: with an epsilon of 1e-7 m, the gradient was off
// by 7e-4 after 40 steps. Finite differences agree with it to 2e-4.
TEST_F(SoftGradient, GlancingBlowBetweenImlsSurfaces) {
  auto const [target, block, rollout] = GlancingBlow();
  auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  params.verbosity = VerbosityLevel::Silent;
  SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(start));
  for (bool const elastoPlastic : {false, true}) {
    for (Actor* actor : {target, block}) {
      ContactParams contact = actor->GetContactParams(test::ExpectOK{});
      contact.preferElastoPlasticFriction = elastoPlastic;
      contact.preslidingDisplacement = 1e-3_r;
      actor->SetContactParams(contact, test::ExpectOK{});
    }
    _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
    ExpectMatch(Run(target, rollout, {1_r}, 1e-5_r), 2e-4_r);
  }
}

// The glancing blow of GlancingBlowBetweenImlsSurfaces, with velocity friction, back-propagated
// with the direct inner solver: the outer solve is preconditioned with an LDLt factorization of the
// approximate Hessian of each step, sparse for the 384 DoFs of the two blocks, instead of iterative
// inner solves. Its gradient is that of the iterative inner solver to 1e-6 (they differ by 7e-8),
// and finite differences with two steps agree with it to 2e-4 (they differ by 7e-5).
TEST_F(SoftGradient, DirectInnerSolver) {
  auto const [target, block, rollout] = GlancingBlow();
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(start));
  real gradients[2] = {};
  for (bool const direct : {false, true}) {
    auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
    params.verbosity = VerbosityLevel::Silent;
    params.useDirectInnerSolver = direct;
    SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
    for (real const fdStep : {1e-5_r, 2e-6_r}) {
      _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
      auto const grads = Run(target, rollout, {1_r}, fdStep);
      ExpectMatch(grads, 2e-4_r);
      gradients[direct ? 1 : 0] = grads[0].second;
    }
  }
  EXPECT_NEAR(gradients[1], gradients[0], 1e-6_r * std::abs(gradients[0]));
}

class SoftGradientWithWorkerThreads : public SoftGradient {
 public:
  SoftGradientWithWorkerThreads() {
    _numWorkerThreads = 4;
  }
};

// The elasto-plastic sliding of ElastoPlasticSoftCSlidesOnItself, with worker threads, which
// compute the stage-start Jacobians of the self-contacts in parallel, and the direct inner solver.
TEST_F(SoftGradientWithWorkerThreads, ElastoPlasticSoftCSlidesOnItself) {
  CheckSoftC(/*elastoPlastic*/ true, /*slide*/ 0.1_r, /*directInnerSolver*/ true);
}

// The glancing blow of GlancingBlowBetweenImlsSurfaces, with velocity friction, with worker threads,
// which share the stage-start Jacobians of the contacts frozen for the back propagation.
TEST_F(SoftGradientWithWorkerThreads, GlancingBlowBetweenImlsSurfaces) {
  auto const [target, block, rollout] = GlancingBlow();
  auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  params.verbosity = VerbosityLevel::Silent;
  SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
  ExpectMatch(Run(target, rollout, {1_r}, 1e-5_r), 2e-4_r);
}

// A block on a moving rigid plate with elasto-plastic friction: see CheckFrictionOnMovingRigidPlate.
TEST_F(SoftGradient, ElastoPlasticFrictionOnMovingRigidPlate) {
  CheckFrictionOnMovingRigidPlate(/*elastoPlastic*/ true);
}

// Likewise with velocity-regularized friction, whose stage-start contact positions depend on the
// stage-start pose of the plate.
TEST_F(SoftGradient, VelocityFrictionOnMovingRigidPlate) {
  CheckFrictionOnMovingRigidPlate(/*elastoPlastic*/ false);
}

// A block thrown with a velocity at the scene's creation, before its first step, and stepped with a
// time step other than the scene's default. Its nodes move by the velocity times the sum of the
// time steps, so the gradient of a node position wrt a uniform velocity is that sum. Back-propagation
// leaves the scene in the state before the first step, whose time step is the default, not that of
// the first step.
TEST_F(SoftGradient, InitialVelocityWithTimeStepOtherThanDefault) {
  Actor* block = CreateBlock(Int3{1, 1, 1}, Real3{0.1_r, 0.1_r, 0.1_r}, Real3{0_r, 1_r, 0_r});
  MakeDifferentiable();
  int const numDofs = block->GetNumDofs();
  std::vector<real> velocities(static_cast<size_t>(numDofs), 0_r);
  for (int i = 0; i < numDofs; i += 3) {
    velocities[static_cast<size_t>(i)] = 0.5_r;
  }
  block->SetNodeVelocitiesLocal(velocities, test::ExpectOK{});
  real constexpr kTimeSteps[] = {0.004_r, 0.004_r};
  std::vector<StateHandle> states = {_scene->CaptureState(test::ExpectOK{})};
  for (real const timeStep : kTimeSteps) {
    _scene->Step(timeStep);
    states.push_back(_scene->CaptureState(test::ExpectOK{}));
  }
  MOCHI_DEFER({
    for (StateHandle const state : states) {
      _scene->ReleaseState(state);
    }
  });

  // Loss: the x coordinate of node 0.
  ResetBackPropagation(_scene, test::ExpectOK{});
  for (int i = isize(kTimeSteps) - 1; i >= 0; --i) {
    PrepareBackPropagate(
        _scene, states[static_cast<size_t>(i + 1)], states[static_cast<size_t>(i)],
        test::ExpectOK{});
    if (i == isize(kTimeSteps) - 1) {
      std::vector<real> weights(static_cast<size_t>(numDofs), 0_r);
      weights[0] = 1_r;
      GetNodePositionsLocalBackward(block, weights, test::ExpectOK{});
    }
    BackPropagate(_scene, test::ExpectOK{});
  }
  // The gradient wrt a uniform velocity along x.
  std::vector<real> grad(static_cast<size_t>(numDofs));
  SetNodeVelocitiesLocalBackward(block, grad, test::ExpectOK{});
  real gradUniform = 0_r;
  for (int i = 0; i < numDofs; i += 3) {
    gradUniform += grad[static_cast<size_t>(i)];
  }
  EXPECT_NEAR(gradUniform, kTimeSteps[0] + kTimeSteps[1], 1e-9_r);
}

TEST_F(SoftGradient, RejectsStiffnessDamping) {
  Actor* block = CreateBlock(Int3{1, 1, 1}, Real3{0.1_r, 0.1_r, 0.1_r}, Real3{0_r, 1_r, 0_r});
  SoftMaterialParams material = block->GetSoftMaterialParams(test::ExpectOK{});
  material.stiffnessDampingCoefficient = 0.01_r;
  block->SetSoftMaterialParams(material, test::ExpectOK{});
  Error error;
  MakeSceneDifferentiable(_scene, error);
  EXPECT_FALSE(error.IsOK());
}

#endif // MOCHI_USE_DOUBLE_PRECISION
