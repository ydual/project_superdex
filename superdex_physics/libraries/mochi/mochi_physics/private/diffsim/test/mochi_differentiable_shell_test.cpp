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

// Finite-difference checks of back-propagation through shell actors: a sheet pushed by external
// forces, thrown with an initial velocity or placed with a displacement, in the air or sliding on
// a static plane. The loss is a weighted sum of the sheet's final node positions.

#include "mochi_differentiable_deformable_test_utils.h"
#include "mochi_differentiable_friction_anchor_test_utils.h"

#include <mochi_core/geometry/triangular_mesh.h>
#include <mochi_physics/mochi_physics_experimental.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

using namespace mochi;
using namespace mochi::diffsim;
using namespace mochi::experimental;

// The finite-difference tolerances below assume double precision.
#if MOCHI_USE_DOUBLE_PRECISION

namespace {

real constexpr kSize = 0.2_r;
int constexpr kCells = 4;

using test::Rollout;

class ShellGradient : public test::DeformableGradientTest {
 public:
  // A square sheet in the xz plane, at height y, with velocity-regularized friction.
  Actor* CreateSheet(
      real y,
      int cells = kCells,
      real size = kSize,
      Real2 xz = {},
      bool pointCloudSelfContact = false) {
    auto&& [coordinates, connectivity] =
        UniformSquareTriangularMeshData(Int2{cells, cells}, Real2{size, size}, /*axis*/ 1);
    ShellActorParams params;
    params.name = "Sheet";
    params.shape = _mochiContext->CreateTriMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), test::ExpectOK{});
    params.material = ShellMaterialParamsFrom3dIsotropic(
        1e6_r, 0.3_r, 500_r, 2e-3_r, test::ExpectOK{});
    params.worldFromLocal.SetTranslation(Real3{xz[0], y, xz[1]});
    params.contact.coulombFrictionCoefficient = 0.5_r;
    params.contact.preferElastoPlasticFriction = false;
    params.pointCloudCollider.radius = 5e-3_r;
    params.pointCloudCollider.selfContact = pointCloudSelfContact;
    Actor* sheet = CreateShellActor(_scene, params, test::ExpectOK{});
    sheet->RegisterQueryAndCompute(QueryType::NodePositions, test::ExpectOK{});
    RecenteringParams recentering = sheet->GetRecenteringParams();
    recentering.useRecentering = false;
    sheet->SetRecenteringParams(recentering, test::ExpectOK{});
    return sheet;
  }

  // A push on a few DoFs for the first steps: one force value per DoF at theta = 1, in world frame.
  // With elastoPlastic, the sheets use elasto-plastic friction, with each other and with the plane.
  std::pair<Actor*, Rollout> SetUpPushOnImlsSheet(bool elastoPlastic = false);

  // A strip folded onto itself, with self-contact, see its definition.
  std::pair<Actor*, Rollout> SetUpFoldedStrip(bool elastoPlastic, real slide);
  real FoldedStripGap(Actor const* strip) const;
  void CheckFoldedStrip(bool elastoPlastic, real slide);
  // The nodes of the flat parts of the halves of the folded strip.
  std::vector<int> _foldedStripUpper;
  std::vector<int> _foldedStripLower;

  // Checks the gradients of a sheet on a moving rigid plate, see its definition.
  void CheckFrictionOnMovingRigidPlate(bool elastoPlastic);

  static Rollout PushRollout(Actor* sheet, std::vector<int> dofs, std::vector<real> forces) {
    int constexpr kPushSteps = 10;
    Rollout rollout;
    rollout.apply = [=](real theta, int step) {
      std::vector<real> values(forces.size());
      for (size_t k = 0; k < forces.size(); ++k) {
        values[k] = step < kPushSteps ? theta * forces[k] : 0_r;
      }
      sheet->SetExternalForcesOnDofs(dofs, values, test::ExpectOK{});
    };
    rollout.backward = [=](int step) {
      if (step >= kPushSteps) {
        return 0_r;
      }
      std::vector<real> forceGrad(forces.size());
      SetExternalForcesOnDofsBackward(sheet, dofs, forceGrad, test::ExpectOK{});
      real grad = 0_r;
      for (size_t k = 0; k < forces.size(); ++k) {
        grad += forceGrad[k] * forces[k];
      }
      return grad;
    };
    return rollout;
  }
};

} // namespace

// A sheet in the air under gravity, pushed at a corner and at its center.
TEST_F(ShellGradient, PushInAir) {
  Actor* sheet = CreateSheet(1_r);
  MakeDifferentiable();
  int const center = (kCells + 1) * (kCells + 1) / 2;
  auto const rollout =
      PushRollout(sheet, {0, 1, 3 * center + 2, 3 * center}, {0.3_r, 0.5_r, -0.4_r, 0.2_r});
  ExpectMatch(Run(sheet, rollout, {0.5_r, 1_r, 2_r}));
}

// A sheet thrown with a spinning velocity field scaled by theta.
TEST_F(ShellGradient, InitialVelocity) {
  Actor* sheet = CreateSheet(1_r);
  MakeDifferentiable();
  auto const rest = sheet->GetNodePositionsLocal(test::ExpectOK{});
  int const numDofs = sheet->GetNumDofs();
  std::vector<real> velocityField(static_cast<size_t>(numDofs));
  for (int n = 0; n < numDofs / 3; ++n) {
    real const x = rest[3 * n];
    real const z = rest[3 * n + 2];
    velocityField[static_cast<size_t>(3 * n)] = -z;
    velocityField[static_cast<size_t>(3 * n + 1)] = 0.5_r + x;
    velocityField[static_cast<size_t>(3 * n + 2)] = x;
  }
  Rollout rollout;
  rollout.apply = [&](real theta, int step) {
    if (step == 0) {
      std::vector<real> velocities(velocityField);
      for (real& v : velocities) {
        v *= theta;
      }
      sheet->SetNodeVelocitiesLocal(velocities, test::ExpectOK{});
    }
  };
  rollout.backward = [&](int step) {
    if (step != 0) {
      return 0_r;
    }
    std::vector<real> grad(static_cast<size_t>(numDofs));
    SetNodeVelocitiesLocalBackward(sheet, grad, test::ExpectOK{});
    real dot = 0_r;
    for (int i = 0; i < numDofs; ++i) {
      dot += grad[static_cast<size_t>(i)] * velocityField[static_cast<size_t>(i)];
    }
    return dot;
  };
  ExpectMatch(Run(sheet, rollout, {1_r, 3_r}));
}

// A sheet placed with its rest positions bent by theta, then left to spring back.
TEST_F(ShellGradient, InitialPositions) {
  Actor* sheet = CreateSheet(1_r);
  MakeDifferentiable();
  std::vector<real> const rest = [&] {
    auto const positions = sheet->GetNodePositionsLocal(test::ExpectOK{});
    return std::vector<real>(positions.begin(), positions.end());
  }();
  int const numDofs = sheet->GetNumDofs();
  std::vector<real> bend(static_cast<size_t>(numDofs), 0_r);
  for (int n = 0; n < numDofs / 3; ++n) {
    real const x = rest[static_cast<size_t>(3 * n)];
    bend[static_cast<size_t>(3 * n + 1)] = x * x;
  }
  Rollout rollout;
  rollout.apply = [&](real theta, int step) {
    if (step == 0) {
      std::vector<real> positions(rest);
      for (int i = 0; i < numDofs; ++i) {
        positions[static_cast<size_t>(i)] += theta * bend[static_cast<size_t>(i)];
      }
      sheet->SetNodePositionsLocal(positions, test::ExpectOK{});
    }
  };
  rollout.backward = [&](int step) {
    if (step != 0) {
      return 0_r;
    }
    std::vector<real> grad(static_cast<size_t>(numDofs));
    SetNodePositionsLocalBackward(sheet, grad, test::ExpectOK{});
    real dot = 0_r;
    for (int i = 0; i < numDofs; ++i) {
      dot += grad[static_cast<size_t>(i)] * bend[static_cast<size_t>(i)];
    }
    return dot;
  };
  ExpectMatch(Run(sheet, rollout, {0.5_r, 1_r}));
}

// A sheet resting on a static plane, pushed along x: it sticks for small theta and slides for
// larger ones. Exercises the gradient of the contact forces wrt the stage-start state.
TEST_F(ShellGradient, PushOnGround) {
  test::CreateGroundPlane(_mochiContext, _scene);
  Actor* sheet = CreateSheet(4e-3_r);
  MakeDifferentiable();
  for (int i = 0; i < 30; ++i) {
    _scene->Step(kDt);
  }
  int const numNodes = sheet->GetNumDofs() / 3;
  std::vector<int> dofs;
  std::vector<real> forces;
  real const weight = sheet->GetMass(test::ExpectOK{}) * 9.8_r;
  for (int n = 0; n < numNodes; ++n) {
    dofs.push_back(3 * n);
    forces.push_back(0.5_r * weight / static_cast<real>(numNodes));
  }
  // Friction makes the adjoint system indefinite: PCG stops on a zero preconditioned residual
  // product, which it logs as an error, and the back-propagation falls back to MINRES, which it
  // logs as a warning. The gradients below check the MINRES result.
  auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  params.verbosity = VerbosityLevel::Silent;
  SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
  auto const rollout = PushRollout(sheet, dofs, forces);
  ExpectMatch(Run(sheet, rollout, {0.3_r, 1.5_r}));
}

// A small sheet on a larger one lying on a static plane, both with IMLS colliders, so the small
// sheet's points collide with the large sheet's smooth surface and the reverse. Returns the small
// sheet, at rest, and a rollout that pushes it along x: it sticks for small theta and slides for
// larger ones, while friction with the plane holds the large sheet.
std::pair<Actor*, Rollout> ShellGradient::SetUpPushOnImlsSheet(bool elastoPlastic) {
  test::CreateGroundPlane(_mochiContext, _scene);
  real constexpr kEdge = kSize / kCells;
  Actor* bottom = CreateSheet(4e-3_r, 6, 6 * kEdge);
  // Off the grid of the large sheet, so that the contacts are not symmetric.
  Actor* top = CreateSheet(14e-3_r, 2, 2 * kEdge, Real2{0.011_r, 0.007_r});
  ImlsColliderParams const imls{.radius = 2.5_r * kEdge};
  EnableImlsCollider(bottom, imls, test::ExpectOK{});
  EnableImlsCollider(top, imls, test::ExpectOK{});
  if (elastoPlastic) {
    for (Actor* sheet : {bottom, top}) {
      ContactParams contact = sheet->GetContactParams(test::ExpectOK{});
      contact.preferElastoPlasticFriction = true;
      contact.preslidingDisplacement = 5e-3_r;
      sheet->SetContactParams(contact, test::ExpectOK{});
    }
  }
  MakeDifferentiable();
  for (int i = 0; i < 30; ++i) {
    _scene->Step(kDt);
  }
  int const numNodes = top->GetNumDofs() / 3;
  std::vector<int> dofs;
  std::vector<real> forces;
  real const weight = top->GetMass(test::ExpectOK{}) * 9.8_r;
  for (int n = 0; n < numNodes; ++n) {
    dofs.push_back(3 * n);
    forces.push_back(0.5_r * weight / static_cast<real>(numNodes));
  }
  // See PushOnGround.
  auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  params.verbosity = VerbosityLevel::Silent;
  // The friction of a sheet at rest changes over displacements of about 1e-6 m, which the default
  // epsilon of the finite-difference Hessian-vector products (2.5e-8 m) resolves; 1e-7 m resolved
  // it only to about 1%.
  SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
  return {top, PushRollout(top, dofs, forces)};
}

TEST_F(ShellGradient, PushOnImlsSheet) {
  auto const [top, rollout] = SetUpPushOnImlsSheet();
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(start));
  ExpectMatch(Run(top, rollout, {0.3_r}), 1e-3_r);
  // See PushOnImlsSheetIsSmooth.
  _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
  ExpectMatch(Run(top, rollout, {1.5_r}), 1e-2_r);
}

// The explicit normals of differentiable scenes take the friction and damping of a contact from
// its distance at the stage start: the small sheet, pushed to slide for the first steps, must stop
// when the push ends.
TEST_F(ShellGradient, FrictionStopsSheetOnImlsSheet) {
  auto [top, rollout] = SetUpPushOnImlsSheet();
  auto meanVelocityX = [&] {
    auto const velocities = top->GetNodeVelocitiesLocal(test::ExpectOK{});
    real sum = 0_r;
    for (int i = 0; i < isize(velocities); i += 3) {
      sum += velocities[i];
    }
    return sum / static_cast<real>(isize(velocities) / 3);
  };
  real maxVelocity = 0_r;
  for (int i = 0; i < 30; ++i) {
    rollout.apply(1.5_r, i);
    _scene->Step(kDt);
    maxVelocity = std::max(maxVelocity, meanVelocityX());
  }
  // It slides at about 0.25 m/s at the end of the push, and stops within 6 steps.
  EXPECT_GT(maxVelocity, 0.2_r);
  EXPECT_LT(std::abs(meanVelocityX()), 1e-6_r);
}

// The loss is smooth in theta over long rollouts, whether the small sheet sticks or slides then
// stops: the contacts are attached to blends of vertices that move smoothly, so finite differences
// of several steps agree with the gradient. With contacts attached to their nearest vertex, which
// switches between nearby vertices, they disagreed by orders of magnitude after 20 steps. In the
// sliding case, the finite differences agree with the gradient to a few 1e-5 at steps of 1e-3 and
// 1e-4, and scatter by about 1e-2 at 1e-5, where the solver tolerance dominates them.
TEST_F(ShellGradient, PushOnImlsSheetIsSmooth) {
  auto [top, rollout] = SetUpPushOnImlsSheet();
  rollout.numSteps = 30;
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(start));
  for (real const fdStep : {1e-3_r, 1e-4_r, 1e-5_r}) {
    _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
    ExpectMatch(Run(top, rollout, {0.3_r}, fdStep), 1e-3_r);
  }
  for (real const fdStep : {1e-3_r, 1e-4_r}) {
    _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
    ExpectMatch(Run(top, rollout, {1.5_r}, fdStep), 1e-3_r);
  }
}

// As PushOnImlsSheet, with elasto-plastic friction: the anchors of the small sheet are on the IMLS
// surface of the large one, and those of the large sheet on the plane. The small sheet sticks at the
// small push, within the presliding displacement, and springs back when it ends, and slides at the
// large one.
TEST_F(ShellGradient, ElastoPlasticPushOnImlsSheet) {
  auto [top, rollout] = SetUpPushOnImlsSheet(/*elastoPlastic*/ true);
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(start));
  // The finite differences agree with the gradient to 2e-5 at steps of 1e-3 when sticking, and to
  // 1e-4 at steps from 3e-4 to 1e-3 when sliding. Smaller steps scatter by about 1e-3, from the
  // solver tolerance.
  _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
  ExpectMatch(Run(top, rollout, {0.3_r}, 1e-3_r), 2e-4_r);
  _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
  ExpectMatch(Run(top, rollout, {1.5_r}, 3e-4_r), 2e-4_r);
}

// A sheet on a rigid plate that slides on a frictionless plane, with friction between the sheet and
// the plate, elasto-plastic or velocity-regularized. The sheet is pushed along x, or the plate
// launched along x: slowly, the sheet sticks to the plate; the strongly pushed sheet slides on it,
// and the sheet slides on the faster plate until it catches up with it. With elasto-plastic
// friction, the anchors of the sheet are in the frame of the plate, whose pose moves them.
void ShellGradient::CheckFrictionOnMovingRigidPlate(bool elastoPlastic) {
  Actor* ground = test::CreateGroundPlane(_mochiContext, _scene);
  ContactParams groundContact = ground->GetContactParams(test::ExpectOK{});
  groundContact.coulombFrictionCoefficient = 0_r;
  ground->SetContactParams(groundContact, test::ExpectOK{});

  auto&& [plateCoordinates, plateConnectivity] =
      UniformCubeTetMeshData(Int3{1, 1, 1}, Real3{0.4_r, 0.02_r, 0.4_r});
  RigidActorParams plateParams;
  plateParams.name = "Plate";
  plateParams.shape = _mochiContext->CreateTetMeshShape(
      Flatten(MakeSpan(plateCoordinates)),
      Flatten(MakeSpan(plateConnectivity)),
      test::ExpectOK{});
  plateParams.colliderType = ColliderType::Box;
  plateParams.density = 1000_r;
  plateParams.worldFromLocal.SetTranslation(Real3{-0.2_r, 1e-3_r, -0.2_r});
  plateParams.contact.coulombFrictionCoefficient = 0.5_r;
  plateParams.contact.preferElastoPlasticFriction = elastoPlastic;
  plateParams.contact.preslidingDisplacement = 2e-3_r;
  Actor* plate = _scene->CreateRigidActor(plateParams, test::ExpectOK{});

  // Off the center of the plate, so that the contacts are not symmetric.
  Actor* sheet = CreateSheet(25e-3_r, kCells, kSize, Real2{-0.09_r, -0.11_r});
  ContactParams contact = sheet->GetContactParams(test::ExpectOK{});
  contact.preferElastoPlasticFriction = true;
  contact.preslidingDisplacement = 2e-3_r;
  sheet->SetContactParams(contact, test::ExpectOK{});
  MakeDifferentiable();
  for (int i = 0; i < 30; ++i) {
    _scene->Step(kDt);
  }

  int const numNodes = sheet->GetNumDofs() / 3;
  std::vector<int> dofs;
  std::vector<real> forces;
  real const weight = sheet->GetMass(test::ExpectOK{}) * 9.8_r;
  for (int n = 0; n < numNodes; ++n) {
    dofs.push_back(3 * n);
    forces.push_back(0.5_r * weight / static_cast<real>(numNodes));
  }
  auto const pushRollout = PushRollout(sheet, dofs, forces);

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

  auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  params.verbosity = VerbosityLevel::Silent;
  SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(start));
  using Case = std::pair<Rollout const*, real>;
  for (auto const& [rollout, theta] :
       {Case{&pushRollout, 0.3_r},
        Case{&pushRollout, 3_r},
        Case{&plateRollout, 0.02_r},
        Case{&plateRollout, 0.1_r},
        Case{&plateRollout, 0.5_r}}) {
    _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
    ExpectMatch(Run(sheet, *rollout, {theta}), 1e-4_r);
  }
}

TEST_F(ShellGradient, ElastoPlasticFrictionOnMovingRigidPlate) {
  CheckFrictionOnMovingRigidPlate(/*elastoPlastic*/ true);
}

TEST_F(ShellGradient, VelocityFrictionOnMovingRigidPlate) {
  CheckFrictionOnMovingRigidPlate(/*elastoPlastic*/ false);
}

// A strip of shell along x, flat at rest, folded in two over a half-circle bend at x = 0, its upper
// half above its lower half, without gravity, with an IMLS collider with self-contact. Its upper
// half is thrown down at theta times 0.5 m/s, and along z at theta times slide, onto the lower
// half, which it hits after about 8 steps and pushes away: the samples of each half collide with
// the surface of the other, which is far from them along the strip. Returns the strip and the
// rollout.
std::pair<Actor*, Rollout> ShellGradient::SetUpFoldedStrip(bool elastoPlastic, real slide) {
  _scene->SetGravity(Real3{});
  // Direct linear solves: the finite differences need steps below 1e-4, over which the
  // elasto-plastic friction of the hit is not linear, and the iterative solves scatter them by
  // about 1e-3 there.
  auto solverParams = _scene->GetSolverParams();
  solverParams.linearSolver.solverType = LinearSolverType::LDLT;
  solverParams.linearSolver.preconditionerType = PreconditionerType::None;
  _scene->SetSolverParams(solverParams, test::ExpectOK{});
  int constexpr kCellsX = 16;
  real constexpr kLength = 0.4_r;
  real constexpr kEdge = kLength / kCellsX;
  real constexpr kBendRadius = 0.03_r;
  real constexpr kBendLength = std::numbers::pi_v<real> * kBendRadius;
  auto&& [coordinates, connectivity] =
      UniformSquareTriangularMeshData(Int2{kCellsX, 2}, Real2{kLength, 2 * kEdge}, /*axis*/ 1);
  // Axis 1 puts the first dimension along z: along x, in the plane y = 0.
  for (Real3& x : coordinates) {
    x = Real3{x[2], 0_r, x[0]};
  }
  ShellActorParams params;
  params.name = "Strip";
  params.shape = _mochiContext->CreateTriMeshShape(
      Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), test::ExpectOK{});
  params.material =
      ShellMaterialParamsFrom3dIsotropic(1e5_r, 0.3_r, 500_r, 2e-3_r, test::ExpectOK{});
  params.contact.penaltyCoefficient = 1e7_r;
  params.contact.coulombFrictionCoefficient = 0.5_r;
  params.contact.preferElastoPlasticFriction = elastoPlastic;
  params.contact.preslidingDisplacement = 5e-3_r;
  params.pointCloudCollider.radius = 0.5_r * kEdge;
  params.pointCloudCollider.selfContact = false;
  Actor* strip = CreateShellActor(_scene, params, test::ExpectOK{});
  strip->RegisterQueryAndCompute(QueryType::NodePositions, test::ExpectOK{});
  RecenteringParams recentering = strip->GetRecenteringParams();
  recentering.useRecentering = false;
  strip->SetRecenteringParams(recentering, test::ExpectOK{});
  EnableImlsCollider(
      strip, ImlsColliderParams{.radius = 2.5_r * kEdge, .selfContact = true}, test::ExpectOK{});
  MakeDifferentiable();
  auto backpropParams = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
  backpropParams.verbosity = VerbosityLevel::Silent;
  SetBackPropagationSolverParams(_scene, backpropParams, test::ExpectOK{});

  // The fold, and the velocity field of the upper half, which fades in over the bend.
  std::vector<real> positions;
  std::vector<real> field;
  _foldedStripUpper.clear();
  _foldedStripLower.clear();
  for (Real3 const& x : coordinates) {
    real const s = x[0];
    Real3 folded = {s, 0_r, x[2]};
    real share = 0_r;
    if (s > 0_r && s < kBendLength) {
      real const angle = s / kBendRadius;
      folded = {kBendRadius * std::sin(angle), kBendRadius * (1_r - std::cos(angle)), x[2]};
      share = s / kBendLength;
    } else if (s >= kBendLength) {
      folded = {-(s - kBendLength), 2_r * kBendRadius, x[2]};
      share = 1_r;
    }
    int const node = static_cast<int>(positions.size() / 3);
    if (s < -0.05_r) {
      _foldedStripLower.push_back(node);
    } else if (s > kBendLength + 0.05_r) {
      _foldedStripUpper.push_back(node);
    }
    positions.insert(positions.end(), {folded[0], folded[1], folded[2]});
    field.insert(field.end(), {0_r, -0.5_r * share, slide * share});
  }
  strip->SetNodePositionsLocal(positions, test::ExpectOK{});
  // The rollout sets the velocities of the step it starts from.
  Rollout rollout;
  rollout.numSteps = 30;
  rollout.apply = [=](real theta, int step) {
    if (step == 0) {
      std::vector<real> velocities(field);
      for (real& v : velocities) {
        v *= theta;
      }
      strip->SetNodeVelocitiesLocal(velocities, test::ExpectOK{});
    }
  };
  rollout.backward = [=](int step) {
    if (step != 0) {
      return 0_r;
    }
    std::vector<real> grad(field.size());
    SetNodeVelocitiesLocalBackward(strip, grad, test::ExpectOK{});
    real dot = 0_r;
    for (size_t i = 0; i < field.size(); ++i) {
      dot += grad[i] * field[i];
    }
    return dot;
  };
  return {strip, rollout};
}

// The gap between the flat parts of the halves of a folded strip (see SetUpFoldedStrip), the mean
// height of the upper one above the lower one. It starts at 6 cm, and the upper half thrown at 0.5
// m/s comes within 2 mm of the lower one before bouncing off it.
real ShellGradient::FoldedStripGap(Actor const* strip) const {
  auto const positions = strip->GetNodePositionsLocal(test::ExpectOK{});
  auto meanHeight = [&](std::vector<int> const& nodes) {
    real sum = 0_r;
    for (int const n : nodes) {
      sum += positions[3 * n + 1];
    }
    return sum / static_cast<real>(nodes.size());
  };
  return meanHeight(_foldedStripUpper) - meanHeight(_foldedStripLower);
}

// Checks the gradients of the rollout of SetUpFoldedStrip at theta = 1, at two finite-difference
// steps. They agree with the gradient to about 1e-6 at steps from 3e-6 to 3e-5; at 1e-4, the
// elasto-plastic hit is not linear, and they differ by 1e-3.
void ShellGradient::CheckFoldedStrip(bool elastoPlastic, real slide) {
  auto const [strip, rollout] = SetUpFoldedStrip(elastoPlastic, slide);
  // Each run starts from the fold: the first one leaves the scene at the end of its rollout.
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  ExpectMatch(Run(strip, rollout, {1_r}, 3e-5_r), 2e-4_r);
  EXPECT_GT(FoldedStripGap(strip), 1e-3_r);
  _scene->RestoreState(start, /*releaseImmediately*/ true, test::ExpectOK{});
  ExpectMatch(Run(strip, rollout, {1_r}, 1e-5_r), 2e-4_r);
}

// The upper half of a folded strip thrown onto its lower half, with velocity-regularized friction:
// straight down, and sliding along z.
TEST_F(ShellGradient, FoldedStripHitsItself) {
  CheckFoldedStrip(/*elastoPlastic*/ false, /*slide*/ 0_r);
}

TEST_F(ShellGradient, FoldedStripSlidesOnItself) {
  CheckFoldedStrip(/*elastoPlastic*/ false, /*slide*/ 0.1_r);
}

// As above, with elasto-plastic friction: the anchors of each half are on the IMLS surface of the
// other.
TEST_F(ShellGradient, ElastoPlasticFoldedStripHitsItself) {
  CheckFoldedStrip(/*elastoPlastic*/ true, /*slide*/ 0_r);
}

TEST_F(ShellGradient, ElastoPlasticFoldedStripSlidesOnItself) {
  CheckFoldedStrip(/*elastoPlastic*/ true, /*slide*/ 0.1_r);
}

// The upper half of a folded strip (see SetUpFoldedStrip) thrown onto its lower half twice, the
// second time while they are pressed together, with iterative linear solves. The strip rolls up, and
// the samples near its start see the surface past the end of the upper half, where the support of
// the vertices fades: without the fade (see ImlsColliderParams::edgeFadeBegin), a contact there
// sticks with a stage-start normal force a million times that of the others, and the linear solves
// do not converge.
TEST_F(ShellGradient, FoldedStripThrownTwiceConvergesWithIterativeSolves) {
  auto const [strip, rollout] = SetUpFoldedStrip(/*elastoPlastic*/ false, /*slide*/ 0_r);
  auto solverParams = _scene->GetSolverParams();
  solverParams.linearSolver.solverType = SolverParams{}.linearSolver.solverType;
  solverParams.linearSolver.preconditionerType = SolverParams{}.linearSolver.preconditionerType;
  _scene->SetSolverParams(solverParams, test::ExpectOK{});
  for (int step = 0; step < 60; ++step) {
    rollout.apply(1_r, step % 30);
    _scene->Step(kDt);
    // Newton stops below its iteration cap; a linear solve that does not converge logs a warning,
    // which fails the test.
    EXPECT_LT(_scene->GetSolverStats().maxNonLinearIters, solverParams.nonLinearSolver.maxIter)
        << "step " << step;
  }
}

// Recentering moves the local frame by the displacement of a pivot node, which back-propagation
// does not account for.
TEST_F(ShellGradient, RejectsRecentering) {
  Actor* sheet = CreateSheet(1_r);
  RecenteringParams recentering = sheet->GetRecenteringParams();
  recentering.useRecentering = true;
  sheet->SetRecenteringParams(recentering, test::ExpectOK{});
  Error error;
  MakeSceneDifferentiable(_scene, error);
  EXPECT_FALSE(error.IsOK());
}

// The back-propagation of the own contacts of a shell on its point cloud is missing: a shell whose
// IMLS surface leaves its self-contact to its point cloud is rejected, whether the scene becomes
// differentiable before or after the surface is enabled.
TEST_F(ShellGradient, RejectsPointCloudSelfContactOfImlsShell) {
  Actor* sheet = CreateSheet(1_r, kCells, kSize, {}, /*pointCloudSelfContact*/ true);
  EnableImlsCollider(sheet, ImlsColliderParams{.radius = 2.5_r * kSize / kCells}, test::ExpectOK{});
  Error error;
  MakeSceneDifferentiable(_scene, error);
  EXPECT_FALSE(error.IsOK());
}

TEST_F(ShellGradient, RejectsPointCloudSelfContactOfImlsShellInDifferentiableScene) {
  MakeDifferentiable();
  Actor* sheet = CreateSheet(1_r, kCells, kSize, {}, /*pointCloudSelfContact*/ true);
  Error error;
  EnableImlsCollider(sheet, ImlsColliderParams{.radius = 2.5_r * kSize / kCells}, error);
  EXPECT_FALSE(error.IsOK());
  // With self-contact on the IMLS surface, the point cloud's is unused.
  EnableImlsCollider(
      sheet,
      ImlsColliderParams{.radius = 2.5_r * kSize / kCells, .selfContact = true},
      test::ExpectOK{});
}

#endif // MOCHI_USE_DOUBLE_PRECISION
