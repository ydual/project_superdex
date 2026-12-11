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

#include "mochi_differentiable_friction_anchor_test_utils.h"
#include "mochi_physics_test_fixture.h"

#include <mochi_core/geometry/triangular_mesh.h>
#include <mochi_core/utils/defer.h>
#include <mochi_physics/diffsim/mochi_diffsim.h>
#include <mochi_physics/mochi_physics_experimental.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>
#include <vector>

using namespace mochi;
using namespace mochi::diffsim;
using namespace mochi::experimental;

// The finite-difference tolerances below assume double precision.
#if MOCHI_USE_DOUBLE_PRECISION

namespace {

real constexpr kDt = 0.01_r;
real constexpr kSize = 0.2_r;
int constexpr kCells = 4;

// A rollout parameterized by a scalar theta: what it sets before each step, and the gradient of
// what it set, read after the back-propagation of that step.
struct Rollout {
  int numSteps = 20;
  std::function<void(real theta, int step)> apply;
  std::function<real(int step)> backward;
};

class ShellGradient : public test::MochiSceneTestBase {
 public:
  void SetUp() override {
    test::MochiSceneTestBase::SetUp();
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
    auto params = _scene->GetSolverParams();
    params.nonLinearSolver.maxIter = 50;
    params.nonLinearSolver.absTol = 1e-10_r;
    params.nonLinearSolver.relTol = 1e-12_r;
    params.nonLinearSolver.convergenceMode =
        BackPropagationSolverParams{}.outerSolverConvergenceMode;
    params.linearSolver.absTol = BackPropagationSolverParams{}.innerSolverAbsTol;
    params.experimentalEval.fittedSaturationHessian = SaturationHessianParams::All(false);
    _scene->SetSolverParams(params, test::ExpectOK{});
  }

  // A square sheet in the xz plane, at height y, with velocity-regularized friction.
  Actor* CreateSheet(real y, int cells = kCells, real size = kSize, Real2 xz = {}) {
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
    params.pointCloudCollider.selfContact = false;
    Actor* sheet = CreateShellActor(_scene, params, test::ExpectOK{});
    sheet->RegisterQueryAndCompute(QueryType::NodePositions, test::ExpectOK{});
    RecenteringParams recentering = sheet->GetRecenteringParams();
    recentering.useRecentering = false;
    sheet->SetRecenteringParams(recentering, test::ExpectOK{});
    return sheet;
  }

  void MakeDifferentiable() {
    MakeSceneDifferentiable(_scene, test::ExpectOK{});
    auto params = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
    params.outerSolverMaxIter = 200;
    params.outerSolverAbsTol = 1e-12_r;
    params.validateFiniteDiff = true;
    SetBackPropagationSolverParams(_scene, params, test::ExpectOK{});
  }

  // Loss weights of the node positions, fixed and of mixed signs.
  static std::vector<real> LossWeights(int numDofs) {
    std::vector<real> weights(static_cast<size_t>(numDofs));
    for (int i = 0; i < numDofs; ++i) {
      weights[static_cast<size_t>(i)] = std::sin(1.3_r * static_cast<real>(i) + 0.4_r);
    }
    return weights;
  }

  real Loss(Actor const* sheet) const {
    auto const positions = sheet->GetNodePositionsLocal(test::ExpectOK{});
    auto const weights = LossWeights(isize(positions));
    real loss = 0_r;
    for (int i = 0; i < isize(positions); ++i) {
      loss += weights[static_cast<size_t>(i)] * positions[i];
    }
    return loss;
  }

  // Returns {finite-difference, analytic} gradients of the loss wrt theta, for each theta, with
  // central differences of step fdStep. Starts every rollout from the current state of the scene.
  std::vector<std::pair<real, real>>
  Run(Actor* sheet, Rollout const& rollout, std::vector<real> const& thetas, real fdStep = 1e-4_r) {
    StateHandle const initial = _scene->CaptureState(test::ExpectOK{});
    MOCHI_DEFER(_scene->ReleaseState(initial));

    auto simulate = [&](real theta, std::vector<StateHandle>* pre, std::vector<StateHandle>* post) {
      _scene->RestoreState(initial, /*releaseImmediately*/ false, test::ExpectOK{});
      for (int i = 0; i < rollout.numSteps; ++i) {
        rollout.apply(theta, i);
        if (pre) {
          pre->push_back(_scene->CaptureState(test::ExpectOK{}));
        }
        _scene->Step(kDt);
        if (post) {
          post->push_back(_scene->CaptureState(test::ExpectOK{}));
        }
      }
    };
    auto analyticGradient = [&](real theta) {
      std::vector<StateHandle> pre, post;
      simulate(theta, &pre, &post);
      ResetBackPropagation(_scene, test::ExpectOK{});
      real grad = 0_r;
      for (int i = rollout.numSteps - 1; i >= 0; --i) {
        PrepareBackPropagate(_scene, post[static_cast<size_t>(i)], pre[static_cast<size_t>(i)],
                             test::ExpectOK{});
        if (i == rollout.numSteps - 1) {
          GetNodePositionsLocalBackward(sheet, LossWeights(sheet->GetNumDofs()), test::ExpectOK{});
        }
        BackPropagate(_scene, test::ExpectOK{});
        EXPECT_TRUE(GetBackPropagationSceneStats(_scene, test::ExpectOK{}).finiteDiffValid)
            << "theta " << theta << ", step " << i;
        grad += rollout.backward(i);
      }
      for (StateHandle const s : pre) {
        _scene->ReleaseState(s);
      }
      for (StateHandle const s : post) {
        _scene->ReleaseState(s);
      }
      return grad;
    };

    std::vector<std::pair<real, real>> grads;
    for (real const theta : thetas) {
      real const analytic = analyticGradient(theta);
      real const kEps = fdStep;
      simulate(theta + kEps, nullptr, nullptr);
      real const lossPlus = Loss(sheet);
      simulate(theta - kEps, nullptr, nullptr);
      real const lossMinus = Loss(sheet);
      grads.emplace_back((lossPlus - lossMinus) / (2_r * kEps), analytic);
    }
    return grads;
  }

  static void ExpectMatch(std::vector<std::pair<real, real>> const& grads, real relTol = 1e-2_r) {
    for (int i = 0; i < isize(grads); ++i) {
      auto const [fd, analytic] = grads[static_cast<size_t>(i)];
      EXPECT_NEAR(analytic, fd, relTol * std::abs(fd) + 1e-6_r) << "theta " << i;
    }
  }

  // A push on a few DoFs for the first steps: one force value per DoF at theta = 1, in world frame.
  std::pair<Actor*, Rollout> SetUpPushOnImlsSheet();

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
std::pair<Actor*, Rollout> ShellGradient::SetUpPushOnImlsSheet() {
  test::CreateGroundPlane(_mochiContext, _scene);
  real constexpr kEdge = kSize / kCells;
  Actor* bottom = CreateSheet(4e-3_r, 6, 6 * kEdge);
  // Off the grid of the large sheet, so that the contacts are not symmetric.
  Actor* top = CreateSheet(14e-3_r, 2, 2 * kEdge, Real2{0.011_r, 0.007_r});
  ImlsColliderParams const imls{.radius = 2.5_r * kEdge};
  EnableImlsCollider(bottom, imls, test::ExpectOK{});
  EnableImlsCollider(top, imls, test::ExpectOK{});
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
  // epsilon of the finite-difference Hessian-vector products (1e-7 m) resolves only to about 1%.
  params.epsFiniteDiff = 2.5e-8_r;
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
// switches between nearby vertices, they disagreed by orders of magnitude after 20 steps. The
// finite differences of the sliding case scatter by a few 1e-3, like those of PushOnGround.
TEST_F(ShellGradient, PushOnImlsSheetIsSmooth) {
  auto [top, rollout] = SetUpPushOnImlsSheet();
  rollout.numSteps = 30;
  StateHandle const start = _scene->CaptureState(test::ExpectOK{});
  MOCHI_DEFER(_scene->ReleaseState(start));
  for (real const fdStep : {1e-3_r, 1e-4_r, 1e-5_r}) {
    _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
    ExpectMatch(Run(top, rollout, {0.3_r}, fdStep), 1e-3_r);
    _scene->RestoreState(start, /*releaseImmediately*/ false, test::ExpectOK{});
    ExpectMatch(Run(top, rollout, {1.5_r}, fdStep), 1e-2_r);
  }
}

TEST_F(ShellGradient, RejectsElastoPlasticFriction) {
  test::CreateGroundPlane(_mochiContext, _scene);
  Actor* sheet = CreateSheet(4e-3_r);
  ContactParams contact = sheet->GetContactParams(test::ExpectOK{});
  contact.preferElastoPlasticFriction = true;
  sheet->SetContactParams(contact, test::ExpectOK{});
  MakeDifferentiable();
  StateHandle const pre = _scene->CaptureState(test::ExpectOK{});
  for (int i = 0; i < 5; ++i) {
    _scene->Step(kDt);
  }
  StateHandle const pre5 = _scene->CaptureState(test::ExpectOK{});
  _scene->Step(kDt);
  StateHandle const post = _scene->CaptureState(test::ExpectOK{});
  PrepareBackPropagate(_scene, post, pre5, test::ExpectOK{});
  Error error;
  BackPropagate(_scene, error);
  EXPECT_FALSE(error.IsOK());
  _scene->ReleaseState(pre);
  _scene->ReleaseState(pre5);
  _scene->ReleaseState(post);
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

#endif // MOCHI_USE_DOUBLE_PRECISION
