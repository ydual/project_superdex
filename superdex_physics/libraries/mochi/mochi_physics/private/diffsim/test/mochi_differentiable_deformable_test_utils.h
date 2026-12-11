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

#pragma once

#include "mochi_physics_test_fixture.h"

#include <mochi_core/utils/defer.h>
#include <mochi_physics/diffsim/mochi_diffsim.h>

#include <cmath>
#include <functional>
#include <utility>
#include <vector>

// Finite-difference checks of back-propagation through shell and soft actors, whose loss is a
// weighted sum of the final node positions of one actor.
namespace mochi::test {

// A rollout parameterized by a scalar theta: what it sets before each step, and the gradient of
// what it set, read after the back-propagation of that step.
struct Rollout {
  int numSteps = 20;
  std::function<void(real theta, int step)> apply;
  std::function<real(int step)> backward;
};

class DeformableGradientTest : public MochiSceneTestBase {
 public:
  static constexpr real kDt = 0.01_r;

  void SetUp() override {
    MochiSceneTestBase::SetUp();
    SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
    auto params = _scene->GetSolverParams();
    params.nonLinearSolver.maxIter = 50;
    params.nonLinearSolver.absTol = 1e-10_r;
    params.nonLinearSolver.relTol = 1e-12_r;
    params.nonLinearSolver.convergenceMode =
        diffsim::BackPropagationSolverParams{}.outerSolverConvergenceMode;
    params.linearSolver.absTol = diffsim::BackPropagationSolverParams{}.innerSolverAbsTol;
    params.experimentalEval.fittedSaturationHessian = SaturationHessianParams::All(false);
    _scene->SetSolverParams(params, ExpectOK{});
  }

  void MakeDifferentiable() {
    diffsim::MakeSceneDifferentiable(_scene, ExpectOK{});
    auto params = diffsim::GetBackPropagationSolverParams(_scene, ExpectOK{});
    params.outerSolverMaxIter = 200;
    params.outerSolverAbsTol = 1e-12_r;
    params.validateFiniteDiff = true;
    diffsim::SetBackPropagationSolverParams(_scene, params, ExpectOK{});
  }


  // Loss weights of the node positions, fixed and of mixed signs.
  static std::vector<real> LossWeights(int numDofs) {
    std::vector<real> weights(static_cast<size_t>(numDofs));
    for (int i = 0; i < numDofs; ++i) {
      weights[static_cast<size_t>(i)] = std::sin(1.3_r * static_cast<real>(i) + 0.4_r);
    }
    return weights;
  }

  real Loss(Actor const* actor) const {
    auto const positions = actor->GetNodePositionsLocal(ExpectOK{});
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
  Run(Actor* actor, Rollout const& rollout, std::vector<real> const& thetas, real fdStep = 1e-4_r) {
    StateHandle const initial = _scene->CaptureState(ExpectOK{});
    MOCHI_DEFER(_scene->ReleaseState(initial));

    auto simulate = [&](real theta, std::vector<StateHandle>* pre, std::vector<StateHandle>* post) {
      _scene->RestoreState(initial, /*releaseImmediately*/ false, ExpectOK{});
      for (int i = 0; i < rollout.numSteps; ++i) {
        rollout.apply(theta, i);
        if (pre) {
          pre->push_back(_scene->CaptureState(ExpectOK{}));
        }
        _scene->Step(kDt);
        if (post) {
          post->push_back(_scene->CaptureState(ExpectOK{}));
        }
      }
    };
    auto analyticGradient = [&](real theta) {
      std::vector<StateHandle> pre, post;
      simulate(theta, &pre, &post);
      diffsim::ResetBackPropagation(_scene, ExpectOK{});
      real grad = 0_r;
      for (int i = rollout.numSteps - 1; i >= 0; --i) {
        diffsim::PrepareBackPropagate(_scene, post[static_cast<size_t>(i)], pre[static_cast<size_t>(i)],
                             ExpectOK{});
        if (i == rollout.numSteps - 1) {
          diffsim::GetNodePositionsLocalBackward(actor, LossWeights(actor->GetNumDofs()), ExpectOK{});
        }
        diffsim::BackPropagate(_scene, ExpectOK{});
        EXPECT_TRUE(diffsim::GetBackPropagationSceneStats(_scene, ExpectOK{}).finiteDiffValid)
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
      real const lossPlus = Loss(actor);
      simulate(theta - kEps, nullptr, nullptr);
      real const lossMinus = Loss(actor);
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
};

} // namespace mochi::test
