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

// Contact with IMLS colliders (see experimental::EnableImlsCollider): the steps of two scenes, and
// the narrow phase alone, of the samples of one actor against the surface of the other, once they
// are in contact. The argument is the number of worker threads.

#include "config.h"

#include <mochi_core/geometry/triangular_mesh.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/span.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <mochi_physics/src/mochi_common_components.h>
#include <mochi_physics/src/mochi_contact.h>
#include <mochi_physics/src/mochi_context.h>
#include <mochi_physics/src/mochi_ecs_utils.h>
#include <mochi_physics/src/mochi_rimls_contact.h>
#include <mochi_physics/src/mochi_scene.h>

#include <cmath>
#include <utility>

using namespace mochi;
using namespace mochi::experimental;

namespace {

// Two pinned square shells, 32x32 cells, the top one just above the bottom one, both with IMLS
// colliders.
std::pair<Actor*, Actor*> CreateTwoShells(Scene* scene) {
  constexpr int kN = 32;
  constexpr real kEdge = 1_r / kN;
  constexpr real kRadius = 0.5_r * kEdge;
  scene->SetGravity(Real3{0_r, 0_r, -10_r});
  auto&& [coordinates, connectivity] = UniformSquareTriangularMeshData(Int2{kN, kN});
  ShellActorParams params;
  params.shape = scene->GetContext()->CreateTriMeshShape(
      Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
  params.pointCloudCollider.radius = kRadius;
  params.pointCloudCollider.selfContact = false;
  params.contact.penaltyCoefficient = 1e7_r;
  params.contact.coulombFrictionCoefficient = 0.3_r;
  Actor* bottom = CreateShellActor(scene, params, ErrorAssert{});
  ConstrainNodesByPosition(
      bottom,
      [](int, Real3 const& x) { return Abs(x[0]) > 0.499_r || Abs(x[1]) > 0.499_r; },
      ErrorAssert{});
  params.worldFromLocal.SetTranslation(Real3{0_r, 0_r, 1.1_r * kRadius});
  Actor* top = CreateShellActor(scene, params, ErrorAssert{});
  ImlsColliderParams const imls{.radius = 2.5_r * kEdge};
  EnableImlsCollider(bottom, imls, ErrorAssert{});
  EnableImlsCollider(top, imls, ErrorAssert{});
  return {top, bottom};
}

// A blob of voxels, each split in six tetrahedra, inside a union of ellipsoids that looks like a
// sitting rabbit, about 0.17 long and 0.16 tall, with feet at y = 0.
void MakeRabbit(real voxel, DynamicArray<real>& outCoordinates, DynamicArray<int>& outTets) {
  struct Ellipsoid {
    Real3 center;
    Real3 radii;
  };
  Ellipsoid const parts[] = {
      {{0_r, 0.045_r, 0_r}, {0.06_r, 0.045_r, 0.045_r}},
      {{0.05_r, 0.085_r, 0_r}, {0.032_r, 0.028_r, 0.028_r}},
      {{0.04_r, 0.125_r, 0.014_r}, {0.012_r, 0.035_r, 0.01_r}},
      {{0.04_r, 0.125_r, -0.014_r}, {0.012_r, 0.035_r, 0.01_r}},
      {{-0.062_r, 0.05_r, 0_r}, {0.016_r, 0.016_r, 0.016_r}},
      {{0.035_r, 0.012_r, 0.022_r}, {0.025_r, 0.012_r, 0.014_r}},
      {{0.035_r, 0.012_r, -0.022_r}, {0.025_r, 0.012_r, 0.014_r}},
  };
  Real3 const lower{-0.085_r, 0_r, -0.05_r};
  Int3 const cells{
      (int)std::ceil(0.18_r / voxel), (int)std::ceil(0.165_r / voxel), (int)std::ceil(0.1_r / voxel)};
  DynamicArray<int> nodeOf((cells[0] + 1) * (cells[1] + 1) * (cells[2] + 1), -1);
  auto node = [&](Int3 const& c) {
    int& n = nodeOf[c[0] + (cells[0] + 1) * (c[1] + (cells[1] + 1) * c[2])];
    if (n < 0) {
      n = isize(outCoordinates) / 3;
      for (int d = 0; d < 3; ++d) {
        outCoordinates.push_back(lower[d] + (real)c[d] * voxel);
      }
    }
    return n;
  };
  constexpr int kOrders[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  for (int k = 0; k < cells[2]; ++k) {
    for (int j = 0; j < cells[1]; ++j) {
      for (int i = 0; i < cells[0]; ++i) {
        Real3 const center = lower + Real3{i + 0.5_r, j + 0.5_r, k + 0.5_r} * voxel;
        bool inside = false;
        for (Ellipsoid const& part : parts) {
          Real3 const q = center - part.center;
          inside |= Sqr(q[0] / part.radii[0]) + Sqr(q[1] / part.radii[1]) +
                  Sqr(q[2] / part.radii[2]) <
              1_r;
        }
        if (!inside) {
          continue;
        }
        for (auto const& order : kOrders) {
          Int3 corner{i, j, k};
          int tet[4];
          tet[0] = node(corner);
          for (int s = 0; s < 3; ++s) {
            corner[order[s]] += 1;
            tet[s + 1] = node(corner);
          }
          auto const at = [&](int n) {
            return Real3{outCoordinates[3 * n], outCoordinates[3 * n + 1], outCoordinates[3 * n + 2]};
          };
          if (Dot(Cross(at(tet[1]) - at(tet[0]), at(tet[2]) - at(tet[0])), at(tet[3]) - at(tet[0])) <
              0_r) {
            std::swap(tet[2], tet[3]);
          }
          outTets.append(Span<int const>(tet, 4));
        }
      }
    }
  }
}

// Two soft rabbits with IMLS colliders, the top one lying across the back of the bottom one, which
// stands on the ground.
std::pair<Actor*, Actor*> CreateTwoRabbits(Scene* scene, real voxel) {
  scene->SetGravity(Real3{0_r, -9.81_r, 0_r});
  RigidActorParams ground;
  ground.shape = scene->GetContext()->CreatePlaneShape(Real3{0_r, 1_r, 0_r}, 0_r, ErrorAssert{});
  ground.isStatic = true;
  ground.colliderType = ColliderType::Plane;
  scene->CreateRigidActor(ground, ErrorAssert{});
  DynamicArray<real> coordinates;
  DynamicArray<int> tets;
  MakeRabbit(voxel, coordinates, tets);
  SoftActorParams params;
  params.shape = scene->GetContext()->CreateTetMeshShape(
      MakeConstSpan(coordinates), MakeConstSpan(tets), ErrorAssert{});
  params.material.density = 1000_r;
  params.material.type = SoftMaterialType::NeoHookean;
  params.material.neoHookean.poissonRatio = 0.3_r;
  params.material.neoHookean.youngsModulus = 1e5_r;
  params.contact.penaltyCoefficient = 1e9_r;
  ExperimentalSoftActorParams experimental;
  experimental.colliderType = ColliderType::Sdf;
  params.worldFromLocal.SetTranslation(Real3{0_r, 0.001_r, 0_r});
  Actor* bottom = CreateSoftActor(scene, params, experimental, ErrorAssert{});
  params.worldFromLocal.SetRotation(Quaternion::FromAxisAngle(Real3{0_r, 1_r, 0_r}, 0.5_r * kPI));
  params.worldFromLocal.SetTranslation(Real3{-0.04_r, 0.0905_r, 0_r});
  Actor* top = CreateSoftActor(scene, params, experimental, ErrorAssert{});
  ImlsColliderParams const imls{.radius = 2.5_r * voxel};
  EnableImlsCollider(bottom, imls, ErrorAssert{});
  EnableImlsCollider(top, imls, ErrorAssert{});
  return {top, bottom};
}

enum class SceneKind { TwoShells, TwoRabbits };

std::pair<Actor*, Actor*> CreateScene(Scene* scene, SceneKind kind) {
  switch (kind) {
    case SceneKind::TwoShells:
      return CreateTwoShells(scene);
    case SceneKind::TwoRabbits:
      return CreateTwoRabbits(scene, 0.0125_r);
  }
  return {};
}

// Steps that bring the actors of a scene into contact.
int StepsToContact(SceneKind kind) {
  // The shells come to rest on each other. The rabbit lands and then begins to roll off.
  return kind == SceneKind::TwoShells ? 60 : 15;
}

constexpr real kTimeStep = 0.005_r;

// Time steps of a scene, once in contact.
void RimlsSceneStep(benchmark::State& state, SceneKind kind) {
  Context* context = CreateContext(StaticCast<int>(state.range(0)));
  MOCHI_DEFER(DestroyContext(context));
  Scene* scene = context->CreateScene("IMLS contact benchmark");
  (void)CreateScene(scene, kind);
  for (int i = 0; i < StepsToContact(kind); ++i) {
    scene->Step(kTimeStep);
  }
  for (auto _ : state) {
    scene->Step(kTimeStep);
  }
}

// The narrow phase of the samples of the top actor against the surface of the bottom one, once in
// contact.
void RimlsNarrowPhase(benchmark::State& state, SceneKind kind) {
  Context* context = CreateContext(StaticCast<int>(state.range(0)));
  MOCHI_DEFER(DestroyContext(context));
  auto* scene = assert_cast<SceneImpl*>(context->CreateScene("IMLS narrow-phase benchmark"));
  auto const [top, bottom] = CreateScene(scene, kind);
  for (int i = 0; i < StepsToContact(kind); ++i) {
    scene->Step(kTimeStep);
  }
  auto const& reg = scene->GetRegistry();
  entt::entity const colliding = GetEntity(reg, top->GetHandle(), ErrorAssert{});
  entt::entity const collider = GetEntity(reg, bottom->GetHandle(), ErrorAssert{});
  auto const& rimls = reg.get<CRimlsCollider const>(collider);
  Span<Real3 const> const positions =
      MakeConstSpan(reg.get<CContactSamples<TimeStep::Current> const>(colliding).positions);
  real const thickness =
      rimls.twoSided ? reg.get<CPointCloudColliderParams const>(collider).radius : 0_r;
  real const tolerance =
      reg.get<CContactParams const>(colliding).GetPenaltyThresholdDist(/*addPadding*/ true);
  ScopedSchedulerBinding binding(scene);
  DynamicArray<int> indices;
  DynamicArray<int> features;
  DynamicArray<Real3> contacts;
  SdfInfo sdf;
  bool isSdfGradUnitary{};
  int numDofs = 0;
  DynamicArray<real> weights;
  DynamicArray<VMatrix3x3r> jacColliderFromWorld;
  WideColliderJacDofs jacDofs;
  for (auto _ : state) {
    QueryRimlsCollider(
        rimls,
        reg.get<CFinalDisplacementRef<TimeStep::Current> const>(collider).value,
        thickness,
        /*selfContact=*/false,
        reg.get<CRootTransform const>(colliding).worldFromLocal,
        reg.get<CRootTransform const>(collider).worldFromLocal,
        positions,
        tolerance,
        /*colliderFeatureIndices=*/{},
        indices,
        &features,
        contacts,
        sdf,
        isSdfGradUnitary,
        &numDofs,
        &weights,
        &jacColliderFromWorld,
        &jacDofs);
    benchmark::DoNotOptimize(contacts.data());
  }
  state.counters["samples"] = (double)positions.size();
  state.counters["contacts"] = (double)indices.size();
}

void ThreadArgs(benchmark::internal::Benchmark* benchmark) {
  benchmark->Arg(0)->Arg(TaskScheduler::GetNumSupportedPhysicalProcessors() - 1);
  benchmark->Unit(benchmark::kMillisecond)->UseRealTime();
}

} // namespace

BENCHMARK_CAPTURE(RimlsSceneStep, TwoShells, SceneKind::TwoShells)->Apply(ThreadArgs);
BENCHMARK_CAPTURE(RimlsSceneStep, TwoRabbits, SceneKind::TwoRabbits)->Apply(ThreadArgs);
BENCHMARK_CAPTURE(RimlsNarrowPhase, TwoShells, SceneKind::TwoShells)->Apply(ThreadArgs);
BENCHMARK_CAPTURE(RimlsNarrowPhase, TwoRabbits, SceneKind::TwoRabbits)->Apply(ThreadArgs);
