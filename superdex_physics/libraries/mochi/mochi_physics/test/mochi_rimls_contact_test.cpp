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

#include <mochi_core/geometry/triangular_mesh.h>
#include <mochi_core/utils/container_utils.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <mochi_physics/src/mochi_rimls_contact.h>
#include "mochi_core/test/mochi_test_helpers.h"
#include "mochi_physics_test_fixture.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

using namespace mochi;
using namespace mochi::experimental;

namespace {

// Two initially flat shells, one hovering just above the other, whose boundary is pinned. Both
// shells have IMLS colliders, so each detects contact against the other's smooth surface.
class MochiRimlsShellContactScene : public test::MochiSceneTestBase {
 protected:
  Actor* _bottomActor = nullptr;
  Actor* _topActor = nullptr;

 public:
  static constexpr real kScale = 1_r;
  static constexpr int kN = MOCHI_DEBUG ? 8 : 16;
  static constexpr real kEdge = kScale / kN;
  static constexpr real kGravityMagnitude = MOCHI_DEBUG ? 5_r : 10_r;
  static constexpr real kBcEps = 1e-3_r;
  // Half thickness of the shells.
  static constexpr real kContactRadius = 0.5_r * kEdge;
  static constexpr real kContactPenalty = 1e7_r;
  static constexpr real kImlsRadius = 2.5_r * kEdge;
  // Begin slightly out of range of the contact forces.
  static constexpr real kSeparationDistance = 3_r * kContactRadius;

  ShellActorParams MakeShellParams() {
    auto&& [coordinates, connectivity] =
        UniformSquareTriangularMeshData(Int2{kN, kN}, Real2{kScale, kScale});
    ShellActorParams params;
    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(coordinates)),
        Flatten(MakeSpan(connectivity)),
        ErrorAssert{});
    params.pointCloudCollider.radius = kContactRadius;
    params.pointCloudCollider.selfContact = false;
    params.contact.penaltyCoefficient = kContactPenalty;
    return params;
  }

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();
    _scene->SetGravity(Real3{0_r, 0_r, -kGravityMagnitude});

    _bottomActor = CreateShellActor(_scene, MakeShellParams(), ErrorAssert{});
    ConstrainNodesByPosition(
        _bottomActor,
        [](int, Real3 const& x) -> bool {
          return (Abs(x[0]) > 0.5_r * kScale - kBcEps) || (Abs(x[1]) > 0.5_r * kScale - kBcEps);
        },
        ErrorAssert{});

    ShellActorParams topParams = MakeShellParams();
    topParams.worldFromLocal.SetTranslation(Real3{0_r, 0_r, kSeparationDistance});
    _topActor = CreateShellActor(_scene, topParams, ErrorAssert{});

    ImlsColliderParams const imlsParams{.radius = kImlsRadius};
    EnableImlsCollider(_bottomActor, imlsParams, ErrorAssert{});
    EnableImlsCollider(_topActor, imlsParams, ErrorAssert{});
  }

  void TearDown() override {
    _scene->DestroyActor(_bottomActor);
    _scene->DestroyActor(_topActor);
    test::MochiSceneTestBase::TearDown();
  }
};

// A small shell patch resting on a larger shell. Gravity is tilted about the y axis instead of the
// shells, so the patch slides along +x if friction cannot hold it. Both shells have IMLS
// colliders. The bottom shell is pinned at every node by default, so it stays flat and the patch
// moves like a block on a slope, or only along its boundary, so it sags under the patch.
class MochiRimlsShellFrictionScene : public test::MochiSceneTestBase {
 protected:
  Actor* _bottomActor = nullptr;
  Actor* _topActor = nullptr;

 public:
  static constexpr real kScale = 1_r;
  static constexpr int kN = MOCHI_DEBUG ? 8 : 16;
  static constexpr real kEdge = kScale / kN;
  static constexpr real kGravityMagnitude = 10_r;
  static constexpr real kBcEps = 1e-3_r;
  static constexpr real kContactRadius = 0.5_r * kEdge;
  static constexpr real kContactPenalty = 1e7_r;
  static constexpr real kImlsRadius = 2.5_r * kEdge;
  // The patch starts uphill, close to its resting height.
  static constexpr real kTopStartX = -0.2_r * kScale;
  static constexpr real kTimeStep = 0.005_r;

  ShellActorParams MakeShellParams(
      int n, real coulombFrictionCoefficient, bool preferElastoPlasticFriction) {
    auto&& [coordinates, connectivity] =
        UniformSquareTriangularMeshData(Int2{n, n}, Real2{n * kEdge, n * kEdge});
    ShellActorParams params;
    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(coordinates)),
        Flatten(MakeSpan(connectivity)),
        ErrorAssert{});
    params.pointCloudCollider.radius = kContactRadius;
    params.pointCloudCollider.selfContact = false;
    params.contact.penaltyCoefficient = kContactPenalty;
    params.contact.coulombFrictionCoefficient = coulombFrictionCoefficient;
    params.contact.preferElastoPlasticFriction = preferElastoPlasticFriction;
    return params;
  }

  void CreateActors(
      real slopeTangent,
      real coulombFrictionCoefficient,
      bool pinBottomInterior = true,
      bool preferElastoPlasticFriction = true) {
    real const cosSlope = 1_r / Sqrt(1_r + slopeTangent * slopeTangent);
    _scene->SetGravity(
        Real3{kGravityMagnitude * slopeTangent * cosSlope, 0_r, -kGravityMagnitude * cosSlope});

    _bottomActor = CreateShellActor(
        _scene,
        MakeShellParams(kN, coulombFrictionCoefficient, preferElastoPlasticFriction),
        ErrorAssert{});
    ConstrainNodesByPosition(
        _bottomActor,
        [pinBottomInterior](int, Real3 const& x) -> bool {
          return pinBottomInterior || (Abs(x[0]) > 0.5_r * kScale - kBcEps) ||
              (Abs(x[1]) > 0.5_r * kScale - kBcEps);
        },
        ErrorAssert{});

    ShellActorParams topParams =
        MakeShellParams(kN / 2, coulombFrictionCoefficient, preferElastoPlasticFriction);
    topParams.worldFromLocal.SetTranslation(Real3{kTopStartX, 0_r, kContactRadius});
    _topActor = CreateShellActor(_scene, topParams, ErrorAssert{});

    ImlsColliderParams const imlsParams{.radius = kImlsRadius};
    EnableImlsCollider(_bottomActor, imlsParams, ErrorAssert{});
    EnableImlsCollider(_topActor, imlsParams, ErrorAssert{});
  }

  // Average position of the patch's nodes.
  Real3 TopCentroid() const {
    DynamicArray<Real3> const nodes = test::GetWorldNodePositions(*_topActor, kSpaceDim3);
    Real3 centroid{};
    for (Real3 const& node : nodes) {
      centroid += node;
    }
    return centroid * (1_r / (real)isize(nodes));
  }

  // Steps the scene, and returns how far the patch travelled downhill.
  real Slide(
      real slopeTangent,
      real coulombFrictionCoefficient,
      real duration,
      bool preferElastoPlasticFriction = true) {
    CreateActors(
        slopeTangent,
        coulombFrictionCoefficient,
        /*pinBottomInterior*/ true,
        preferElastoPlasticFriction);
    int const numSteps = (int)std::lround(duration / kTimeStep);
    for (int i = 0; i < numSteps; ++i) {
      _scene->Step(kTimeStep);
    }
    Real3 const centroid = TopCentroid();
    EXPECT_TRUE(IsFinite(centroid[0]) && IsFinite(centroid[1]) && IsFinite(centroid[2]));
    // The patch stays on the bottom shell, and doesn't move across the slope.
    EXPECT_GT(centroid[2], 0_r);
    EXPECT_LT(centroid[2], 2_r * kContactRadius);
    EXPECT_LT(Abs(centroid[1]), 0.1_r * kContactRadius);
    return centroid[0] - kTopStartX;
  }

  // Distance travelled from rest by a block on a slope under Coulomb friction.
  static real ExpectedSlide(real slopeTangent, real coulombFrictionCoefficient, real duration) {
    real const cosSlope = 1_r / Sqrt(1_r + slopeTangent * slopeTangent);
    real const acceleration =
        kGravityMagnitude * cosSlope * Max(slopeTangent - coulombFrictionCoefficient, 0_r);
    return 0.5_r * acceleration * duration * duration;
  }

  void TearDown() override {
    if (_bottomActor) {
      _scene->DestroyActor(_bottomActor);
    }
    if (_topActor) {
      _scene->DestroyActor(_topActor);
    }
    test::MochiSceneTestBase::TearDown();
  }
};

} // namespace

TEST_F(MochiRimlsShellContactScene, EnableEmplacesCollider) {
  auto& reg = GetRegistry();
  EXPECT_TRUE(reg.all_of<CRimlsCollider>(GetEntity(_bottomActor)));
  EXPECT_TRUE(reg.all_of<CRimlsCollider>(GetEntity(_topActor)));
}

TEST_F(MochiRimlsShellContactScene, EnableRejectsInvalidParams) {
  // The support must reach beyond the contact range.
  Error error;
  EnableImlsCollider(_topActor, ImlsColliderParams{.radius = 0.5_r * kContactRadius}, error);
  EXPECT_FALSE(error.IsOK());

  Error errorSigma;
  EnableImlsCollider(
      _topActor,
      ImlsColliderParams{.radius = kImlsRadius, .sigmaR = 0_r},
      errorSigma);
  EXPECT_FALSE(errorSigma.IsOK());

  Error errorActor;
  EnableImlsCollider(nullptr, ImlsColliderParams{.radius = kImlsRadius}, errorActor);
  EXPECT_FALSE(errorActor.IsOK());
}

TEST_F(MochiRimlsShellContactScene, TopShellRestsOnBottomShell) {
  constexpr real kTimeInterval = 10_r;
  constexpr int kNumSteps = 8 * kN;
  constexpr real kTimeStep = kTimeInterval / (real)kNumSteps;

  DynamicArray<Real3> const initialNodesTop = test::GetWorldNodePositions(*_topActor, kSpaceDim3);
  for (int i = 0; i < kNumSteps; ++i) {
    _scene->Step(kTimeStep);
  }

  DynamicArray<Real3> const nodesBottom = test::GetWorldNodePositions(*_bottomActor, kSpaceDim3);
  DynamicArray<Real3> const nodesTop = test::GetWorldNodePositions(*_topActor, kSpaceDim3);
  ASSERT_EQ(nodesBottom.size(), nodesTop.size());

  // The two meshes are the same grid, so nodes correspond: the top shell stays above the bottom
  // one everywhere, and doesn't drift sideways.
  real minGap = std::numeric_limits<real>::infinity();
  Real3 avgDisplacementTop{};
  for (int i = 0; i < isize(nodesTop); ++i) {
    ASSERT_TRUE(IsFinite(nodesTop[i][2]) && IsFinite(nodesBottom[i][2]));
    minGap = Min(minGap, nodesTop[i][2] - nodesBottom[i][2]);
    avgDisplacementTop += nodesTop[i] - initialNodesTop[i];
  }
  avgDisplacementTop = avgDisplacementTop * (1_r / (real)isize(nodesTop));

  // Contact starts when a sample is within the half thickness of the other shell's surface. The
  // penalty lets the top shell sink into that band somewhat, but not pass through.
  EXPECT_GT(minGap, 0.5_r * kContactRadius) << "Top shell sank into the bottom shell";
  // The top shell fell from its initial height, and came to rest on the bottom shell.
  EXPECT_LT(avgDisplacementTop[2], 0_r);
  EXPECT_LT(minGap, kSeparationDistance + kContactRadius);
  constexpr real kMaxDrift = 0.1_r * kContactRadius;
  EXPECT_LT(Abs(avgDisplacementTop[0]), kMaxDrift);
  EXPECT_LT(Abs(avgDisplacementTop[1]), kMaxDrift);

  // The contact forces on the two shells are equal and opposite, and carry the top shell's weight.
  _bottomActor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  _topActor->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  _scene->Step(kTimeStep);
  Real3 const bottomForce = _bottomActor->GetContactForceWorld(test::ExpectOK{});
  Real3 const topForce = _topActor->GetContactForceWorld(test::ExpectOK{});
  EXPECT_GT(topForce[2], 0_r) << "The top shell is not supported by contact";
  real const forceScale = Abs(topForce[2]);
  for (int axis = 0; axis < kSpaceDim3; ++axis) {
    EXPECT_NEAR(bottomForce[axis] + topForce[axis], 0_r, 1e-3_r * forceScale) << "axis " << axis;
  }
}

TEST_F(MochiRimlsShellFrictionScene, PatchHoldsBelowFrictionAngle) {
  constexpr real kSlopeTangent = 0.25_r;
  constexpr real kFriction = 0.5_r;
  constexpr real kDuration = 0.3_r;
  real const slide = Slide(kSlopeTangent, kFriction, kDuration);
  // Elasto-plastic friction holds the patch instead of letting it creep: it only moves while the
  // contact settles in the first steps, by a few presliding displacements.
  EXPECT_LT(Abs(slide), 5_r * ContactParams{}.preslidingDisplacement);
}

TEST_F(MochiRimlsShellFrictionScene, PatchCreepsWithVelocityRegularizedFriction) {
  constexpr real kSlopeTangent = 0.25_r;
  constexpr real kFriction = 0.5_r;
  constexpr real kDuration = 0.3_r;
  real const slide =
      Slide(kSlopeTangent, kFriction, kDuration, /*preferElastoPlasticFriction*/ false);
  // Far less than without friction, but more than the presliding displacement.
  EXPECT_LT(Abs(slide), 0.05_r * ExpectedSlide(kSlopeTangent, 0_r, kDuration));
  EXPECT_GT(Abs(slide), 5_r * ContactParams{}.preslidingDisplacement);
}

TEST_F(MochiRimlsShellFrictionScene, PatchSlidesAboveFrictionAngle) {
  constexpr real kSlopeTangent = 1_r;
  constexpr real kFriction = 0.5_r;
  constexpr real kDuration = 0.3_r;
  real const slide = Slide(kSlopeTangent, kFriction, kDuration);
  real const expected = ExpectedSlide(kSlopeTangent, kFriction, kDuration);
  EXPECT_NEAR(slide, expected, 0.1_r * expected);
}

TEST_F(MochiRimlsShellFrictionScene, PatchSlidesFreelyWithoutFriction) {
  constexpr real kSlopeTangent = 1_r;
  constexpr real kDuration = 0.3_r;
  real const slide = Slide(kSlopeTangent, 0_r, kDuration);
  real const expected = ExpectedSlide(kSlopeTangent, 0_r, kDuration);
  EXPECT_NEAR(slide, expected, 0.1_r * expected);
}
