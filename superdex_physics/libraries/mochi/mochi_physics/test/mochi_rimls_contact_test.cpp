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

#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/geometry/triangular_mesh.h>
#include <mochi_core/utils/container_utils.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <mochi_physics/src/mochi_rimls_contact.h>
#include "mochi_core/test/mochi_test_helpers.h"
#include "mochi_physics_test_fixture.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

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

  // Self-contact must exclude at least the support of each sample.
  Error errorExclusion;
  EnableImlsCollider(
      _topActor,
      ImlsColliderParams{
          .radius = kImlsRadius,
          .selfContact = true,
          .selfContactExclusionRadius = 0.5_r * kImlsRadius},
      errorExclusion);
  EXPECT_FALSE(errorExclusion.IsOK());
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

namespace {

// A bunny-shaped tetrahedral mesh, made of the voxels of a grid whose center is inside a union of
// ellipsoids (body, head, ears, tail and feet), each split into six tetrahedra around its main
// diagonal so that neighbor voxels share faces. Its local frame has +y up and the head toward +x,
// with the feet at y = 0. About 0.17 long, 0.16 tall and 0.09 wide.
struct BunnyTetMesh {
  DynamicArray<Real3> coordinates;
  DynamicArray<Int4> connectivity;
};

// The tetrahedral mesh of the voxels of a grid, from lower, whose center is inside a region, each
// split into six tetrahedra around its main diagonal so that neighbor voxels share faces.
template <class InsideT>
BunnyTetMesh MakeVoxelTetMesh(
    Real3 const& lower,
    Int3 const& numCells,
    real voxelSize,
    InsideT const& inside) {
  auto const gridIndex = [&](int i, int j, int k) {
    return i + (numCells[0] + 1) * (j + (numCells[1] + 1) * k);
  };
  DynamicArray<int> nodeOfGridPoint;
  nodeOfGridPoint.resize((numCells[0] + 1) * (numCells[1] + 1) * (numCells[2] + 1), -1);

  BunnyTetMesh mesh;
  auto const node = [&](int i, int j, int k) {
    int& n = nodeOfGridPoint[gridIndex(i, j, k)];
    if (n < 0) {
      n = isize(mesh.coordinates);
      mesh.coordinates.push_back(lower + Real3{(real)i, (real)j, (real)k} * voxelSize);
    }
    return n;
  };
  // Kuhn subdivision of the unit cube: one tetrahedron per path from corner 0 to corner 7 along the
  // axes, given by the order in which the path visits them.
  constexpr int kAxisOrders[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  for (int k = 0; k < numCells[2]; ++k) {
    for (int j = 0; j < numCells[1]; ++j) {
      for (int i = 0; i < numCells[0]; ++i) {
        Real3 const center = lower + Real3{i + 0.5_r, j + 0.5_r, k + 0.5_r} * voxelSize;
        if (!inside(center)) {
          continue;
        }
        for (auto const& order : kAxisOrders) {
          Int3 corner{i, j, k};
          Int4 tet;
          tet[0] = node(corner[0], corner[1], corner[2]);
          for (int s = 0; s < 3; ++s) {
            corner[order[s]] += 1;
            tet[s + 1] = node(corner[0], corner[1], corner[2]);
          }
          // Positive orientation.
          Real3 const& p0 = mesh.coordinates[tet[0]];
          real const volume = Dot(
              Cross(mesh.coordinates[tet[1]] - p0, mesh.coordinates[tet[2]] - p0),
              mesh.coordinates[tet[3]] - p0);
          if (volume < 0_r) {
            std::swap(tet[2], tet[3]);
          }
          mesh.connectivity.push_back(tet);
        }
      }
    }
  }
  return mesh;
}

BunnyTetMesh MakeBunnyTetMesh(real voxelSize) {
  struct Ellipsoid {
    Real3 center;
    Real3 radii;
  };
  Ellipsoid const parts[] = {
      {.center = {0_r, 0.045_r, 0_r}, .radii = {0.06_r, 0.045_r, 0.045_r}}, // body
      {.center = {0.05_r, 0.085_r, 0_r}, .radii = {0.032_r, 0.028_r, 0.028_r}}, // head
      {.center = {0.04_r, 0.125_r, 0.014_r}, .radii = {0.012_r, 0.035_r, 0.01_r}}, // ear
      {.center = {0.04_r, 0.125_r, -0.014_r}, .radii = {0.012_r, 0.035_r, 0.01_r}}, // ear
      {.center = {-0.062_r, 0.05_r, 0_r}, .radii = {0.016_r, 0.016_r, 0.016_r}}, // tail
      {.center = {0.035_r, 0.012_r, 0.022_r}, .radii = {0.025_r, 0.012_r, 0.014_r}}, // foot
      {.center = {0.035_r, 0.012_r, -0.022_r}, .radii = {0.025_r, 0.012_r, 0.014_r}}, // foot
  };
  auto const inside = [&](Real3 const& x) {
    for (Ellipsoid const& part : parts) {
      Real3 const q = x - part.center;
      real const r = Sqr(q[0] / part.radii[0]) + Sqr(q[1] / part.radii[1]) +
          Sqr(q[2] / part.radii[2]);
      if (r < 1_r) {
        return true;
      }
    }
    return false;
  };

  return MakeVoxelTetMesh(
      Real3{-0.085_r, 0_r, -0.05_r},
      Int3{
          (int)std::ceil(0.18_r / voxelSize),
          (int)std::ceil(0.165_r / voxelSize),
          (int)std::ceil(0.1_r / voxelSize)},
      voxelSize,
      inside);
}

// Two soft bunnies with IMLS colliders: each detects contact against the other's smooth surface,
// which interpolates the boundary nodes of its tetrahedral mesh.
class MochiRimlsSoftBunnyScene : public test::MochiSceneTestBase {
 protected:
  Actor* _bunnyA = nullptr;
  Actor* _bunnyB = nullptr;
  Actor* _ground = nullptr;

 public:
  static constexpr real kVoxelSize = MOCHI_DEBUG ? 0.02_r : 0.0125_r;
  static constexpr real kImlsRadius = 2.5_r * kVoxelSize;
  static constexpr real kGravityMagnitude = 9.81_r;
  static constexpr real kTimeStep = 0.005_r;
  // Deepest penetration of a surface node into the other bunny's IMLS surface that the penalty
  // allows under the impacts of the tests (about 3.5 mm at the release voxel size, where the
  // mapped SDF collider allows about 5 mm).
  static constexpr real kMaxPenetration = 0.4_r * kVoxelSize;

  Actor* CreateBunny(
      BunnyTetMesh const& mesh,
      TransformRT const& worldFromLocal,
      char const* name,
      bool enableImls = true) {
    SoftActorParams params;
    params.name = name;
    params.shape = _scene->GetContext()->CreateTetMeshShape(
        Flatten(MakeConstSpan(mesh.coordinates)),
        Flatten(MakeConstSpan(mesh.connectivity)),
        ErrorAssert{});
    params.material.density = 1000_r;
    params.material.type = SoftMaterialType::NeoHookean;
    params.material.neoHookean.poissonRatio = 0.3_r;
    params.material.neoHookean.youngsModulus = 1e5_r;
    params.contact.penaltyCoefficient = 1e9_r;
    params.worldFromLocal = worldFromLocal;
    // Other actors detect contact with soft actors that have a collider, which the IMLS surface
    // replaces.
    ExperimentalSoftActorParams experimentalParams;
    experimentalParams.colliderType = ColliderType::Sdf;
    Actor* const actor = CreateSoftActor(_scene, params, experimentalParams, ErrorAssert{});
    if (enableImls) {
      EnableImlsCollider(actor, ImlsColliderParams{.radius = kImlsRadius}, ErrorAssert{});
    }
    return actor;
  }

  void AddGround() {
    RigidActorParams params;
    params.name = "Ground";
    params.shape = _scene->GetContext()->CreatePlaneShape(Real3{0_r, 1_r, 0_r}, 0_r, ErrorAssert{});
    params.isStatic = true;
    params.colliderType = ColliderType::Plane;
    _ground = _scene->CreateRigidActor(params, ErrorAssert{});
  }

  static Real3 Centroid(Span<Real3 const> nodes) {
    Real3 centroid{};
    for (Real3 const& node : nodes) {
      centroid += node;
    }
    return centroid * (1_r / (real)isize(nodes));
  }

  static real MinHeight(Span<Real3 const> nodes) {
    real minHeight = std::numeric_limits<real>::infinity();
    for (Real3 const& node : nodes) {
      EXPECT_TRUE(IsFinite(node[0]) && IsFinite(node[1]) && IsFinite(node[2]));
      minHeight = Min(minHeight, node[1]);
    }
    return minHeight;
  }

  // Smallest signed distance of the surface nodes of `colliding` to the IMLS surface of `collider`,
  // both in their current state. Negative inside the collider.
  real MinDistanceToImlsSurface(Actor const* colliding, Actor const* collider) {
    auto const& entityRegistry = GetRegistry();
    auto const& collidingSurface = entityRegistry.get<CRimlsCollider>(GetEntity(colliding->GetHandle()));
    auto const& colliderSurface = entityRegistry.get<CRimlsCollider>(GetEntity(collider->GetHandle()));
    DynamicArray<Real3> const collidingNodes = test::GetWorldNodePositions(*colliding, kSpaceDim3);
    DynamicArray<Real3> const colliderNodes = test::GetWorldNodePositions(*collider, kSpaceDim3);

    // The collider's surface, in world space.
    rimls::RimlsMesh surface = colliderSurface.mesh;
    DynamicArray<Real3> vertices;
    for (int v = 0; v < isize(colliderSurface.referencePositions); ++v) {
      vertices.push_back(colliderNodes[colliderSurface.VertexNode(v)]);
    }
    surface.UpdatePositions(MakeConstSpan(vertices));

    real minDistance = std::numeric_limits<real>::infinity();
    DynamicArray<int> candidates;
    for (int v = 0; v < isize(collidingSurface.referencePositions); ++v) {
      Real3 const& x = collidingNodes[collidingSurface.VertexNode(v)];
      candidates.clear();
      for (int c = 0; c < isize(vertices); ++c) {
        if (NormSqr(vertices[c] - x) < Sqr(colliderSurface.params.radius)) {
          candidates.push_back(c);
        }
      }
      real distance = 0_r;
      Real3 grad;
      if (surface.Evaluate(x, MakeConstSpan(candidates), colliderSurface.params, distance, grad)) {
        minDistance = Min(minDistance, distance);
      }
    }
    return minDistance;
  }

  void TearDown() override {
    for (Actor* actor : {_bunnyA, _bunnyB, _ground}) {
      if (actor) {
        _scene->DestroyActor(actor);
      }
    }
    test::MochiSceneTestBase::TearDown();
  }
};

} // namespace

TEST_F(MochiRimlsSoftBunnyScene, EnableBuildsSurfaceOnBoundaryNodes) {
  BunnyTetMesh const mesh = MakeBunnyTetMesh(kVoxelSize);
  _bunnyA = CreateBunny(mesh, TransformRT::Identity(), "BunnyA");
  auto const& collider = GetRegistry().get<CRimlsCollider>(GetEntity(_bunnyA));
  EXPECT_FALSE(collider.twoSided);
  int const numVertices = isize(collider.referencePositions);
  ASSERT_EQ(isize(collider.vertexNodes), numVertices);
  EXPECT_GT(numVertices, 0);
  EXPECT_LT(numVertices, isize(mesh.coordinates)) << "Interior nodes must not be vertices";
  for (int v = 0; v < numVertices; ++v) {
    int const node = collider.vertexNodes[v];
    ASSERT_TRUE(node >= 0 && node < isize(mesh.coordinates));
    EXPECT_EQ(collider.referencePositions[v], mesh.coordinates[node]);
    if (v > 0) {
      EXPECT_GT(node, collider.vertexNodes[v - 1]);
    }
  }

  // One-sided: the distance is negative inside the body and positive outside, with an outward
  // gradient.
  DynamicArray<int> candidates;
  auto const evaluate = [&](Real3 const& x, real& outDistance, Real3& outGrad) {
    candidates.clear();
    collider.hashTable.IteratePointsNearPosition(x, [&](int v) { candidates.push_back(v); });
    std::sort(candidates.begin(), candidates.end());
    return collider.mesh.Evaluate(
        x, MakeConstSpan(candidates), collider.params, outDistance, outGrad);
  };
  real distance = 0_r;
  Real3 grad;
  // Just below the top of the body, above its center.
  ASSERT_TRUE(evaluate(Real3{-0.02_r, 0.08_r, 0_r}, distance, grad));
  EXPECT_LT(distance, 0_r);
  EXPECT_GT(grad[1], 0_r);
  // Just above it.
  ASSERT_TRUE(evaluate(Real3{-0.02_r, 0.1_r, 0_r}, distance, grad));
  EXPECT_GT(distance, 0_r);
  EXPECT_GT(grad[1], 0_r);

  Error errorRadius;
  EnableImlsCollider(_bunnyA, ImlsColliderParams{.radius = 0_r}, errorRadius);
  EXPECT_FALSE(errorRadius.IsOK());
}

// Two bunnies thrown at each other without gravity bounce off each other's IMLS surface: contact
// forces are equal and opposite, so momentum is conserved, and the bunnies don't pass through.
TEST_F(MochiRimlsSoftBunnyScene, BunniesBounceOffEachOther) {
  _scene->SetGravity(Real3{});
  BunnyTetMesh const mesh = MakeBunnyTetMesh(kVoxelSize);
  // Face to face: B is A turned about y by a half turn, so their heads meet.
  constexpr real kGap = 0.01_r;
  constexpr real kHalfLength = 0.09_r; // Head tip, from the origin of the local frame.
  constexpr real kSpeed = 0.5_r;
  TransformRT worldFromA = TransformRT::Identity();
  worldFromA.SetTranslation(Real3{-kHalfLength - 0.5_r * kGap, 0_r, 0_r});
  TransformRT worldFromB = TransformRT::Identity();
  worldFromB.SetRotation(Quaternion::FromAxisAngle(Real3{0_r, 1_r, 0_r}, kPI));
  worldFromB.SetTranslation(Real3{kHalfLength + 0.5_r * kGap, 0_r, 0_r});
  _bunnyA = CreateBunny(mesh, worldFromA, "BunnyA");
  _bunnyB = CreateBunny(mesh, worldFromB, "BunnyB");
  _bunnyA->SetVelocity(Real3{kSpeed, 0_r, 0_r}, Real3{}, ErrorAssert{});
  _bunnyB->SetVelocity(Real3{-kSpeed, 0_r, 0_r}, Real3{}, ErrorAssert{});

  real const massA = _bunnyA->GetMass(ErrorAssert{});
  real const massB = _bunnyB->GetMass(ErrorAssert{});
  _bunnyA->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  _bunnyB->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});

  constexpr real kDuration = 0.15_r;
  int const numSteps = (int)std::lround(kDuration / kTimeStep);
  int numStepsInContact = 0;
  Real3 impulseA{};
  real minDistance = std::numeric_limits<real>::infinity();
  for (int i = 0; i < numSteps; ++i) {
    _scene->Step(kTimeStep);
    Real3 const forceA = _bunnyA->GetContactForceWorld(test::ExpectOK{});
    Real3 const forceB = _bunnyB->GetContactForceWorld(test::ExpectOK{});
    real const forceScale = Max(Norm(forceA), Norm(forceB));
    if (forceScale > 0_r) {
      ++numStepsInContact;
      for (int axis = 0; axis < kSpaceDim3; ++axis) {
        EXPECT_NEAR(forceA[axis] + forceB[axis], 0_r, 1e-3_r * forceScale) << "axis " << axis;
      }
    }
    impulseA += forceA * kTimeStep;
    // The surfaces may press into each other, but not pass through.
    minDistance = Min(minDistance, MinDistanceToImlsSurface(_bunnyA, _bunnyB));
    minDistance = Min(minDistance, MinDistanceToImlsSurface(_bunnyB, _bunnyA));
  }

  EXPECT_GT(numStepsInContact, 0) << "The bunnies never touched";
  // B pushed A back toward -x.
  EXPECT_LT(impulseA[0], -massA * kSpeed);
  EXPECT_GT(minDistance, -kMaxPenetration) << "The bunnies passed through each other";
  Real3 const velocityA = _bunnyA->GetLinearVelocity(ErrorAssert{});
  Real3 const velocityB = _bunnyB->GetLinearVelocity(ErrorAssert{});
  // They bounced: they now move apart, or at least no longer toward each other.
  EXPECT_LT(velocityA[0], 0.5_r * kSpeed);
  EXPECT_GT(velocityB[0], -0.5_r * kSpeed);
  // Momentum is conserved.
  Real3 const momentum = velocityA * massA + velocityB * massB;
  EXPECT_LT(Norm(momentum), 0.05_r * kSpeed * (massA + massB));
}

// A bunny dropped across the back of another bunny standing on the ground lands on it: the contact
// with the IMLS surface of the bottom bunny stops its fall without letting it sink in. The top
// bunny then rolls off the curved back, which this test doesn't follow.
TEST_F(MochiRimlsSoftBunnyScene, BunnyLandsOnBunny) {
  _scene->SetGravity(Real3{0_r, -kGravityMagnitude, 0_r});
  AddGround();
  BunnyTetMesh const mesh = MakeBunnyTetMesh(kVoxelSize);
  // The bottom bunny stands on the ground. The top bunny is a quarter turn about y, so that it
  // lies across the bottom bunny's back, just above it.
  constexpr real kBackHeight = 0.09_r;
  constexpr real kDropHeight = 0.005_r;
  TransformRT worldFromB = TransformRT::Identity();
  worldFromB.SetTranslation(Real3{0_r, 0.001_r, 0_r});
  _bunnyB = CreateBunny(mesh, worldFromB, "BunnyB");
  TransformRT worldFromA = TransformRT::Identity();
  worldFromA.SetRotation(Quaternion::FromAxisAngle(Real3{0_r, 1_r, 0_r}, 0.5_r * kPI));
  worldFromA.SetTranslation(Real3{-0.04_r, kBackHeight + kDropHeight, 0_r});
  _bunnyA = CreateBunny(mesh, worldFromA, "BunnyA");
  real const weightA = _bunnyA->GetMass(ErrorAssert{}) * kGravityMagnitude;
  real const startHeightA = Centroid(test::GetWorldNodePositions(*_bunnyA, kSpaceDim3))[1];

  _bunnyA->RegisterQuery(QueryType::TotalContactForce, test::ExpectOK{});
  constexpr real kDuration = 0.15_r;
  int const numSteps = (int)std::lround(kDuration / kTimeStep);
  real maxSupportA = 0_r;
  real minDistance = std::numeric_limits<real>::infinity();
  for (int i = 0; i < numSteps; ++i) {
    _scene->Step(kTimeStep);
    // All of the contact force on the top bunny is from the bottom bunny.
    maxSupportA = Max(maxSupportA, _bunnyA->GetContactForceWorld(test::ExpectOK{})[1]);
    minDistance = Min(minDistance, MinDistanceToImlsSurface(_bunnyA, _bunnyB));
    minDistance = Min(minDistance, MinDistanceToImlsSurface(_bunnyB, _bunnyA));
  }

  DynamicArray<Real3> const nodesA = test::GetWorldNodePositions(*_bunnyA, kSpaceDim3);
  DynamicArray<Real3> const nodesB = test::GetWorldNodePositions(*_bunnyB, kSpaceDim3);
  // The bottom bunny pushed the top bunny up harder than its weight, to stop its fall.
  EXPECT_GT(maxSupportA, weightA);
  // Its centroid moved down as it landed and began to roll, but far less than in free fall.
  real const freeFall = 0.5_r * kGravityMagnitude * kDuration * kDuration;
  real const fallA = startHeightA - Centroid(nodesA)[1];
  EXPECT_LT(fallA, freeFall / 3_r) << "The top bunny fell through";
  EXPECT_GT(Centroid(nodesA)[1], Centroid(nodesB)[1]);
  EXPECT_GT(MinHeight(nodesB), -kVoxelSize);
  EXPECT_GT(minDistance, -kMaxPenetration) << "The bunnies passed through each other";
}

namespace {

// A soft block with an IMLS collider resting on a larger one, which rests on a static plane.
class MochiRimlsSoftStackScene : public test::MochiSceneTestBase {
 public:
  static constexpr real kTimeStep = 0.01_r;

  // A box of the given size divided into cells[0] x cells[1] x cells[2] cubes, with its lowest
  // corner at corner.
  Actor* CreateBlock(Int3 cells, Real3 size, Real3 corner) {
    auto&& [coordinates, connectivity] = UniformCubeTetMeshData(cells, size);
    SoftActorParams params;
    params.name = "Block";
    params.shape = _scene->GetContext()->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
    params.material.density = 1000_r;
    params.material.type = SoftMaterialType::NeoHookean;
    params.material.neoHookean.youngsModulus = 1e5_r;
    params.material.neoHookean.poissonRatio = 0.3_r;
    params.worldFromLocal.SetTranslation(corner);
    params.contact.coulombFrictionCoefficient = 0.5_r;
    ExperimentalSoftActorParams experimentalParams;
    experimentalParams.colliderType = ColliderType::Sdf;
    Actor* block = CreateSoftActor(_scene, params, experimentalParams, ErrorAssert{});
    real const cellSize = Min(Min(size[0] / cells[0], size[1] / cells[1]), size[2] / cells[2]);
    EnableImlsCollider(block, ImlsColliderParams{.radius = 2.5_r * cellSize}, ErrorAssert{});
    return block;
  }

  static real MaxSpeed(Actor const* actor) {
    real maxSpeed = 0_r;
    auto const velocities = actor->GetNodeVelocitiesLocal(ErrorAssert{});
    for (int i = 0; i < isize(velocities); i += 3) {
      maxSpeed = Max(maxSpeed, Norm(Real3{velocities[i], velocities[i + 1], velocities[i + 2]}));
    }
    return maxSpeed;
  }
};

} // namespace

// The block lands on the slab and comes to rest, with every Newton solve converging once the contact
// has settled. The IMLS surface of a block lies up to its support radius outside its nodes: the
// bounds of the block must contain it, or the broad phase drops the contacts of the pair whenever
// the bounds part, and the solver never converges.
TEST_F(MochiRimlsSoftStackScene, StackComesToRest) {
  RigidActorParams ground;
  ground.name = "Ground";
  ground.shape = _scene->GetContext()->CreatePlaneShape(Real3{0_r, 1_r, 0_r}, 0_r, ErrorAssert{});
  ground.isStatic = true;
  ground.colliderType = ColliderType::Plane;
  _scene->CreateRigidActor(ground, ErrorAssert{});
  Actor* slab =
      CreateBlock(Int3{6, 4, 6}, Real3{0.3_r, 0.1_r, 0.3_r}, Real3{-0.15_r, 1e-3_r, -0.15_r});
  // Off the center of the slab, just above it.
  Actor* block =
      CreateBlock(Int3{4, 4, 4}, Real3{0.1_r, 0.1_r, 0.1_r}, Real3{-0.08_r, 0.103_r, -0.04_r});

  constexpr int kNumSteps = 100;
  constexpr int kSettleSteps = 50;
  for (int i = 0; i < kNumSteps; ++i) {
    _scene->Step(kTimeStep);
    if (i >= kSettleSteps) {
      EXPECT_EQ(block->GetConvergenceStatus(), ConvergenceStatus::Converged) << "step " << i;
      EXPECT_EQ(slab->GetConvergenceStatus(), ConvergenceStatus::Converged) << "step " << i;
    }
  }
  EXPECT_LT(MaxSpeed(block), 1e-4_r);
  EXPECT_LT(MaxSpeed(slab), 1e-4_r);
  // The block rests on the slab, whose top was at 0.101 m: its lowest node is within a few
  // millimeters of it.
  real minHeight = std::numeric_limits<real>::infinity();
  for (Real3 const& node : test::GetWorldNodePositions(*block, kSpaceDim3)) {
    minHeight = Min(minHeight, node[1]);
  }
  EXPECT_GT(minHeight, 0.095_r);
  EXPECT_LT(minHeight, 0.107_r);
}

// A block stuck to a slab that spins freely on a frictionless plane turns with it. Recentering
// turns the local frame of the slab with the slab at every step, and the friction anchors of the
// block, which are points in that frame, must turn with it: left behind, they drag the block
// across the slab by the angle of the step times their distance to the material point, which is
// largest on an irregular mesh.
TEST_F(MochiRimlsSoftStackScene, StuckBlockTurnsWithSpinningSlab) {
#if !MOCHI_USE_DOUBLE_PRECISION
  GTEST_SKIP() << "The drift of the block is below single-precision round-off.";
#else
  constexpr real kStep = 0.0025_r;
  constexpr real kFriction = 0.5_r;
  constexpr real kGravity = 9.81_r;
  SolverParams solverParams = _scene->GetSolverParams();
  solverParams.nonLinearSolver.maxIter = 300;
  solverParams.nonLinearSolver.absTol = 1e-8_r;
  _scene->SetSolverParams(solverParams, ErrorAssert{});
  _scene->SetGravity(Real3{0_r, -kGravity, 0_r});

  RigidActorParams ground;
  ground.name = "Ground";
  ground.shape = _scene->GetContext()->CreatePlaneShape(Real3{0_r, 1_r, 0_r}, 0_r, ErrorAssert{});
  ground.isStatic = true;
  ground.colliderType = ColliderType::Plane;
  ground.contact.coulombFrictionCoefficient = 0_r;
  _scene->CreateRigidActor(ground, ErrorAssert{});

  auto createSoft = [&](Int3 cells, Real3 size, Real3 corner, real jitter, bool imls) {
    auto&& [coordinates, connectivity] = UniformCubeTetMeshData(cells, size);
    // Move the interior columns of nodes within the horizontal plane, the same in every layer.
    real const cellX = size[0] / cells[0];
    real const cellZ = size[2] / cells[2];
    for (Real3& node : coordinates) {
      int const i = (int)std::lround(node[0] / cellX);
      int const k = (int)std::lround(node[2] / cellZ);
      if (jitter == 0_r || i <= 0 || i >= cells[0] || k <= 0 || k >= cells[2]) {
        continue;
      }
      unsigned hash = unsigned(i) * 73856093u ^ unsigned(k) * 19349663u;
      hash ^= hash >> 13;
      hash *= 0x5bd1e995u;
      hash ^= hash >> 15;
      node[0] += 2_r * jitter * (real(hash & 0xffff) / 65535_r - 0.5_r) * cellX;
      node[2] += 2_r * jitter * (real((hash >> 16) & 0xffff) / 65535_r - 0.5_r) * cellZ;
    }
    SoftActorParams params;
    params.name = imls ? "Slab" : "Block";
    params.shape = _scene->GetContext()->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
    params.material.density = 1000_r;
    params.material.type = SoftMaterialType::NeoHookean;
    params.material.neoHookean.youngsModulus = 1e6_r;
    params.material.neoHookean.poissonRatio = 0.3_r;
    params.worldFromLocal.SetTranslation(corner);
    params.contact.coulombFrictionCoefficient = kFriction;
    ExperimentalSoftActorParams experimentalParams;
    if (imls) {
      experimentalParams.colliderType = ColliderType::Sdf;
    }
    Actor* actor = CreateSoftActor(_scene, params, experimentalParams, ErrorAssert{});
    if (imls) {
      EnableImlsCollider(actor, ImlsColliderParams{.radius = 2.5_r * cellX}, ErrorAssert{});
    }
    return actor;
  };
  constexpr real kRadius = 0.12_r;
  Actor* slab = createSoft(
      Int3{16, 2, 16}, Real3{0.4_r, 0.05_r, 0.4_r}, Real3{-0.2_r, 1e-3_r, -0.2_r}, 0.3_r, true);
  Actor* block = createSoft(
      Int3{4, 2, 4},
      Real3{0.06_r, 0.03_r, 0.06_r},
      Real3{kRadius - 0.03_r, 0.052_r, -0.03_r},
      0_r,
      false);
  constexpr int kSettleSteps = 40;
  for (int i = 0; i < kSettleSteps; ++i) {
    _scene->Step(kStep);
  }

  // Spin both about the vertical axis through the center of the slab, at half of the centripetal
  // acceleration that friction can hold.
  real const spin = std::sqrt(0.5_r * kFriction * kGravity / kRadius);
  for (Actor* actor : {slab, block}) {
    DynamicArray<Real3> const nodes = test::GetWorldNodePositions(*actor, kSpaceDim3);
    DynamicArray<real> velocities(kSpaceDim3 * nodes.size());
    for (int i = 0; i < isize(nodes); ++i) {
      velocities[kSpaceDim3 * i + 0] = spin * nodes[i][2];
      velocities[kSpaceDim3 * i + 1] = 0_r;
      velocities[kSpaceDim3 * i + 2] = -spin * nodes[i][0];
    }
    actor->SetNodeVelocitiesLocal(MakeConstSpan(velocities), ErrorAssert{});
  }

  // The distance from the center of the slab to the center of the block, which a turn preserves.
  auto distance = [&] {
    auto centroid = [](Actor const* actor) {
      return MochiRimlsSoftBunnyScene::Centroid(test::GetWorldNodePositions(*actor, kSpaceDim3));
    };
    Real3 const offset = centroid(block) - centroid(slab);
    return std::hypot(offset[0], offset[2]);
  };
  // The block first moves out by the elastic stretch of its anchors under the centripetal load.
  constexpr int kLoadSteps = 20;
  constexpr int kNumSteps = 60;
  real loaded = 0_r;
  for (int i = 0; i < kNumSteps; ++i) {
    _scene->Step(kStep);
    if (i + 1 == kLoadSteps) {
      loaded = distance();
    }
  }
  // About 0.7 radians: anchors left behind move the block out by 0.7 mm.
  EXPECT_NEAR(distance(), loaded, 1e-4_r);
#endif
}

namespace {

// Actors that collide with their own IMLS surface (see ImlsColliderParams::selfContact), on a
// ground plane, under gravity along -y.
class MochiRimlsSelfContactScene : public test::MochiSceneTestBase {
 public:
  static constexpr real kTimeStep = 0.005_r;

  void SetUp() override {
    test::MochiSceneTestBase::SetUp();
    _scene->SetGravity(Real3{0_r, -9.81_r, 0_r});
    RigidActorParams ground;
    ground.name = "Ground";
    ground.shape = _scene->GetContext()->CreatePlaneShape(Real3{0_r, 1_r, 0_r}, 0_r, ErrorAssert{});
    ground.isStatic = true;
    ground.colliderType = ColliderType::Plane;
    _scene->CreateRigidActor(ground, ErrorAssert{});
  }

  void Run(real duration) {
    int const numSteps = (int)std::lround(duration / kTimeStep);
    for (int i = 0; i < numSteps; ++i) {
      _scene->Step(kTimeStep);
    }
  }
};

// A strip of shell, flat at rest, folded in two over a bend at x = 0, its upper half above its lower
// half, which lies on the ground. The halves are close enough that the upper one hits the lower one
// slowly, but far enough apart at rest (at least twice the support radius away from the bend) that
// they see each other.
struct FoldedStrip {
  static constexpr int kCellsX = 32;
  static constexpr real kLength = 1_r;
  static constexpr real kEdge = kLength / kCellsX;
  static constexpr real kRadius = 0.5_r * kEdge;
  static constexpr real kBendRadius = 0.025_r;
  // Arc length of the bend, from x = 0.
  static constexpr real kBendLength = std::numbers::pi_v<real> * kBendRadius;
};

// Sets outRest to the rest positions of the nodes, flat. With pointCloudSelfContact, the strip's own
// contacts are those of its point cloud rather than of its IMLS surface.
Actor* CreateFoldedStrip(
    Scene* scene,
    bool selfContact,
    DynamicArray<Real3>& outRest,
    bool pointCloudSelfContact = false) {
  using S = FoldedStrip;
  auto&& [coordinates, connectivity] = UniformSquareTriangularMeshData(
      Int2{S::kCellsX, 4}, Real2{S::kLength, 4 * S::kEdge}, /*axis*/ 1);
  // Along x, in the plane y = 0 (axis 1 puts the first dimension along z).
  for (Real3& x : coordinates) {
    x = Real3{x[2], 0_r, x[0]};
  }
  ShellActorParams params;
  params.name = "Strip";
  params.shape = scene->GetContext()->CreateTriMeshShape(
      Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
  params.material = ShellMaterialParamsFrom3dIsotropic(1e5_r, 0.3_r, 500_r, 2e-3_r, ErrorAssert{});
  params.pointCloudCollider.radius = S::kRadius;
  params.pointCloudCollider.selfContact = pointCloudSelfContact;
  params.contact.penaltyCoefficient = 1e7_r;
  params.contact.coulombFrictionCoefficient = 0.3_r;
  Actor* strip = CreateShellActor(scene, params, ErrorAssert{});
  EnableImlsCollider(
      strip, ImlsColliderParams{.radius = 2.5_r * S::kEdge, .selfContact = selfContact}, ErrorAssert{});

  // The fold: the half at x > 0 goes around a half circle, then back above the other half.
  real const y0 = 1e-3_r;
  DynamicArray<real> positions;
  outRest.clear();
  for (Real3 const& x : coordinates) {
    outRest.push_back(x);
    real const s = x[0];
    Real3 folded = {s, y0, x[2]};
    if (s > 0_r && s < S::kBendLength) {
      real const angle = s / S::kBendRadius;
      folded = {
          S::kBendRadius * std::sin(angle),
          y0 + S::kBendRadius * (1_r - std::cos(angle)),
          x[2]};
    } else if (s >= S::kBendLength) {
      folded = {-(s - S::kBendLength), y0 + 2_r * S::kBendRadius, x[2]};
    }
    positions.push_back(folded[0]);
    positions.push_back(folded[1]);
    positions.push_back(folded[2]);
  }
  strip->SetNodePositionsLocal(positions, ErrorAssert{});
  return strip;
}

// Mean height of the nodes of a strip whose rest x is in [lower, upper].
real MeanHeight(Actor const& strip, Span<Real3 const> rest, real lower, real upper) {
  DynamicArray<Real3> const nodes = test::GetWorldNodePositions(strip, kSpaceDim3);
  real sum = 0_r;
  int count = 0;
  for (int n = 0; n < isize(nodes); ++n) {
    if (rest[n][0] >= lower && rest[n][0] <= upper) {
      EXPECT_TRUE(IsFinite(nodes[n][1]));
      sum += nodes[n][1];
      ++count;
    }
  }
  return sum / (real)count;
}

} // namespace

// The upper half of a folded strip falls onto its lower half and rests on it, the half thickness of
// the strip above it (the samples of the strip are on its mid-surface, which rests on the ground).
// Without self-contact, it falls through the lower half to the ground.
TEST_F(MochiRimlsSelfContactScene, FoldedStripRestsOnItself) {
  using S = FoldedStrip;
  for (bool const selfContact : {true, false}) {
    SCOPED_TRACE(selfContact ? "self-contact" : "no self-contact");
    DynamicArray<Real3> rest;
    Actor* strip = CreateFoldedStrip(_scene, selfContact, rest);
    Run(1_r);
    // The flat parts of the halves, away from the bend.
    real const lowerHalf = MeanHeight(*strip, rest, -0.5_r, -0.3_r);
    real const upperHalf = MeanHeight(*strip, rest, S::kBendLength + 0.1_r, 0.5_r);
    EXPECT_NEAR(lowerHalf, 0_r, 0.1_r * S::kRadius);
    if (selfContact) {
      EXPECT_NEAR(upperHalf - lowerHalf, S::kRadius, 0.2_r * S::kRadius);
    } else {
      EXPECT_LT(Abs(upperHalf - lowerHalf), 0.3_r * S::kRadius);
    }
    _scene->DestroyActor(strip);
  }
}

// A folded strip whose own contacts are those of its point cloud, while a soft block dropped on its
// upper half collides with its IMLS surface, and the same strip with self-contact on its IMLS
// surface. Either way, the upper half rests on the lower one, about a point radius above it, and
// the block rests on the upper half at the same height: its contacts with the strip are on the IMLS
// surface in both.
TEST_F(MochiRimlsSelfContactScene, FoldedStripWithPointCloudSelfContactCarriesSoftBlock) {
  using S = FoldedStrip;
  real constexpr kBlockSize = 0.08_r;
  real blockGap[2] = {};
  for (bool const pointCloudSelfContact : {true, false}) {
    SCOPED_TRACE(pointCloudSelfContact ? "point-cloud self-contact" : "IMLS self-contact");
    DynamicArray<Real3> rest;
    Actor* strip = CreateFoldedStrip(
        _scene, /*selfContact*/ !pointCloudSelfContact, rest, pointCloudSelfContact);
    strip->RegisterQuery(QueryType::ContactPoints, ErrorAssert{});
    auto&& [coordinates, connectivity] =
        UniformCubeTetMeshData(Int3{3, 3, 3}, Real3{kBlockSize, kBlockSize, kBlockSize});
    SoftActorParams params;
    params.name = "Block";
    params.shape = _scene->GetContext()->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
    params.material.density = 300_r;
    params.material.type = SoftMaterialType::NeoHookean;
    params.material.neoHookean.youngsModulus = 1e5_r;
    params.material.neoHookean.poissonRatio = 0.3_r;
    // Just above the flat part of the upper half, which is 2 kBendRadius above the ground at first,
    // over x in [-0.3, -0.22].
    real const top = 2_r * S::kBendRadius + 2_r * S::kRadius;
    params.worldFromLocal.SetTranslation(Real3{-0.3_r, top + 5e-3_r, -kBlockSize / 2});
    params.contact.coulombFrictionCoefficient = 0.3_r;
    ExperimentalSoftActorParams experimentalParams;
    experimentalParams.colliderType = ColliderType::Sdf;
    Actor* block = CreateSoftActor(_scene, params, experimentalParams, ErrorAssert{});
    EnableImlsCollider(
        block, ImlsColliderParams{.radius = 2.5_r * kBlockSize / 3_r}, ErrorAssert{});

    Run(1_r);
    // The flat parts of the halves, away from the bend, and the part of the upper one under the
    // block.
    real const lowerHalf = MeanHeight(*strip, rest, -0.5_r, -0.3_r);
    real const upperHalf = MeanHeight(*strip, rest, S::kBendLength + 0.1_r, 0.5_r);
    real const underBlock =
        MeanHeight(*strip, rest, S::kBendLength + 0.22_r, S::kBendLength + 0.3_r);
    EXPECT_NEAR(lowerHalf, 0_r, 0.1_r * S::kRadius);
    EXPECT_NEAR(upperHalf - lowerHalf, S::kRadius, 0.3_r * S::kRadius);
    real blockBottom = std::numeric_limits<real>::infinity();
    for (Real3 const& node : test::GetWorldNodePositions(*block, kSpaceDim3)) {
      blockBottom = Min(blockBottom, node[1]);
    }
    blockGap[pointCloudSelfContact ? 0 : 1] = blockBottom - underBlock;
    EXPECT_GT(blockBottom - underBlock, 0.2_r * S::kRadius);

    int numSelf = 0;
    int numBlock = 0;
    for (ContactPoint const& contact : strip->GetContactPointsWorld(ErrorAssert{})) {
      numSelf += (contact.actorA == strip->GetHandle() && contact.actorB == strip->GetHandle());
      numBlock += (contact.actorA == block->GetHandle() || contact.actorB == block->GetHandle());
    }
    EXPECT_GT(numSelf, 0);
    EXPECT_GT(numBlock, 0);
    _scene->DestroyActor(block);
    _scene->DestroyActor(strip);
  }
  EXPECT_NEAR(blockGap[0], blockGap[1], 1e-3_r);
}

// A strip of shell folded in two at rest, over a bend at x = 0 tighter than the self-contact
// exclusion distance: its upper half, at rest above its lower half, which lies on the ground, sags
// onto it. At rest, the halves are closer in space than the exclusion distance, but farther apart
// along the strip: the exclusion, measured along the surface, lets them collide, and the upper half
// rests on the lower one, but near the bend. Without self-contact, it falls through it.
TEST_F(MochiRimlsSelfContactScene, StripFoldedAtRestRestsOnItself) {
  using S = FoldedStrip;
  real constexpr kBendRadius = 0.025_r; // The gap at rest is 2 kBendRadius.
  real constexpr kBendLength = std::numbers::pi_v<real> * kBendRadius;
  real constexpr kSupportRadius = 2.5_r * S::kEdge;
  static_assert(2_r * kBendRadius < 2_r * kSupportRadius, "The fold must be tighter.");
  auto&& [coordinates, connectivity] = UniformSquareTriangularMeshData(
      Int2{S::kCellsX, 4}, Real2{S::kLength, 4 * S::kEdge}, /*axis*/ 1);
  // Along x from -0.5, the half at x > 0 around the bend, then back above the other half.
  DynamicArray<real> restX;
  real const y0 = 1e-3_r;
  for (Real3& x : coordinates) {
    // Axis 1 puts the first dimension along z, centered.
    real const s = x[2];
    restX.push_back(s);
    Real3 folded = {s, y0, x[0]};
    if (s > 0_r && s < kBendLength) {
      real const angle = s / kBendRadius;
      folded = {kBendRadius * std::sin(angle), y0 + kBendRadius * (1_r - std::cos(angle)), x[0]};
    } else if (s >= kBendLength) {
      folded = {-(s - kBendLength), y0 + 2_r * kBendRadius, x[0]};
    }
    x = folded;
  }
  for (bool const selfContact : {true, false}) {
    SCOPED_TRACE(selfContact ? "self-contact" : "no self-contact");
    ShellActorParams params;
    params.name = "Strip";
    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
    params.material =
        ShellMaterialParamsFrom3dIsotropic(1e5_r, 0.3_r, 500_r, 2e-3_r, ErrorAssert{});
    params.pointCloudCollider.radius = S::kRadius;
    params.pointCloudCollider.selfContact = false;
    params.contact.penaltyCoefficient = 1e7_r;
    params.contact.coulombFrictionCoefficient = 0.3_r;
    Actor* strip = CreateShellActor(_scene, params, ErrorAssert{});
    EnableImlsCollider(
        strip,
        ImlsColliderParams{.radius = kSupportRadius, .selfContact = selfContact},
        ErrorAssert{});
    Run(1_r);
    DynamicArray<Real3> const nodes = test::GetWorldNodePositions(*strip, kSpaceDim3);
    auto const meanHeight = [&](real lower, real upper) {
      real sum = 0_r;
      int count = 0;
      for (int n = 0; n < isize(nodes); ++n) {
        if (restX[n] >= lower && restX[n] <= upper) {
          EXPECT_TRUE(IsFinite(nodes[n][1]));
          sum += nodes[n][1];
          ++count;
        }
      }
      return sum / (real)count;
    };
    // The flat parts of the halves, away from the bend.
    real const lowerHalf = meanHeight(-0.5_r, -0.3_r);
    real const upperHalf = meanHeight(kBendLength + 0.3_r, 0.5_r);
    EXPECT_NEAR(lowerHalf, 0_r, 0.1_r * S::kRadius);
    if (selfContact) {
      EXPECT_NEAR(upperHalf - lowerHalf, S::kRadius, 0.2_r * S::kRadius);
    } else {
      EXPECT_LT(Abs(upperHalf - lowerHalf), 0.3_r * S::kRadius);
    }
    _scene->DestroyActor(strip);
  }
}

// A thin tube of shell along z, open along a seam, lying on the ground, whose top is pushed down.
// Its diameter is less than the self-contact exclusion distance, but its half circumference more:
// the top and bottom of the tube, close in space at rest, are far apart along the surface, and the
// pushed top rests on the bottom, but near the folds at the sides. Without self-contact, it goes
// through it to the ground.
TEST_F(MochiRimlsSelfContactScene, FlattenedTubeRestsOnItself) {
  int constexpr kCellsAround = 12;
  real constexpr kTubeRadius = 0.03_r;
  real const edge = 2_r * std::numbers::pi_v<real> * kTubeRadius / kCellsAround;
  int constexpr kCellsAlong = 13;
  real const supportRadius = 2.5_r * edge;
  real const exclusion = 2_r * supportRadius; // The default
  EXPECT_LT(2_r * kTubeRadius, exclusion);
  EXPECT_GT(std::numbers::pi_v<real> * kTubeRadius, exclusion);
  real const pointRadius = 0.25_r * edge;
  // The grid: around the tube along its first dimension, the seam at the bottom, then along z.
  auto&& [grid, connectivity] = UniformSquareTriangularMeshData(
      Int2{kCellsAround - 1, kCellsAlong},
      Real2{(kCellsAround - 1) * edge, kCellsAlong * edge},
      /*axis*/ 1);
  // Angle of each node from the bottom, which is half an edge from the seam on either side. Axis 1
  // puts the first dimension, around, along z, and the second along x, both centered.
  DynamicArray<Real3> coordinates;
  DynamicArray<real> angles;
  real const y0 = 1e-3_r;
  for (Real3 const& x : grid) {
    real const angle = (x[2] + 0.5_r * kCellsAround * edge) / kTubeRadius;
    angles.push_back(angle);
    coordinates.push_back(Real3{
        -kTubeRadius * std::sin(angle), y0 + kTubeRadius * (1_r - std::cos(angle)), x[0]});
  }
  for (bool const selfContact : {true, false}) {
    SCOPED_TRACE(selfContact ? "self-contact" : "no self-contact");
    ShellActorParams params;
    params.name = "Tube";
    params.shape = _scene->GetContext()->CreateTriMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ErrorAssert{});
    params.material =
        ShellMaterialParamsFrom3dIsotropic(1e5_r, 0.3_r, 500_r, 2e-3_r, ErrorAssert{});
    params.pointCloudCollider.radius = pointRadius;
    params.pointCloudCollider.selfContact = false;
    params.contact.penaltyCoefficient = 1e7_r;
    params.contact.coulombFrictionCoefficient = 0.3_r;
    Actor* tube = CreateShellActor(_scene, params, ErrorAssert{});
    EnableImlsCollider(
        tube,
        ImlsColliderParams{.radius = supportRadius, .selfContact = selfContact},
        ErrorAssert{});
    // The push on the top, within 45 degrees of it, at 3 times the weight of the tube.
    std::vector<int> dofs;
    for (int n = 0; n < isize(angles); ++n) {
      if (Abs(angles[n] - std::numbers::pi_v<real>) < 0.25_r * std::numbers::pi_v<real>) {
        dofs.push_back(kSpaceDim3 * n + 1);
      }
    }
    real const weight = tube->GetMass(ErrorAssert{}) * 9.81_r;
    std::vector<real> const forces(dofs.size(), -3_r * weight / static_cast<real>(dofs.size()));
    tube->SetExternalForcesOnDofs(dofs, forces, ErrorAssert{});
    Run(1_r);
    // The mean heights of the middle of the top and of the bottom, away from the folds.
    DynamicArray<Real3> const nodes = test::GetWorldNodePositions(*tube, kSpaceDim3);
    auto const meanHeight = [&](real center) {
      real sum = 0_r;
      int count = 0;
      for (int n = 0; n < isize(nodes); ++n) {
        if (Abs(angles[n] - center) < 0.6_r * edge / kTubeRadius) {
          EXPECT_TRUE(IsFinite(nodes[n][1]));
          sum += nodes[n][1];
          ++count;
        }
      }
      return sum / (real)count;
    };
    real const top = meanHeight(std::numbers::pi_v<real>);
    real const bottom = Min(meanHeight(0.5_r * edge / kTubeRadius),
                            meanHeight(2_r * std::numbers::pi_v<real> - 0.5_r * edge / kTubeRadius));
    // The push sinks the bottom into the ground by the penetration that the penalty allows.
    EXPECT_NEAR(bottom, 0_r, pointRadius);
    if (selfContact) {
      // Touching, apart by the thickness and the penetration that the penalty allows, far less
      // than the diameter.
      EXPECT_GT(top - bottom, pointRadius);
      EXPECT_LT(top - bottom, 3_r * pointRadius);
    } else {
      EXPECT_LT(Abs(top - bottom), 0.5_r * pointRadius);
    }
    _scene->DestroyActor(tube);
  }
}

// A soft C shape, open toward +x, whose upper arm sags under gravity onto its lower arm, which lies
// on the ground. The arms face each other across a gap wider than the exclusion distance. With
// self-contact, the upper arm rests on the lower one; without, it sinks into it.
TEST_F(MochiRimlsSelfContactScene, SoftArmRestsOnItself) {
  real constexpr kVoxel = 0.025_r;
  real constexpr kArm = 2_r * kVoxel; // Thickness of the arms
  real constexpr kGap = 4_r * kVoxel;
  real constexpr kBack = 3_r * kVoxel; // Length of the back of the C along x
  real constexpr kLength = 12 * kVoxel;
  auto const inside = [&](Real3 const& x) {
    return x[0] < kBack || x[1] < kArm || x[1] > kArm + kGap;
  };
  BunnyTetMesh const mesh = MakeVoxelTetMesh(
      Real3{0_r, 0_r, 0_r},
      Int3{(int)std::lround(kLength / kVoxel), (int)std::lround((2_r * kArm + kGap) / kVoxel), 3},
      kVoxel,
      inside);
  for (bool const selfContact : {true, false}) {
    SCOPED_TRACE(selfContact ? "self-contact" : "no self-contact");
    SoftActorParams params;
    params.name = "C";
    params.shape = _scene->GetContext()->CreateTetMeshShape(
        Flatten(MakeConstSpan(mesh.coordinates)),
        Flatten(MakeConstSpan(mesh.connectivity)),
        ErrorAssert{});
    params.material.density = 1000_r;
    params.material.type = SoftMaterialType::NeoHookean;
    params.material.neoHookean.poissonRatio = 0.3_r;
    params.material.neoHookean.youngsModulus = 3e4_r;
    params.contact.penaltyCoefficient = 1e9_r;
    params.worldFromLocal.SetTranslation(Real3{0_r, 1e-3_r, 0_r});
    ExperimentalSoftActorParams experimentalParams;
    experimentalParams.colliderType = ColliderType::Sdf;
    Actor* actor = CreateSoftActor(_scene, params, experimentalParams, ErrorAssert{});
    EnableImlsCollider(
        actor,
        ImlsColliderParams{
            .radius = 2_r * kVoxel,
            .selfContact = selfContact,
            .selfContactExclusionRadius = 3_r * kVoxel},
        ErrorAssert{});
    Run(1_r);
    // The lowest node of the free end of the upper arm, and the top of the lower arm.
    DynamicArray<Real3> const nodes = test::GetWorldNodePositions(*actor, kSpaceDim3);
    real lowestUpperArm = std::numeric_limits<real>::infinity();
    for (int n = 0; n < isize(nodes); ++n) {
      Real3 const& x = mesh.coordinates[n];
      EXPECT_TRUE(IsFinite(nodes[n][1]));
      if (x[1] >= kArm + kGap && x[0] > kLength - 3_r * kVoxel) {
        lowestUpperArm = Min(lowestUpperArm, nodes[n][1]);
      }
    }
    real const lowerArmTop = 1e-3_r + kArm;
    if (selfContact) {
      // Within the penetration that the penalty allows, and touching.
      EXPECT_GT(lowestUpperArm, lowerArmTop - 0.2_r * kVoxel);
      EXPECT_LT(lowestUpperArm, lowerArmTop + 0.2_r * kVoxel);
    } else {
      EXPECT_LT(lowestUpperArm, lowerArmTop - 0.5_r * kVoxel);
    }
    _scene->DestroyActor(actor);
  }
}
