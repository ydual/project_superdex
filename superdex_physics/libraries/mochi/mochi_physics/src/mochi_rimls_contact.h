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

#include "mochi_common_components.h"
#include "mochi_contact_anchors.h"
#include "mochi_ecs.h"

#include <mochi_core/contact/contact_types.h>
#include <mochi_core/contact/contact_utils.h>
#include <mochi_core/contact/rimls.h>
#include <mochi_core/geometry/spatial_hash_table.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/transform_rt.h>
#include <mochi_core/utils/vmatrix.h>
#include <mochi_physics/mochi_physics_experimental.h>

#include <algorithm>
#include <array>
#include <functional>

namespace mochi {

/**
 * @brief RIMLS (robust implicit moving least squares) surface of a deformable actor. When present,
 * other actors detect contact with the actor against this smooth surface instead of its default
 * collider (see QueryRimlsCollider).
 *
 * The surface interpolates the vertices of a triangle mesh, each of which is a node of the actor:
 * - Shell actors with a nodal point-cloud collider: the shell's own mesh. The shell is two-sided:
 *   the contact distance is |d| - thickness, where d is the RIMLS distance and the thickness is the
 *   point-cloud radius.
 * - Soft actors: the boundary of the tetrahedral mesh, wound outward. The surface is one-sided: the
 *   contact distance is d, negative inside.
 *
 * A contact is a colliding sample within the contact range of the surface. It is attached to a
 * material point of the surface, a blend Σ_j w_j p_j of the vertices near the sample, which moves
 * the contact tangentially, while the normal coupling to the actor's DoFs is the exact gradient of
 * the distance (see rimls::RimlsMesh::EvaluateContact). The weights are those of the stage-start
 * surface at the stage-start position of the sample (see MaterialPoint): they are fixed during a
 * step, and depend smoothly on the stage-start state, unlike the choice of a nearest vertex. Contact
 * positions are relative to the material point, and every contact has collider feature 0, so the
 * contacts keep friction anchors across steps (see TagDeformableFrictionAnchors and
 * RebaseRimlsFrictionAnchors).
 *
 * @note mesh and hashTable are scratch state, overwritten with the vertices of the state being
 * evaluated (see UpdateRimlsCollider), like CSpatialHashTable. meshStageStart and
 * hashTableStageStart likewise hold the stage-start vertices.
 * With self-contact (selfExclusionRadius > 0), the samples of the actor collide with its own
 * surface, but for the vertices near them at rest (see ExcludeSelfNeighborhood), which every
 * evaluation of the surface for them leaves out.
 *
 * @note Limitations: a sample deeper than the support radius below a one-sided surface finds no
 * vertices and so no contact. A sample with no vertex in its support at its stage-start position,
 * which moved farther than the support radius in a step, has no material point and so no contact.
 */
/**
 * @brief Derivatives of the stage-start data of a RIMLS contact wrt the stage-start positions of its
 * sample and of the vertices they depend on, in the collider's frame: the distance and its gradient
 * at the sample, and the weights of its material point (see CRimlsCollider::MaterialPoint). They
 * depend on the stage-start state only. Back-propagation needs them for the gradient of the contact
 * energy wrt the stage-start state of a surface that deforms (see FreezeRimlsContacts).
 *
 * The variables are the sample position, then the position of each vertex: variable i has
 * columns 3 i to 3 i + 2, one per coordinate.
 */
struct RimlsStageStartJacobian {
  // The vertices of the support at x and, if charted, of the frame of the material point (see
  // rimls::RimlsMesh::FrameSupport), sorted.
  DynamicArray<int> vertices;
  // Weight of each vertex in the material point, zero for those not in it.
  DynamicArray<real> weights;
  // Derivatives of the distance and of its gradient, per column.
  DynamicArray<real> dDistance;
  DynamicArray<Real3> dGrad;
  // Derivatives of the weights: of the weight of vertex k in row k, one value per column.
  DynamicArray<real> dWeights;

  // The chart of the material point at the anchor point A of the contact (see
  // RimlsChartedMaterialPoint), 1-to-1 with the vertices, if charted: A = x0 - z, with x0 the
  // stage-start position of the sample and z its anchor offset. Its derivatives at fixed A, per
  // column as dWeights, and wrt A: of α_k in row k, 3 values per row, and of β.
  bool charted = false;
  DynamicArray<real> alphas;
  real beta = 0_r;
  DynamicArray<real> dAlphas;
  DynamicArray<real> dBeta;
  DynamicArray<real> dAlphasAnchor;
  Real3 dBetaAnchor = {};
  // The frame of the chart (see rimls::RimlsMesh::ChartFrame), with its weights, 1-to-1 with the
  // vertices, and its derivatives at fixed A, per column as dWeights: of c_k in row k, and of the
  // reference normal.
  DynamicArray<real> frameWeights;
  DynamicArray<Real3> frameCoefs;
  Real3 frameRef = {};
  DynamicArray<Real3> dFrameCoefs;
  DynamicArray<Real3> dFrameRef;

  [[nodiscard]] int NumColumns() const {
    return kSpaceDim3 * (1 + isize(vertices));
  }
};

/**
 * @brief A sample of the actor of a RIMLS surface with self-contact, which does not see the surface
 * around itself (see CRimlsCollider::ExcludeSelfNeighborhood): its position at rest and, on a shell,
 * the vertices of its triangle, from which the geodesic distances to the other vertices start.
 */
struct RimlsSelfSample {
  static int constexpr kMaxCorners = 4;
  Real3 restPosition = {};
  std::array<int, kMaxCorners> corners = {};
  // 0 for straight-line distances.
  int numCorners = 0;
};

struct CRimlsCollider : NoCopy {
  rimls::RimlsParams params;
  rimls::RimlsMesh mesh;
  // Hash table of the vertices, with cells of the support radius.
  SpatialHashTable hashTable;
  // Vertex positions at zero displacement, in the actor's local frame.
  DynamicArray<Real3> referencePositions;
  // Node of the actor of each vertex, whose DoFs move the vertex. Empty if vertex i is node i.
  DynamicArray<int> vertexNodes;
  // Whether the surface is a two-sided shell rather than the boundary of a volume.
  bool twoSided = true;
  DynamicArray<Real3> positionsScratch;
  // The surface at the stage start, which defines the material points of the contacts.
  rimls::RimlsMesh meshStageStart;
  SpatialHashTable hashTableStageStart;
  DynamicArray<Real3> positionsScratchStageStart;

  // Contacts of a colliding actor with the surface in a reference state: whether each of its
  // contact samples was in contact.
  struct FrozenContacts {
    entt::entity colliding = entt::null;
    DynamicArray<int> inContact;
    // For each sample in contact, the index of its entry in stageStartJacobians, -1 for others.
    DynamicArray<int> stageStartJacobianIndices;
    DynamicArray<RimlsStageStartJacobian> stageStartJacobians;

    /// @brief Stage-start derivatives of a sample in contact, or nullptr.
    [[nodiscard]] RimlsStageStartJacobian const* FindStageStartJacobian(int sample) const {
      if (sample >= isize(stageStartJacobianIndices) || stageStartJacobianIndices[sample] < 0) {
        return nullptr;
      }
      return &stageStartJacobians[stageStartJacobianIndices[sample]];
    }
  };
  // While frozen, the queries of the surface keep the contacts of the reference state, and only
  // re-evaluate them: samples that were in contact stay in contact, and others stay out of contact,
  // whatever their distance. Back-propagation freezes the contacts of the step it differentiates, so
  // that the finite differences of its residual do not cross a change of the contacts (see
  // FreezeRimlsContacts). While capturing, the detection of the contacts at TimeStep::Current
  // records them; each colliding actor writes its own entry, which it alone queries.
  bool frozen = false;
  bool capturing = false;
  mutable DynamicArray<FrozenContacts> frozenContacts;

  /// @brief Entry of a colliding actor in frozenContacts, or nullptr.
  [[nodiscard]] FrozenContacts* FindFrozenContacts(entt::entity colliding) const {
    for (FrozenContacts& contacts : frozenContacts) {
      if (contacts.colliding == colliding) {
        return &contacts;
      }
    }
    return nullptr;
  }

  /**
   * @brief Material point of a contact (see rimls::RimlsMesh::MaterialPoint): the weights of the
   * vertices of the stage-start surface at the stage-start position of the sample, in the actor's
   * local frame.
   *
   * @return False if no vertex is within the support radius.
   */
  bool MaterialPoint(
      Real3 const& positionStageStart,
      DynamicArray<int>& outVertices,
      DynamicArray<real>& outWeights,
      RimlsSelfSample const* selfSample = nullptr) const;

  /// @brief Like @ref MaterialPoint, on the surface of the state that mesh holds.
  bool MaterialPointOnScratch(
      Real3 const& position,
      DynamicArray<int>& outVertices,
      DynamicArray<real>& outWeights,
      RimlsSelfSample const* selfSample = nullptr) const;

  // With self-contact, the distance at rest within which a sample of the actor does not see its own
  // surface (see ImlsColliderParams::selfContact), and 0 without.
  real selfExclusionRadius = 0_r;

  // On shells with self-contact, the distances along the edges of the rest mesh between the
  // vertices less than selfExclusionRadius apart along them, in CSR format: those from vertex i
  // are at [geodesicOffsets[i], geodesicOffsets[i + 1]), sorted by vertex. Empty without.
  DynamicArray<int> geodesicOffsets;
  DynamicArray<int> geodesicVertices;
  DynamicArray<real> geodesicDistances;

  /// @brief Computes geodesicOffsets, geodesicVertices and geodesicDistances: Dijkstra's algorithm
  /// over the edges of the triangles, at rest, from each vertex up to selfExclusionRadius.
  void ComputeGeodesicNeighborhoods(Span<Int3 const> triangles);

  /// @brief The distance along the rest mesh from a vertex to another (see geodesicOffsets), or
  /// infinity if not less than selfExclusionRadius.
  [[nodiscard]] real GeodesicDistance(int from, int to) const;

  /// @brief Whether a vertex is near a sample of the actor itself at rest: within
  /// selfExclusionRadius of it, along the surface from the corners of its triangle on shells (the
  /// distance to a corner plus the distance along the mesh from it), and in a straight line
  /// otherwise.
  [[nodiscard]] bool IsInSelfNeighborhood(int vertex, RimlsSelfSample const& sample) const;

  /// @brief Removes from candidates, the vertices near a sample of the actor itself, the vertices
  /// in its neighborhood (see IsInSelfNeighborhood). Does nothing if selfSample is null, for
  /// samples of other actors.
  void ExcludeSelfNeighborhood(DynamicArray<int>& candidates, RimlsSelfSample const* selfSample)
      const {
    if (!selfSample) {
      return;
    }
    auto const kept = std::ranges::remove_if(
        candidates, [&](int vertex) { return IsInSelfNeighborhood(vertex, *selfSample); });
    candidates.resize(isize(candidates) - isize(kept));
  }

  /**
   * @param[in] vertexNodesIn Node of each vertex, or empty if vertex i is node i.
   */
  CRimlsCollider(
      rimls::RimlsParams const& paramsIn,
      Span<Real3 const> referencePositionsIn,
      Span<Int3 const> triangles,
      Span<int const> vertexNodesIn,
      bool twoSidedIn,
      real spatialHashLoadFactor);

  [[nodiscard]] int VertexNode(int vertex) const {
    return vertexNodes.empty() ? vertex : vertexNodes[vertex];
  }

  /// @brief Position Σ_j w_j p_j of a material point, for the given displacements of the actor's
  /// nodes.
  [[nodiscard]] Real3 MaterialPointPosition(
      ColumnVectorView<real const> displacements,
      Span<int const> vertices,
      Span<real const> weights) const {
    Real3 position = {};
    for (int k = 0; k < isize(vertices); ++k) {
      position += weights[k] * VertexPosition(displacements, vertices[k]);
    }
    return position;
  }

  /// @brief Position of a vertex in the actor's local frame, for the given displacements of the
  /// actor's nodes.
  [[nodiscard]] Real3 VertexPosition(ColumnVectorView<real const> displacements, int vertex) const {
    int const offset = kSpaceDim3 * VertexNode(vertex);
    return referencePositions[vertex] +
        Real3{displacements[offset], displacements[offset + 1], displacements[offset + 2]};
  }
};

/// @brief Expands the bounds of the nodes of an actor to contain its RIMLS surface and the points that
/// may be in contact with it: their distance is only defined within the support radius of the
/// vertices, which are nodes. Without it, the broad phase drops the pairs whose bounds part while
/// their surfaces are within contact distance. The contact padding of the collider is added to
/// these bounds later. Runs after the bounds of the nodes are updated.
void ExpandBoundsToRimlsSurface(CRimlsCollider const& collider, CBoundingVolume& outBounds);

/// @brief Sets the RIMLS surface and its hash table to the vertices of the current state, and the
/// stage-start surface to those of the stage start.
void UpdateRimlsCollider(
    CFinalDisplacementRef<TimeStep::Current> const& displacementsRef,
    CFinalDisplacementRef<TimeStep::StageStart> const& displacementsStageStartRef,
    CRimlsCollider& outCollider);

/// @brief Sets both the RIMLS surface and the stage-start surface to the vertices of the stage
/// start.
void UpdateRimlsColliderStageStart(
    CFinalDisplacementRef<TimeStep::StageStart> const& displacementsRef,
    CRimlsCollider& outCollider);

/**
 * @brief Narrow phase against a RIMLS collider, with the interface of the collider queries of
 * mochi_contact.cpp.
 *
 * With empty colliderFeatureIndices, it detects the contacts of the given points with the surface
 * that @ref UpdateRimlsCollider last set, and outputs every field, with collider feature 0.
 * Otherwise, it is the second pass over contacts detected earlier, at the stage start, 1-to-1 with
 * the points: it outputs their positions relative to their material points in the given collider
 * state, and their distances to the stage-start surface, which friction and damping use with
 * explicit normals (an infinite distance, which cancels them, where there is no surface).
 *
 * The material point of a point is that of its stage-start position (see
 * CRimlsCollider::MaterialPoint), given in materialPositions, 1-to-1 with the points, or the point
 * itself if empty, for queries at the stage start.
 *
 * With slipOnStageStartNormal, for friction in the plane of the stage-start normal (explicit
 * normals), the Jacobians of the contacts move their material points with the blend of the vertices
 * in that plane, the normal of the stage-start surface at the stage-start position of the point (see
 * rimls::RimlsMesh::EvaluateContact): the forces of friction then map to the vertices as the
 * gradient of its energy. It requires materialPositions.
 *
 * With selfContact, the points are samples of the collider itself, which collide with it only with
 * self-contact (see CRimlsCollider::selfExclusionRadius), given selfSamples, 1-to-1 with the
 * points (see GetRimlsSelfSample): each evaluation of the surface for a point leaves out the
 * vertices near it at rest. Without them, a self pair yields no contacts.
 *
 * With materialPositions, the material point of a contact is the point of the surface charted at
 * its anchor point (see rimls::RimlsMesh::ChartPoint), on the stage-start surface, from the
 * vertices and weights of its material point: the anchor point is the stage-start blend of the
 * vertices plus the anchor point relative to it, given in anchorPoints for the points with a
 * nonzero entry in anchored (1-to-1 with the points, or empty for none), and the stage-start
 * position of the point otherwise. The contact position is relative to the stage-start blend, moved
 * with the charted point from the stage start (see RimlsChartedMaterialPoint), so that it is that
 * of the blend at the stage start, and the Jacobians move the material point with the Jacobians of
 * the charted point (see rimls::RimlsMesh::EvaluateContactWithPointJacobians).
 *
 * With non-empty frozenContacts, 1-to-1 with the points, it detects the contacts of the points with
 * a nonzero entry only, whatever their distance. With non-null outCaptured, 1-to-1 with the points,
 * it sets the entries of the points it detects to 1.
 *
 * @param[in] colliderDisplacements Displacements of the collider in the state of the query.
 * @param[in] thickness Half thickness of a two-sided surface; zero for a one-sided one.
 * @param[in] tolerance Contacts are the points whose distance is below it.
 */
void QueryRimlsCollider(
    CRimlsCollider const& collider,
    ColumnVectorView<real const> colliderDisplacements,
    real thickness,
    bool selfContact,
    TransformRT const& worldFromColliding,
    TransformRT const& worldFromCollider,
    Span<Real3 const> positionsInColliding,
    real tolerance,
    Span<int const> colliderFeatureIndices,
    DynamicArray<int>& outIndices,
    DynamicArray<int>* outColliderFeatureIndices,
    DynamicArray<Real3>& outPosColliding,
    SdfInfo& outSdf,
    bool& outIsSdfGradUnitary,
    int* outNDofs,
    DynamicArray<real>* outColliderIntegrationWeights,
    DynamicArray<VMatrix3x3r>* outJacColliderFromWorld,
    WideColliderJacDofs* outJacWorldFromDofsWide,
    Span<Real3 const> materialPositions = {},
    Span<int const> frozenContacts = {},
    Span<int> outCaptured = {},
    bool slipOnStageStartNormal = false,
    Span<RimlsSelfSample const> selfSamples = {},
    Span<int const> anchored = {},
    Span<Real3 const> anchorPoints = {});

/**
 * @brief Material point of a contact charted at its anchor point (see QueryRimlsCollider): with p̄
 * the stage-start blend Σ_j w_j p0_j of the vertices of its material point, and X(P) the position
 * on the surface P of the chart (α, β) of the anchor point A on the stage-start surface P0 (see
 * rimls::RimlsMesh::ChartedPosition), the material point on P is p̄ + X(P) - X(P0), which is p̄ on
 * P0 and moves with X.
 */
/**
 * @brief The lever of the charted point of a contact (see RimlsChartedMaterialPoint), from the
 * height β of its anchor point above the stage-start frame of its material point, on a surface of
 * half thickness thickness: the height above the contact surface on the side of the sample (side,
 * see RimlsSampleSide), β - side thickness, with or without an anchor, so that creating an anchor
 * does not move the lever. The reaction then acts on the contact surface, offset along the frame
 * normal by the depth of the anchor point below it: on a two-sided shell, whose contact surface is
 * far from its mid-surface, it leaves out the moment of the contact skin.
 */
[[nodiscard]] real RimlsLever(real beta, real thickness, real side);

/**
 * @brief The side of the stage-start frame of a material point (see RimlsChartedMaterialPoint) that
 * the stage-start position of its sample is on: 1 above, along the frame normal, and -1 below. It
 * changes only where the sample crosses the blend of the material point, deep in a contact. The
 * vertices are those of the frame of the material point, with their weights in the material point
 * and in the frame (see rimls::RimlsMesh::FrameSupport).
 */
[[nodiscard]] real RimlsSampleSide(
    rimls::RimlsMesh const& meshStageStart,
    Real3 const& sample,
    Span<int const> vertices,
    Span<real const> weights,
    Span<real const> frameWeights);

struct RimlsChartedMaterialPoint {
  Real3 blendStageStart = {};
  Real3 chartedStageStart = {};
  // The vertices of the frame of the material point, with their weights in the material point and
  // in the frame (see rimls::RimlsMesh::FrameSupport).
  DynamicArray<int> vertices;
  DynamicArray<real> weights;
  DynamicArray<real> frameWeights;
  DynamicArray<real> alphas;
  real beta = 0_r;
  DynamicArray<Real3> frameCoefs;
  Real3 frameRef = {};

  /// @brief Charts the anchor point on the stage-start surface: the blend plus anchorRelative, or
  /// unanchoredPoint if null, with its lever (see RimlsLever) on a surface of half thickness
  /// thickness. False if the material point has no frame normal.
  bool Chart(
      rimls::RimlsMesh const& meshStageStart,
      rimls::RimlsParams const& params,
      Real3 const* anchorRelative,
      Real3 const& unanchoredPoint,
      real thickness,
      Span<int const> pointVertices,
      Span<real const> pointWeights);

  /// @brief The material point on a surface.
  [[nodiscard]] Real3 Position(rimls::RimlsMesh const& mesh) const {
    return blendStageStart +
        (mesh.ChartedPosition(
             MakeConstSpan(vertices),
             MakeConstSpan(weights),
             MakeConstSpan(frameWeights),
             MakeConstSpan(alphas),
             beta,
             MakeConstSpan(frameCoefs),
             frameRef) -
         chartedStageStart);
  }
};

/**
 * @brief The Active friction anchors of samples of a colliding actor on a RIMLS collider, for the
 * charts of their material points (see QueryRimlsCollider): outAnchored[i] is 1 for the samples
 * sampleOf(i), i < numPoints, with an anchor, whose point relative to the stage-start blend of its
 * material point is outAnchorPoints[i]. Both are left empty if no sample has an anchor.
 */
void GetRimlsAnchorPoints(
    entt::registry const& reg,
    entt::entity colliding,
    entt::entity collider,
    int numPoints,
    std::function<int(int)> const& sampleOf,
    DynamicArray<int>& outAnchored,
    DynamicArray<Real3>& outAnchorPoints);

/// @brief Maps the contact samples of a colliding actor to the frame of a collider, at a time step.
struct RimlsSampleFrame {
  Span<Real3 const> samples;
  TransformRT colliderFromColliding;

  [[nodiscard]] Real3 operator()(int sample) const {
    return colliderFromColliding.TransformPoint(samples[sample]);
  }
};

/// @brief The sample positions of a colliding actor in the frame of a RIMLS collider, at
/// TimeStep::Current or TimeStep::StageStart. Defined in mochi_contact.cpp.
template <TimeStep kTimeStep>
[[nodiscard]] RimlsSampleFrame
GetRimlsSampleFrame(entt::registry const& reg, entt::entity colliding, entt::entity collider);

/// @brief For a sample of an actor colliding with its own RIMLS surface with self-contact (see
/// CRimlsCollider::selfExclusionRadius), sets outSample to it (see RimlsSelfSample) and returns it,
/// for CRimlsCollider::ExcludeSelfNeighborhood; null otherwise.
[[nodiscard]] RimlsSelfSample const* GetRimlsSelfSample(
    entt::registry const& reg,
    entt::entity colliding,
    entt::entity collider,
    int sample,
    RimlsSelfSample& outSample);

/**
 * @brief Freezes the contacts of the given actors with RIMLS surfaces (see CRimlsCollider::frozen)
 * to those that detect() finds, a collision detection at TimeStep::Current. The RIMLS colliders
 * must be among the actors, with every actor that collides with them. The frozen contacts also get
 * their stage-start derivatives (see RimlsStageStartJacobian).
 */
void FreezeRimlsContacts(
    entt::registry& reg,
    Span<entt::entity const> actors,
    std::function<void()> const& detect);

/**
 * @brief Gradient of the energy of contacts with a RIMLS surface wrt the stage-start state, with the
 * terms that the stage-start derivatives of FreezeRimlsContacts give: those of the distance, the
 * friction normal and the material points, which move with the stage-start state of the surface.
 *
 * Takes the response of the contacts in pointRange of a query with GradTarget::Previous, with the
 * stage-start energy gradients (see BatchStageStartEnergyGrads). Replaces each force with minus the
 * gradient wrt the stage-start position of the sample, which the colliding Jacobians map to the
 * DoFs of the colliding actor, and adds the gradient wrt the stage-start positions of the vertices,
 * weighted by the integration weights of the samples, to the DoFs of the collider in outRes, from
 * colliderDofsOffset. The displacements are those of the collider, current and at the stage start.
 *
 * @return False, changing nothing, if a contact has no stage-start derivatives.
 */
bool AssembleRimlsStageStartGradient(
    CRimlsCollider const& collider,
    CRimlsCollider::FrozenContacts const& frozen,
    ContactDetectionResult const& query,
    Interval<int> pointRange,
    Span<real const> intWeights,
    ColumnVectorView<real const> displacements,
    ColumnVectorView<real const> displacementsStageStart,
    int colliderDofsOffset,
    CollisionResponseResult& inOutResponse,
    ColumnVectorView<real> outRes);

/**
 * @brief Back-propagates the slip p - p0 of a frozen contact with a RIMLS surface, relative to its
 * material point, p - p0 = x - x0 - Σ_k w_k (v_k - v0_k), with w the weights of the material point
 * (see RimlsStageStartJacobian), which depend on the stage-start state. Given the adjoint slipBar of
 * the slip, adds its gradient wrt the displacements of the collider, current and at the stage start,
 * to outCurr and outPrev, and returns that wrt the stage-start position x0 of the sample through the
 * weights. The caller adds the terms of the sample, slipBar for x and -slipBar for x0. The
 * displacements are those of the collider, current and at the stage start.
 *
 * For a charted contact (see RimlsStageStartJacobian::charted), p - p0 = x - x0 - (X(P) - X(P0))
 * instead, with X the charted point, at the anchor point A = x0 - z: the vertices move it by their
 * Jacobians K_j at either time, the chart and its frame (see rimls::RimlsMesh::ChartFrame) depend
 * on the stage-start state, and the chart on A. The returned gradient wrt x0 includes that through
 * A, and outAnchorOffsetGrad gets that wrt the anchor offset z through A (zero otherwise). The
 * surfaces must hold the states of the step.
 */
[[nodiscard]] Real3 AddRimlsSlipAdjoint(
    CRimlsCollider const& collider,
    RimlsStageStartJacobian const& jacobian,
    Real3 const& slipBar,
    ColumnVectorView<real const> displacements,
    ColumnVectorView<real const> displacementsStageStart,
    ColumnVectorView<real> outCurr,
    ColumnVectorView<real> outPrev,
    Real3& outAnchorOffsetGrad);

/**
 * @brief Terms of a charted contact (see RimlsStageStartJacobian::charted) in the solve adjoint of
 * its anchor offset z, given a displacement mu of the collider DoFs: the move Σ_j K_j mu_j of its
 * charted point X, with K_j its Jacobians on the current surface, and the derivatives wrt the
 * anchor point A, column c for A_c, of the move D = X(P) - X(P0) of the step (outDMoveDAnchor) and
 * of Σ_j K_j mu_j (outDJacMoveDAnchor). The surfaces must hold the states of the step.
 */
void RimlsChartedAnchorSolveTerms(
    CRimlsCollider const& collider,
    RimlsStageStartJacobian const& jacobian,
    ColumnVectorView<real const> displacements,
    ColumnVectorView<real const> displacementsStageStart,
    ColumnVectorView<real const> mu,
    Real3& outJacMove,
    std::array<Real3, 3>& outDMoveDAnchor,
    std::array<Real3, 3>& outDJacMoveDAnchor);

/**
 * @brief Back-propagates an adjoint gBar of the RIMLS gradient g = ∂d/∂x of a frozen contact, at
 * the end of the step or at its stage start: g depends on the position x of the sample and on the
 * positions p_j of the vertices of the surface at that time, so gBar . g has gradient H gBar wrt
 * x, with H = ∂g/∂x, and (∂(∂d/∂p_j)/∂x) gBar wrt p_j. Both are directional derivatives along
 * gBar, which it evaluates by central differences of the distance gradients. Adds the gradient wrt
 * the vertices to outGrad, in the DoFs of the collider, and returns that wrt x, in the frame of the
 * collider. On a two-sided surface, the contact gradient is that of |d|, which flips g below the
 * surface.
 *
 * @note The surfaces must hold the states of the step, as when its contacts are frozen.
 */
[[nodiscard]] Real3 AddRimlsGradientAdjoint(
    entt::registry const& reg,
    entt::entity colliding,
    entt::entity collider,
    int sample,
    bool stageStart,
    Real3 const& gBar,
    ColumnVectorView<real> outGrad);

/**
 * @brief Re-expresses the positions of the contacts of an actor with RIMLS surfaces relative to the
 * material points that the contacts will have in the next step, those of the surface at their
 * current positions, so that the friction anchors that UpdateFrictionAnchors computes from them
 * stay at the same place. Call at the end of a step, after AdvanceFrictionAnchorOffsets: it
 * changes ContactDetectionResult::posColliding, which the step no longer uses.
 */
void RebaseRimlsFrictionAnchors(entt::registry& reg, entt::entity colliding);

/// @brief Undoes @ref FreezeRimlsContacts.
void UnfreezeRimlsContacts(entt::registry& reg, Span<entt::entity const> actors);

namespace rimls_contact {
void InitializeOnce(entt::registry& reg);

/// @brief Whether the contacts of a colliding actor with a collider are on the collider's RIMLS
/// surface: those of every actor with a collider that has one, but for the own contacts of a shell
/// whose surface has no self-contact (see TagRimlsSelfContact), which are those of its point cloud
/// (see PointCloudColliderParams::selfContact).
[[nodiscard]] inline bool
UsesRimlsSurface(entt::registry const& reg, entt::entity colliding, entt::entity collider) {
  return reg.all_of<CRimlsCollider>(collider) &&
      (colliding != collider || reg.all_of<TagRimlsSelfContact>(collider));
}

/// @brief Gives a shell actor with a nodal point-cloud collider, or a soft actor, a RIMLS surface
/// (see experimental::EnableImlsCollider).
void Enable(
    entt::registry& reg,
    entt::entity e,
    experimental::ImlsColliderParams const& params,
    Error& error);
} // namespace rimls_contact

} // namespace mochi
