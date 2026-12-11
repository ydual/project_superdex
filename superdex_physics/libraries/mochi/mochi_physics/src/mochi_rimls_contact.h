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
#include "mochi_ecs.h"

#include <mochi_core/contact/contact_types.h>
#include <mochi_core/contact/rimls.h>
#include <mochi_core/geometry/spatial_hash_table.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/transform_rt.h>
#include <mochi_core/utils/vmatrix.h>
#include <mochi_physics/mochi_physics_experimental.h>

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
 * A contact is a colliding sample within the contact range of the surface. It is anchored to a
 * vertex of the surface (its collider feature), which moves the contact tangentially, while the
 * normal coupling to the actor's DoFs is the exact gradient of the distance (see
 * rimls::RimlsMesh::EvaluateContact). Contact positions are relative to that vertex, so the contacts
 * keep friction anchors (see TagDeformableFrictionAnchors).
 *
 * @note mesh and hashTable are scratch state, overwritten with the vertices of the state being
 * evaluated (see UpdateRimlsCollider), like CSpatialHashTable.
 * @note Limitations: no self-contact (a self pair yields no contacts), a sample deeper than the
 * support radius below a one-sided surface finds no vertices and so no contact, and with
 * ExperimentalEvalParams::explicitNormals the stage-start distance is not evaluated, which cancels
 * friction and damping for these contacts.
 */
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

  // Contacts of a colliding actor with the surface in a reference state: the anchor vertex of each
  // of its contact samples, or -1 for a sample without contact.
  struct FrozenContacts {
    entt::entity colliding = entt::null;
    DynamicArray<int> anchors;
  };
  // While frozen, the queries of the surface keep the contacts of the reference state and their
  // anchor vertices, and only re-evaluate the distance and its gradients: samples that were not in
  // contact stay out of contact, whatever their distance. Back-propagation freezes the contacts of
  // the step it differentiates, so that the finite differences of its residual do not cross a
  // change of anchor (see FreezeRimlsContacts).
  bool frozen = false;
  DynamicArray<FrozenContacts> frozenContacts;

  /// @brief Anchor vertex of a sample of a colliding actor in the frozen reference state, or -1.
  [[nodiscard]] int FrozenAnchor(entt::entity colliding, int sample) const {
    for (FrozenContacts const& contacts : frozenContacts) {
      if (contacts.colliding == colliding) {
        return sample < isize(contacts.anchors) ? contacts.anchors[sample] : -1;
      }
    }
    return -1;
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

  /// @brief Position of a vertex in the actor's local frame, for the given displacements of the
  /// actor's nodes.
  [[nodiscard]] Real3 VertexPosition(ColumnVectorView<real const> displacements, int vertex) const {
    int const offset = kSpaceDim3 * VertexNode(vertex);
    return referencePositions[vertex] +
        Real3{displacements[offset], displacements[offset + 1], displacements[offset + 2]};
  }
};

/// @brief Sets the RIMLS surface and its hash table to the vertices of the given state.
template <TimeStep kTimeStep>
void UpdateRimlsCollider(
    CFinalDisplacementRef<kTimeStep> const& displacementsRef,
    CRimlsCollider& outCollider);

/**
 * @brief Narrow phase against a RIMLS collider, with the interface of the collider queries of
 * mochi_contact.cpp.
 *
 * With empty colliderFeatureIndices, it detects the contacts of the given points with the surface
 * that @ref UpdateRimlsCollider last set, and outputs every field. Otherwise, the points are
 * 1-to-1 with colliderFeatureIndices (the anchor vertices of contacts detected earlier), and it
 * outputs their positions relative to the anchors in the given collider state, with an infinite
 * distance.
 *
 * With non-empty frozenAnchors, 1-to-1 with the points, it detects the contacts of the points with a
 * non-negative frozen anchor only, anchored to it, whatever their distance.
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
    Span<int const> frozenAnchors = {});

/**
 * @brief Freezes the contacts of the given actors with RIMLS surfaces to those of the last
 * collision detection at TimeStep::Current (see CRimlsCollider::frozen). The RIMLS colliders must
 * be among the actors, with every actor that collides with them.
 */
void FreezeRimlsContacts(entt::registry& reg, Span<entt::entity const> actors);

/// @brief Undoes @ref FreezeRimlsContacts.
void UnfreezeRimlsContacts(entt::registry& reg, Span<entt::entity const> actors);

namespace rimls_contact {
void InitializeOnce(entt::registry& reg);

/// @brief Gives a shell actor with a nodal point-cloud collider, or a soft actor, a RIMLS surface
/// (see experimental::EnableImlsCollider).
void Enable(
    entt::registry& reg,
    entt::entity e,
    experimental::ImlsColliderParams const& params,
    Error& error);
} // namespace rimls_contact

} // namespace mochi
