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
 * @brief RIMLS (robust implicit moving least squares) surface of a shell actor with a point-cloud
 * collider. When present, other actors detect contact with the shell against this smooth surface
 * instead of against the spheres of the point cloud (see QueryPointCloud).
 *
 * A contact is a colliding sample within the contact range of the surface. Its distance is
 * |d| - thickness, where d is the RIMLS distance and the thickness is the point-cloud radius: the
 * shell is two-sided. The contact is anchored to a vertex of the shell (its collider feature),
 * which moves the contact tangentially, while the normal coupling to the shell's DoFs is the exact
 * gradient of the distance (see rimls::RimlsMesh::EvaluateContact). Contact positions are relative
 * to that vertex, so the contacts keep friction anchors (see TagDeformableFrictionAnchors).
 *
 * @note mesh and hashTable are scratch state, overwritten with the vertices of the state being
 * evaluated (see UpdateRimlsCollider), like CSpatialHashTable.
 * @note Limitations: no self-contact (a self pair yields no contacts), and with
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
  DynamicArray<Real3> positionsScratch;

  CRimlsCollider(
      rimls::RimlsParams const& paramsIn,
      Span<Real3 const> referencePositionsIn,
      Span<Int3 const> triangles,
      real spatialHashLoadFactor);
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
 * @param[in] colliderDisplacements Displacements of the collider in the state of the query.
 * @param[in] thickness Half thickness of the shell.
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
    WideColliderJacDofs* outJacWorldFromDofsWide);

namespace rimls_contact {
void InitializeOnce(entt::registry& reg);

/// @brief Gives a shell actor with a nodal point-cloud collider a RIMLS surface (see
/// experimental::EnableImlsCollider).
void Enable(
    entt::registry& reg,
    entt::entity e,
    experimental::ImlsColliderParams const& params,
    Error& error);
} // namespace rimls_contact

} // namespace mochi
