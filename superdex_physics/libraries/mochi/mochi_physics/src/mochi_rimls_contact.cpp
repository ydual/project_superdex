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

#include "mochi_rimls_contact.h"

#include "mochi_active_collisions.h"
#include "mochi_contact.h"
#include "mochi_discretization_components.h"
#include "mochi_point_cloud_contact.h"
#include "mochi_shell.h"

#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/simd.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <variant>

namespace mochi {

static SpatialHashTable
CreateRimlsHashTable(real radius, int numVertices, real spatialHashLoadFactor) {
  MOCHI_ASSERT(radius > 0_r && numVertices > 0 && spatialHashLoadFactor > 0_r);
  double const minNumBins =
      std::ceil(static_cast<double>(numVertices) / static_cast<double>(spatialHashLoadFactor));
  MOCHI_ASSERT(minNumBins >= 1.0 && minNumBins <= double(std::numeric_limits<int>::max()));
  // The hash table returns at least the points within one cell size of a query position, in the
  // infinity norm: cells of the support radius cover the support.
  return {radius, numVertices, static_cast<int>(minNumBins)};
}

CRimlsCollider::CRimlsCollider(
    rimls::RimlsParams const& paramsIn,
    Span<Real3 const> referencePositionsIn,
    Span<Int3 const> triangles,
    Span<int const> vertexNodesIn,
    bool twoSidedIn,
    real spatialHashLoadFactor)
    : params(paramsIn),
      mesh(isize(referencePositionsIn), triangles),
      hashTable(CreateRimlsHashTable(
          paramsIn.radius,
          isize(referencePositionsIn),
          spatialHashLoadFactor)),
      referencePositions(referencePositionsIn.begin(), referencePositionsIn.end()),
      vertexNodes(vertexNodesIn.begin(), vertexNodesIn.end()),
      twoSided(twoSidedIn),
      positionsScratch(referencePositionsIn.begin(), referencePositionsIn.end()) {
  MOCHI_ASSERT_VERBOSE(vertexNodes.empty() || isize(vertexNodes) == isize(referencePositions));
  mesh.UpdatePositions(MakeConstSpan(positionsScratch));
  for (int i = 0; i < isize(positionsScratch); ++i) {
    hashTable.AddPoint(i, positionsScratch[i]);
  }
}

template <TimeStep kTimeStep>
void UpdateRimlsCollider(
    CFinalDisplacementRef<kTimeStep> const& displacementsRef,
    CRimlsCollider& outCollider) {
  ColumnVectorView<real const> const displacements = displacementsRef.value;
  int const numVertices = isize(outCollider.referencePositions);
  MOCHI_ASSERT_VERBOSE(
      outCollider.vertexNodes.empty() ? displacements.size() == kSpaceDim3 * numVertices
                                      : displacements.size() % kSpaceDim3 == 0);
  outCollider.hashTable.Reset();
  for (int i = 0; i < numVertices; ++i) {
    Real3 const position = outCollider.VertexPosition(displacements, i);
    outCollider.positionsScratch[i] = position;
    outCollider.hashTable.AddPoint(i, position);
  }
  outCollider.mesh.UpdatePositions(MakeConstSpan(outCollider.positionsScratch));
}

template void UpdateRimlsCollider<TimeStep::Current>(
    CFinalDisplacementRef<TimeStep::Current> const&,
    CRimlsCollider&);
template void UpdateRimlsCollider<TimeStep::StageStart>(
    CFinalDisplacementRef<TimeStep::StageStart> const&,
    CRimlsCollider&);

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
    Span<int const> frozenAnchors) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(frozenAnchors.empty() || isize(frozenAnchors) == isize(positionsInColliding));

  // The gradient of the RIMLS distance is close to unitary, but not exactly.
  outIsSdfGradUnitary = false;

  TransformRT const colliderFromColliding = Invert(worldFromCollider) * worldFromColliding;
  VMatrix3x3r const colliderRotT = ToVMatrix3x3Transpose(worldFromCollider.GetRotation());
  if (outJacColliderFromWorld != nullptr) {
    outJacColliderFromWorld->resize_noinit(1);
    (*outJacColliderFromWorld)[0] = colliderRotT;
  }

  int const numPoints = isize(positionsInColliding);

  // Second pass over contacts detected earlier: positions relative to the anchor vertices in the
  // given state. The distance is not evaluated: an infinite distance cancels friction and damping.
  if (!colliderFeatureIndices.empty()) {
    MOCHI_ASSERT_VERBOSE(isize(colliderFeatureIndices) == numPoints);
    outIndices.resize_noinit(numPoints);
    std::iota(outIndices.begin(), outIndices.end(), 0);
    outPosColliding.resize_noinit(numPoints);
    outSdf.resize_noinit(numPoints);
    for (int i = 0; i < numPoints; ++i) {
      int const anchor = colliderFeatureIndices[i];
      Real3 const anchorPosition = collider.VertexPosition(colliderDisplacements, anchor);
      Real3 const relative =
          colliderFromColliding.TransformPoint(positionsInColliding[i]) - anchorPosition;
      outPosColliding[i] = relative;
      outSdf.val[i] = kInf;
      real const norm = Norm(relative);
      outSdf.grad[i] = norm > 0_r ? relative / norm : Real3{0_r, 0_r, 1_r};
    }
    return;
  }

  outIndices.clear();
  outPosColliding.clear();
  outSdf.clear();
  MOCHI_ASSERT_VERBOSE(outColliderFeatureIndices && outJacWorldFromDofsWide);
  outColliderFeatureIndices->clear();
  outJacWorldFromDofsWide->clear();
  if (outColliderIntegrationWeights != nullptr) {
    outColliderIntegrationWeights->clear();
  }
  // Nonzero even without contacts: it marks the collider as deformable.
  int maxRowSize = kSpaceDim3;

  // Self-contact needs the vertices near the sample on the surface to be excluded from its
  // support, which is not implemented.
  if (!selfContact) {
    Span<Real3 const> const vertexPositions = collider.mesh.Positions();
    DynamicArray<int> candidates;
    DynamicArray<int> vertexIndices;
    DynamicArray<NdArray<real, 3, 3>> vertexJacs;
    DynamicArray<int> rowInds;
    DynamicArray<Vec4r> rowJac;
    bool const frozen = !frozenAnchors.empty();
    for (int i = 0; i < numPoints; ++i) {
      int const fixedAnchor = frozen ? frozenAnchors[i] : -1;
      if (frozen && fixedAnchor < 0) {
        continue;
      }
      Real3 const x = colliderFromColliding.TransformPoint(positionsInColliding[i]);
      candidates.clear();
      collider.hashTable.IteratePointsNearPosition(x, [&](int vertexIndex) {
        candidates.push_back(vertexIndex);
      });
      if (candidates.empty()) {
        continue;
      }
      // The hash table visits bins in an order that depends on the query cell.
      std::sort(candidates.begin(), candidates.end());

      real distance = 0_r;
      Real3 grad;
      int anchor = -1;
      if (!collider.mesh.EvaluateContact(
              x,
              MakeConstSpan(candidates),
              collider.params,
              distance,
              grad,
              anchor,
              vertexIndices,
              vertexJacs,
              fixedAnchor)) {
        continue;
      }

      // Two-sided shell: the contact distance is |d| - thickness. One-sided boundary of a volume:
      // the contact distance is d, negative inside.
      real const side = (collider.twoSided && distance < 0_r) ? -1_r : 1_r;
      real const contactDistance = side * distance - thickness;
      if (!frozen && !(contactDistance < tolerance)) {
        continue;
      }

      outIndices.push_back(i);
      outColliderFeatureIndices->push_back(anchor);
      outPosColliding.push_back(x - vertexPositions[anchor]);
      outSdf.val.push_back(contactDistance);
      outSdf.grad.push_back(side * grad);
      if (outColliderIntegrationWeights != nullptr) {
        outColliderIntegrationWeights->push_back(1_r);
      }

      // Jacobian of the world position of the material point wrt each DoF: the columns of the
      // vertex Jacobians, rotated to the world frame.
      rowInds.clear();
      rowJac.clear();
      for (int v = 0; v < isize(vertexIndices); ++v) {
        auto const& jac = vertexJacs[v];
        for (int d = 0; d < kSpaceDim3; ++d) {
          Real3 const column =
              worldFromCollider.GetRotation() * Real3{jac[0][d], jac[1][d], jac[2][d]};
          rowInds.push_back(kSpaceDim3 * collider.VertexNode(vertexIndices[v]) + d);
          rowJac.push_back(Load<kSpaceDim3, Vec4r>(&column[0]));
        }
      }
      outJacWorldFromDofsWide->AppendRow(MakeConstSpan(rowInds), MakeConstSpan(rowJac));
      maxRowSize = Max(maxRowSize, isize(rowInds));
    }
  }

  if (outNDofs != nullptr) {
    *outNDofs = maxRowSize;
  }
}

void FreezeRimlsContacts(entt::registry& reg, Span<entt::entity const> actors) {
  for (entt::entity const e : actors) {
    if (auto* collider = reg.try_get<CRimlsCollider>(e)) {
      collider->frozen = true;
      collider->frozenContacts.clear();
    }
  }
  for (entt::entity const colliding : actors) {
    auto const* collisions =
        reg.try_get<CActiveCollisions</*kIsSync*/ true, TimeStep::Current> const>(colliding);
    if (!collisions) {
      continue;
    }
    for (ActiveCollision const& collision : *collisions) {
      auto* collider = reg.try_get<CRimlsCollider>(collision.colliderEntity);
      if (!collider) {
        continue;
      }
      MOCHI_ASSERT(
          collider->frozen, "The RIMLS collider must be among the actors whose contacts are frozen.");
      auto it = std::find_if(
          collider->frozenContacts.begin(),
          collider->frozenContacts.end(),
          [&](CRimlsCollider::FrozenContacts const& c) { return c.colliding == colliding; });
      if (it == collider->frozenContacts.end()) {
        collider->frozenContacts.push_back({.colliding = colliding});
        it = collider->frozenContacts.end() - 1;
      }
      ContactDetectionResult const& result = collision.collisionResult;
      MOCHI_ASSERT_VERBOSE(
          result.colliderFeatureIndices.size() == result.sampleIndices.size(),
          "Expected an anchor vertex per contact.");
      for (int k = 0; k < isize(result.sampleIndices); ++k) {
        int const sample = result.sampleIndices[k];
        if (sample >= isize(it->anchors)) {
          it->anchors.resize(sample + 1, -1);
        }
        // The contacts that the stage-start pass appends follow the detected ones, and may have the
        // same sample with another anchor. Keep the detected contact: the stage-start pass appends
        // the others again at each evaluation.
        if (it->anchors[sample] < 0) {
          it->anchors[sample] = result.colliderFeatureIndices[k];
        }
      }
    }
  }
}

void UnfreezeRimlsContacts(entt::registry& reg, Span<entt::entity const> actors) {
  for (entt::entity const e : actors) {
    if (auto* collider = reg.try_get<CRimlsCollider>(e)) {
      collider->frozen = false;
      collider->frozenContacts.clear();
    }
  }
}

namespace rimls_contact {
void InitializeOnce(entt::registry& reg) {
  ecs::RegisterComponent<CRimlsCollider>(reg);
  ecs::RegisterComponent<TagDeformableFrictionAnchors>(reg);
}

static void EnableForShell(
    entt::registry& reg,
    entt::entity e,
    rimls::RimlsParams const& rimlsParams,
    Error& error) {
  MOCHI_ERROR_IF_NOT(
      reg.all_of<TagUsePointCloudContact>(e),
      error,
      "IMLS colliders require a shell with ColliderType::PointCloud.");
  MOCHI_ERROR_RETURN(error);
  // The anchor vertex of a contact is its collider feature, which the point-cloud code paths read
  // as a collider point: they must be the mesh nodes.
  MOCHI_ERROR_IF_NOT(
      std::holds_alternative<NodalColliderDiscretization>(
          reg.get<CColliderPointCloudDiscretization const>(e).value),
      error,
      "IMLS colliders require a nodal point cloud: leave colliderTriangleElementType unset.");
  MOCHI_ERROR_RETURN(error);

  // A sample at the edge of the contact range must still have vertices in its support.
  auto const& pointCloudParams = reg.get<CPointCloudColliderParams const>(e);
  real const contactRange =
      pointCloudParams.radius +
      reg.get<CContactParams const>(e).GetPenaltyThresholdDist(/*addPadding*/ true);
  MOCHI_ERROR_IF_NOT(
      rimlsParams.radius > contactRange,
      error,
      "IMLS collider radius must exceed the point-cloud radius plus the penalty threshold.");
  MOCHI_ERROR_RETURN(error);

  TriangularMesh const& mesh = *reg.get<CTriangularMesh const>(e).mesh;
  reg.emplace_or_replace<CRimlsCollider>(
      e,
      rimlsParams,
      mesh.GetNodeCoordinates(),
      mesh.GetElementConnectivity(),
      /*vertexNodes=*/Span<int const>{},
      /*twoSided=*/true,
      pointCloudParams.spatialHashLoadFactor);
}

static void EnableForSoft(
    entt::registry& reg,
    entt::entity e,
    rimls::RimlsParams const& rimlsParams,
    Error& error) {
  bool const isRomOrNested = reg.any_of<TagRomActor, TagNestedSoftActor>(e);
  MOCHI_ERROR_IF(
      isRomOrNested, error, "IMLS colliders are not supported for ROM or nested soft actors.");
  MOCHI_ERROR_RETURN(error);
  bool const hasOtherSurface = reg.any_of<TagHasDeepFlowCollider, TagUseDeformableContactSkin>(e);
  MOCHI_ERROR_IF(
      hasOtherSurface,
      error,
      "IMLS colliders are not supported for soft actors with a deep flow or a contact skin.");
  MOCHI_ERROR_RETURN(error);
  auto const* colliderInfo = reg.try_get<CColliderInfo const>(e);
  MOCHI_ERROR_IF_NOT(
      colliderInfo && colliderInfo->type == ColliderType::Sdf,
      error,
      "IMLS colliders require a soft actor with ColliderType::Sdf.");
  MOCHI_ERROR_RETURN(error);

  // A sample at the edge of the contact range must still have vertices in its support.
  real const contactRange =
      reg.get<CContactParams const>(e).GetPenaltyThresholdDist(/*addPadding*/ true);
  MOCHI_ERROR_IF_NOT(
      rimlsParams.radius > contactRange,
      error,
      "IMLS collider radius must exceed the penalty threshold.");
  MOCHI_ERROR_RETURN(error);

  // The surface is the boundary of the tetrahedral mesh, on its boundary nodes only: interior nodes
  // have no normal. Vertices are the boundary nodes in increasing order, so the DoF indices of a
  // contact's Jacobian row stay sorted like its vertices.
  TetrahedralMesh const& tetMesh = *reg.get<CTetrahedralMesh const>(e).mesh;
  Span<Int3 const> const boundaryFaces = tetMesh.GetBoundaryFacesConnectivity();
  MOCHI_ERROR_IF(boundaryFaces.empty(), error, "The tetrahedral mesh has no boundary faces.");
  MOCHI_ERROR_RETURN(error);
  Span<Real3 const> const nodeCoordinates = tetMesh.GetNodeCoordinates();
  DynamicArray<int> vertexOfNode;
  vertexOfNode.resize(isize(nodeCoordinates), -1);
  for (Int3 const& face : boundaryFaces) {
    for (int k = 0; k < 3; ++k) {
      vertexOfNode[face[k]] = 0;
    }
  }
  DynamicArray<int> vertexNodes;
  DynamicArray<Real3> vertexPositions;
  for (int node = 0; node < isize(vertexOfNode); ++node) {
    if (vertexOfNode[node] >= 0) {
      vertexOfNode[node] = isize(vertexNodes);
      vertexNodes.push_back(node);
      vertexPositions.push_back(nodeCoordinates[node]);
    }
  }
  DynamicArray<Int3> triangles;
  triangles.reserve(isize(boundaryFaces));
  for (Int3 const& face : boundaryFaces) {
    triangles.push_back(Int3{vertexOfNode[face[0]], vertexOfNode[face[1]], vertexOfNode[face[2]]});
  }

  // Same load factor as the default for point-cloud colliders.
  real const spatialHashLoadFactor = PointCloudColliderParams{}.spatialHashLoadFactor;
  reg.emplace_or_replace<CRimlsCollider>(
      e,
      rimlsParams,
      MakeConstSpan(vertexPositions),
      MakeConstSpan(triangles),
      MakeConstSpan(vertexNodes),
      /*twoSided=*/false,
      spatialHashLoadFactor);
}

void Enable(
    entt::registry& reg,
    entt::entity e,
    experimental::ImlsColliderParams const& params,
    Error& error) {
  bool const isShell = reg.all_of<TagShellActor>(e);
  MOCHI_ERROR_IF_NOT(
      isShell || reg.all_of<TagSoftActor>(e),
      error,
      "IMLS colliders are only supported for shell and soft actors.");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF_NOT(
      params.sigmaR > 0_r && params.sigmaN > 0_r,
      error,
      "IMLS collider sigmaR and sigmaN must be positive.");
  MOCHI_ERROR_RETURN(error);

  rimls::RimlsParams const rimlsParams{
      .radius = params.radius, .sigmaR = params.sigmaR, .sigmaN = params.sigmaN};
  if (isShell) {
    EnableForShell(reg, e, rimlsParams, error);
  } else {
    EnableForSoft(reg, e, rimlsParams, error);
  }
  MOCHI_ERROR_RETURN(error);

  UpdateRimlsCollider(
      reg.get<CFinalDisplacementRef<TimeStep::Current> const>(e), reg.get<CRimlsCollider>(e));
  // Contacts are positioned relative to their anchor vertex, which follows the material.
  reg.emplace_or_replace<TagDeformableFrictionAnchors>(e);
}
} // namespace rimls_contact

} // namespace mochi
