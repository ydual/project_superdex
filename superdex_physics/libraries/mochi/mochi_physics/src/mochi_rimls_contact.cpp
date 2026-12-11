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

#include "mochi_contact.h"
#include "mochi_discretization_components.h"
#include "mochi_point_cloud_contact.h"
#include "mochi_shell.h"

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
    real spatialHashLoadFactor)
    : params(paramsIn),
      mesh(isize(referencePositionsIn), triangles),
      hashTable(CreateRimlsHashTable(
          paramsIn.radius,
          isize(referencePositionsIn),
          spatialHashLoadFactor)),
      referencePositions(referencePositionsIn.begin(), referencePositionsIn.end()),
      positionsScratch(referencePositionsIn.begin(), referencePositionsIn.end()) {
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
  MOCHI_ASSERT_VERBOSE(displacements.size() == kSpaceDim3 * numVertices);
  outCollider.hashTable.Reset();
  for (int i = 0; i < numVertices; ++i) {
    Real3 const position =
        outCollider.referencePositions[i] + Real3{
                                                displacements[kSpaceDim3 * i],
                                                displacements[kSpaceDim3 * i + 1],
                                                displacements[kSpaceDim3 * i + 2]};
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
    WideColliderJacDofs* outJacWorldFromDofsWide) {
  MOCHI_PROFILE_SCOPE();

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
      Real3 const anchorPosition =
          collider.referencePositions[anchor] + Real3{
                                                    colliderDisplacements[kSpaceDim3 * anchor],
                                                    colliderDisplacements[kSpaceDim3 * anchor + 1],
                                                    colliderDisplacements[kSpaceDim3 * anchor + 2]};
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
    for (int i = 0; i < numPoints; ++i) {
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
              vertexJacs)) {
        continue;
      }

      // Two-sided shell: the contact distance is |d| - thickness.
      real const side = distance < 0_r ? -1_r : 1_r;
      real const contactDistance = side * distance - thickness;
      if (!(contactDistance < tolerance)) {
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
          rowInds.push_back(kSpaceDim3 * vertexIndices[v] + d);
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

namespace rimls_contact {
void InitializeOnce(entt::registry& reg) {
  ecs::RegisterComponent<CRimlsCollider>(reg);
  ecs::RegisterComponent<TagDeformableFrictionAnchors>(reg);
}

void Enable(
    entt::registry& reg,
    entt::entity e,
    experimental::ImlsColliderParams const& params,
    Error& error) {
  MOCHI_ERROR_IF_NOT(
      reg.all_of<TagShellActor>(e),
      error,
      "IMLS colliders are only supported for shell actors.");
  MOCHI_ERROR_RETURN(error);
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
  MOCHI_ERROR_IF_NOT(
      params.sigmaR > 0_r && params.sigmaN > 0_r,
      error,
      "IMLS collider sigmaR and sigmaN must be positive.");
  MOCHI_ERROR_RETURN(error);

  // A sample at the edge of the contact range must still have vertices in its support.
  auto const& pointCloudParams = reg.get<CPointCloudColliderParams const>(e);
  real const contactRange =
      pointCloudParams.radius +
      reg.get<CContactParams const>(e).GetPenaltyThresholdDist(/*addPadding*/ true);
  MOCHI_ERROR_IF_NOT(
      params.radius > contactRange,
      error,
      "IMLS collider radius must exceed the point-cloud radius plus the penalty threshold.");
  MOCHI_ERROR_RETURN(error);

  TriangularMesh const& mesh = *reg.get<CTriangularMesh const>(e).mesh;
  auto& collider = reg.emplace_or_replace<CRimlsCollider>(
      e,
      rimls::RimlsParams{.radius = params.radius, .sigmaR = params.sigmaR, .sigmaN = params.sigmaN},
      mesh.GetNodeCoordinates(),
      mesh.GetElementConnectivity(),
      pointCloudParams.spatialHashLoadFactor);
  UpdateRimlsCollider(reg.get<CFinalDisplacementRef<TimeStep::Current> const>(e), collider);
  // Contacts are positioned relative to their anchor vertex, which follows the material.
  reg.emplace_or_replace<TagDeformableFrictionAnchors>(e);
}
} // namespace rimls_contact

} // namespace mochi
