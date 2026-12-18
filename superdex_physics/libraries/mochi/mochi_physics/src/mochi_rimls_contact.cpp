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
#include "mochi_contact_anchors.h"
#include "mochi_deformable.h"
#include "mochi_differentiable.h"
#include "mochi_discretization_components.h"
#include "mochi_point_cloud_contact.h"
#include "mochi_shell.h"

#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/geometry/tetrahedral_mesh.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/task_scheduler.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <queue>
#include <utility>
#include <variant>
#include <vector>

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
      positionsScratch(referencePositionsIn.begin(), referencePositionsIn.end()),
      meshStageStart(isize(referencePositionsIn), triangles),
      hashTableStageStart(CreateRimlsHashTable(
          paramsIn.radius,
          isize(referencePositionsIn),
          spatialHashLoadFactor)),
      positionsScratchStageStart(referencePositionsIn.begin(), referencePositionsIn.end()) {
  MOCHI_ASSERT_VERBOSE(vertexNodes.empty() || isize(vertexNodes) == isize(referencePositions));
  mesh.UpdatePositions(MakeConstSpan(positionsScratch));
  meshStageStart.UpdatePositions(MakeConstSpan(positionsScratchStageStart));
  for (int i = 0; i < isize(positionsScratch); ++i) {
    hashTable.AddPoint(i, positionsScratch[i]);
    hashTableStageStart.AddPoint(i, positionsScratchStageStart[i]);
  }
}

void CRimlsCollider::ComputeGeodesicNeighborhoods(Span<Int3 const> triangles) {
  MOCHI_PROFILE_SCOPE();
  int const numVertices = isize(referencePositions);
  // The edges of each vertex, in CSR format.
  DynamicArray<int> edgeOffsets(static_cast<size_t>(numVertices + 1), 0);
  for (Int3 const& triangle : triangles) {
    for (int k = 0; k < 3; ++k) {
      edgeOffsets[triangle[k] + 1] += 2;
    }
  }
  std::partial_sum(edgeOffsets.begin(), edgeOffsets.end(), edgeOffsets.begin());
  DynamicArray<int> edges(static_cast<size_t>(edgeOffsets.back()));
  {
    DynamicArray<int> fill(edgeOffsets.begin(), edgeOffsets.end() - 1);
    for (Int3 const& triangle : triangles) {
      for (int k = 0; k < 3; ++k) {
        edges[fill[triangle[k]]++] = triangle[(k + 1) % 3];
        edges[fill[triangle[k]]++] = triangle[(k + 2) % 3];
      }
    }
  }

  // Dijkstra from each vertex, up to the radius. Edges shared by two triangles appear twice, which
  // only costs a relaxation.
  geodesicOffsets.clear();
  geodesicOffsets.resize(static_cast<size_t>(numVertices + 1), 0);
  geodesicVertices.clear();
  geodesicDistances.clear();
  DynamicArray<real> distance(static_cast<size_t>(numVertices), kInf);
  DynamicArray<int> reached;
  using Entry = std::pair<real, int>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
  DynamicArray<std::pair<int, real>> row;
  for (int source = 0; source < numVertices; ++source) {
    distance[source] = 0_r;
    reached.push_back(source);
    queue.emplace(0_r, source);
    while (!queue.empty()) {
      auto const [d, v] = queue.top();
      queue.pop();
      if (d > distance[v]) {
        continue;
      }
      for (int e = edgeOffsets[v]; e < edgeOffsets[v + 1]; ++e) {
        int const u = edges[e];
        real const du = d + Norm(referencePositions[u] - referencePositions[v]);
        if (du < selfExclusionRadius && du < distance[u]) {
          if (distance[u] == kInf) {
            reached.push_back(u);
          }
          distance[u] = du;
          queue.emplace(du, u);
        }
      }
    }
    row.clear();
    for (int const v : reached) {
      row.emplace_back(v, distance[v]);
      distance[v] = kInf;
    }
    reached.clear();
    std::ranges::sort(row);
    for (auto const& [v, d] : row) {
      geodesicVertices.push_back(v);
      geodesicDistances.push_back(d);
    }
    geodesicOffsets[source + 1] = isize(geodesicVertices);
  }
}

real CRimlsCollider::GeodesicDistance(int from, int to) const {
  auto const first = geodesicVertices.begin() + geodesicOffsets[from];
  auto const last = geodesicVertices.begin() + geodesicOffsets[from + 1];
  auto const it = std::lower_bound(first, last, to);
  return (it != last && *it == to) ? geodesicDistances[it - geodesicVertices.begin()] : kInf;
}

bool CRimlsCollider::IsInSelfNeighborhood(int vertex, RimlsSelfSample const& sample) const {
  // The distance along the surface is at least the straight-line one.
  bool const isNear = NormSqr(referencePositions[vertex] - sample.restPosition) <
      selfExclusionRadius * selfExclusionRadius;
  if (sample.numCorners == 0 || !isNear) {
    return isNear;
  }
  for (int k = 0; k < sample.numCorners; ++k) {
    int const corner = sample.corners[k];
    real const toCorner = Norm(referencePositions[corner] - sample.restPosition);
    if (toCorner + GeodesicDistance(corner, vertex) < selfExclusionRadius) {
      return true;
    }
  }
  return false;
}

// Weights of the vertices of a surface near a point (see rimls::RimlsMesh::MaterialPoint).
static bool MaterialPointOn(
    CRimlsCollider const& collider,
    rimls::RimlsMesh const& mesh,
    SpatialHashTable const& hashTable,
    Real3 const& position,
    DynamicArray<int>& outVertices,
    DynamicArray<real>& outWeights,
    RimlsSelfSample const* selfSample) {
  // Per thread, so that it doesn't allocate: the evaluation doesn't yield.
  thread_local DynamicArray<int> candidates;
  candidates.clear();
  hashTable.IteratePointsNearPosition(
      position, [&](int vertexIndex) { candidates.push_back(vertexIndex); });
  collider.ExcludeSelfNeighborhood(candidates, selfSample);
  if (candidates.empty()) {
    outVertices.clear();
    outWeights.clear();
    return false;
  }
  // The hash table visits bins in an order that depends on the query cell.
  std::sort(candidates.begin(), candidates.end());
  return mesh.MaterialPoint(
      position, MakeConstSpan(candidates), collider.params, outVertices, outWeights);
}

bool CRimlsCollider::MaterialPoint(
    Real3 const& positionStageStart,
    DynamicArray<int>& outVertices,
    DynamicArray<real>& outWeights,
    RimlsSelfSample const* selfSample) const {
  return MaterialPointOn(
      *this,
      meshStageStart,
      hashTableStageStart,
      positionStageStart,
      outVertices,
      outWeights,
      selfSample);
}

bool CRimlsCollider::MaterialPointOnScratch(
    Real3 const& position,
    DynamicArray<int>& outVertices,
    DynamicArray<real>& outWeights,
    RimlsSelfSample const* selfSample) const {
  return MaterialPointOn(
      *this, mesh, hashTable, position, outVertices, outWeights, selfSample);
}

// Sets a surface and its hash table to the vertices of the given displacements.
static void UpdateSurface(
    CRimlsCollider const& collider,
    ColumnVectorView<real const> displacements,
    rimls::RimlsMesh& outMesh,
    SpatialHashTable& outHashTable,
    DynamicArray<Real3>& outPositions) {
  int const numVertices = isize(collider.referencePositions);
  MOCHI_ASSERT_VERBOSE(
      collider.vertexNodes.empty() ? displacements.size() == kSpaceDim3 * numVertices
                                   : displacements.size() % kSpaceDim3 == 0);
  outHashTable.Reset();
  for (int i = 0; i < numVertices; ++i) {
    Real3 const position = collider.VertexPosition(displacements, i);
    outPositions[i] = position;
    outHashTable.AddPoint(i, position);
  }
  outMesh.UpdatePositions(MakeConstSpan(outPositions));
}

void UpdateRimlsCollider(
    CFinalDisplacementRef<TimeStep::Current> const& displacementsRef,
    CFinalDisplacementRef<TimeStep::StageStart> const& displacementsStageStartRef,
    CRimlsCollider& outCollider) {
  UpdateSurface(
      outCollider,
      displacementsRef.value,
      outCollider.mesh,
      outCollider.hashTable,
      outCollider.positionsScratch);
  UpdateSurface(
      outCollider,
      displacementsStageStartRef.value,
      outCollider.meshStageStart,
      outCollider.hashTableStageStart,
      outCollider.positionsScratchStageStart);
}

void UpdateRimlsColliderStageStart(
    CFinalDisplacementRef<TimeStep::StageStart> const& displacementsRef,
    CRimlsCollider& outCollider) {
  UpdateSurface(
      outCollider,
      displacementsRef.value,
      outCollider.mesh,
      outCollider.hashTable,
      outCollider.positionsScratch);
  UpdateSurface(
      outCollider,
      displacementsRef.value,
      outCollider.meshStageStart,
      outCollider.hashTableStageStart,
      outCollider.positionsScratchStageStart);
}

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
    Span<Real3 const> materialPositions,
    Span<int const> frozenContacts,
    Span<int> outCaptured,
    bool slipOnStageStartNormal,
    Span<RimlsSelfSample const> selfSamples,
    Span<int const> anchored,
    Span<Real3 const> anchorPoints) {
  MOCHI_PROFILE_SCOPE();
  int const numPoints = isize(positionsInColliding);
  MOCHI_ASSERT_VERBOSE(materialPositions.empty() || isize(materialPositions) == numPoints);
  MOCHI_ASSERT_VERBOSE(frozenContacts.empty() || isize(frozenContacts) == numPoints);
  MOCHI_ASSERT_VERBOSE(outCaptured.empty() || isize(outCaptured) == numPoints);
  MOCHI_ASSERT_VERBOSE(
      anchored.empty() || (isize(anchored) == numPoints && isize(anchorPoints) == numPoints));

  // The gradient of the RIMLS distance is close to unitary, but not exactly.
  outIsSdfGradUnitary = false;

  TransformRT const colliderFromColliding = Invert(worldFromCollider) * worldFromColliding;
  VMatrix3x3r const colliderRotT = ToVMatrix3x3Transpose(worldFromCollider.GetRotation());
  if (outJacColliderFromWorld != nullptr) {
    outJacColliderFromWorld->resize_noinit(1);
    (*outJacColliderFromWorld)[0] = colliderRotT;
  }

  // Self-contact leaves out the vertices near each point at rest; other actors see them all.
  bool const detectsSelfContact =
      selfContact && collider.selfExclusionRadius > 0_r && !selfSamples.empty();
  MOCHI_ASSERT_VERBOSE(!detectsSelfContact || isize(selfSamples) == numPoints);
  auto selfSample = [&](int i) -> RimlsSelfSample const* {
    return detectsSelfContact ? &selfSamples[i] : nullptr;
  };

  auto materialPoint =
      [&](int i, Real3 const& x, DynamicArray<int>& pointVertices, DynamicArray<real>& pointWeights) {
        return collider.MaterialPoint(
            materialPositions.empty() ? x : materialPositions[i],
            pointVertices,
            pointWeights,
            selfSample(i));
      };
  // The points within the hash-table stencil of x on a surface, in order, without the neighborhood
  // of the point for self-contact.
  auto gatherCandidates =
      [&](int i, Real3 const& x, SpatialHashTable const& hashTable, DynamicArray<int>& candidates) {
        candidates.clear();
        hashTable.IteratePointsNearPosition(
            x, [&](int vertexIndex) { candidates.push_back(vertexIndex); });
        collider.ExcludeSelfNeighborhood(candidates, selfSample(i));
        // The hash table visits bins in an order that depends on the query cell.
        std::sort(candidates.begin(), candidates.end());
      };
  // The points are independent: the tasks take ranges of kPointsPerTask of them.
  constexpr int kPointsPerTask = 32;

  // Second pass over contacts detected earlier, at the stage start: positions relative to their
  // material points in the given state, and the distance on the stage-start surface, which friction
  // and damping use with ExperimentalEvalParams::explicitNormals.
  if (!colliderFeatureIndices.empty()) {
    MOCHI_ASSERT_VERBOSE(isize(colliderFeatureIndices) == numPoints);
    outIndices.resize_noinit(numPoints);
    std::iota(outIndices.begin(), outIndices.end(), 0);
    outPosColliding.resize_noinit(numPoints);
    outSdf.resize_noinit(numPoints);
    ParallelForRange(
        "QueryRimlsCollider second pass",
        0,
        numPoints,
        kPointsPerTask,
        kPointsPerTask,
        [&](int begin, int end) {
          DynamicArray<int> candidates;
          DynamicArray<int> pointVertices;
          DynamicArray<real> pointWeights;
          for (int i = begin; i < end; ++i) {
            Real3 const x = colliderFromColliding.TransformPoint(positionsInColliding[i]);
            // The contacts had a material point when detected, from the same stage-start data.
            bool const found = materialPoint(i, x, pointVertices, pointWeights);
            MOCHI_ASSERT_VERBOSE(found, "A contact must have a material point.");
            Real3 const relative = found ? x -
                    collider.MaterialPointPosition(
                        colliderDisplacements,
                        MakeConstSpan(pointVertices),
                        MakeConstSpan(pointWeights))
                                         : Real3{};
            outPosColliding[i] = relative;
            gatherCandidates(i, x, collider.hashTableStageStart, candidates);
            real distance = 0_r;
            Real3 grad;
            if (!candidates.empty() &&
                collider.meshStageStart.EvaluateWithEdgeFade(
                    x,
                    MakeConstSpan(candidates),
                    collider.params,
                    collider.twoSided,
                    distance,
                    grad)) {
              real const side = (collider.twoSided && distance < 0_r) ? -1_r : 1_r;
              outSdf.val[i] = side * distance - thickness;
              outSdf.grad[i] = side * grad;
            } else {
              // No surface: an infinite distance cancels friction and damping.
              outSdf.val[i] = kInf;
              real const norm = Norm(relative);
              outSdf.grad[i] = norm > 0_r ? relative / norm : Real3{0_r, 0_r, 1_r};
            }
          }
        });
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

  // A self pair without self-contact yields no contacts: every sample would be on the surface.
  if (!selfContact || detectsSelfContact) {
    Span<Real3 const> const vertexPositions = collider.mesh.Positions();
    bool const frozen = !frozenContacts.empty();
    // The contacts of each range of points, which are concatenated in order.
    struct RangeContacts {
      DynamicArray<int> indices;
      DynamicArray<Real3> positions;
      DynamicArray<real> distances;
      DynamicArray<Real3> grads;
      WideColliderJacDofs jacobians;
    };
    int const numRanges = (numPoints + kPointsPerTask - 1) / kPointsPerTask;
    DynamicArray<RangeContacts> rangeContacts(numRanges);
    ParallelForN("QueryRimlsCollider", numRanges, 1, [&](int range) {
      RangeContacts& contacts = rangeContacts[range];
      DynamicArray<int> candidates;
      DynamicArray<int> stageStartCandidates;
      DynamicArray<int> pointVertices;
      DynamicArray<real> pointWeights;
      DynamicArray<int> vertexIndices;
      DynamicArray<NdArray<real, 3, 3>> vertexJacs;
      RimlsChartedMaterialPoint charted;
      DynamicArray<int> chartVertices;
      DynamicArray<NdArray<real, 3, 3>> chartJacs;
      DynamicArray<int> rowInds;
      DynamicArray<Vec4r> rowJac;
      int const end = Min(numPoints, (range + 1) * kPointsPerTask);
      for (int i = range * kPointsPerTask; i < end; ++i) {
        if (frozen && frozenContacts[i] == 0) {
          continue;
        }
        Real3 const x = colliderFromColliding.TransformPoint(positionsInColliding[i]);
        gatherCandidates(i, x, collider.hashTable, candidates);
        if (candidates.empty()) {
          continue;
        }
        // Most points with candidates are out of contact: the distance alone culls them, before
        // the material point and the Jacobians, which give the same distance.
        real distance = 0_r;
        Real3 grad;
        if (!frozen) {
          if (!collider.mesh.Evaluate(
                  x, MakeConstSpan(candidates), collider.params, distance, grad)) {
            continue;
          }
          real const side = (collider.twoSided && distance < 0_r) ? -1_r : 1_r;
          if (!(side * distance - thickness < tolerance)) {
            continue;
          }
        }
        if (!materialPoint(i, x, pointVertices, pointWeights)) {
          continue;
        }

        // The normal of the slip: that of the stage-start surface at the stage-start position.
        Real3 slipNormal;
        bool hasSlipNormal = false;
        if (slipOnStageStartNormal && !materialPositions.empty()) {
          Real3 const& x0 = materialPositions[i];
          gatherCandidates(i, x0, collider.hashTableStageStart, stageStartCandidates);
          real distanceStageStart = 0_r;
          hasSlipNormal = !stageStartCandidates.empty() &&
              collider.meshStageStart.EvaluateWithEdgeFade(
                  x0,
                  MakeConstSpan(stageStartCandidates),
                  collider.params,
                  collider.twoSided,
                  distanceStageStart,
                  slipNormal);
        }

        // The material point charted at the anchor point, at the current time.
        bool hasChart = false;
        if (!materialPositions.empty()) {
          bool const hasAnchor = !anchored.empty() && anchored[i] != 0;
          hasChart = charted.Chart(
              collider.meshStageStart,
              collider.params,
              hasAnchor ? &anchorPoints[i] : nullptr,
              materialPositions[i],
              thickness,
              MakeConstSpan(pointVertices),
              MakeConstSpan(pointWeights));
        }
        bool evaluated = false;
        if (hasChart) {
          collider.mesh.ChartedJacobians(
              MakeConstSpan(charted.vertices),
              MakeConstSpan(charted.weights),
              MakeConstSpan(charted.frameWeights),
              MakeConstSpan(charted.alphas),
              charted.beta,
              MakeConstSpan(charted.frameCoefs),
              charted.frameRef,
              chartVertices,
              chartJacs);
          evaluated = collider.mesh.EvaluateContactWithPointJacobians(
              x,
              MakeConstSpan(candidates),
              collider.params,
              MakeConstSpan(chartVertices),
              MakeConstSpan(chartJacs),
              distance,
              grad,
              vertexIndices,
              vertexJacs,
              hasSlipNormal ? &slipNormal : nullptr,
              collider.twoSided);
        } else {
          evaluated = collider.mesh.EvaluateContact(
              x,
              MakeConstSpan(candidates),
              collider.params,
              MakeConstSpan(pointVertices),
              MakeConstSpan(pointWeights),
              distance,
              grad,
              vertexIndices,
              vertexJacs,
              hasSlipNormal ? &slipNormal : nullptr,
              collider.twoSided);
        }
        if (!evaluated) {
          continue;
        }

        // Two-sided shell: the contact distance is |d| - thickness. One-sided boundary of a
        // volume: the contact distance is d, negative inside.
        real const side = (collider.twoSided && distance < 0_r) ? -1_r : 1_r;
        real const contactDistance = side * distance - thickness;
        if (!frozen && !(contactDistance < tolerance)) {
          continue;
        }
        if (!outCaptured.empty()) {
          outCaptured[i] = 1;
        }

        Real3 materialPosition = {};
        if (hasChart) {
          materialPosition = charted.Position(collider.mesh);
        } else {
          for (int k = 0; k < isize(pointVertices); ++k) {
            materialPosition += pointWeights[k] * vertexPositions[pointVertices[k]];
          }
        }
        contacts.indices.push_back(i);
        contacts.positions.push_back(x - materialPosition);
        contacts.distances.push_back(contactDistance);
        contacts.grads.push_back(side * grad);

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
        contacts.jacobians.AppendRow(MakeConstSpan(rowInds), MakeConstSpan(rowJac));
      }
    });

    for (RangeContacts const& contacts : rangeContacts) {
      outIndices.append(contacts.indices);
      outPosColliding.append(contacts.positions);
      outSdf.val.append(contacts.distances);
      outSdf.grad.append(contacts.grads);
      for (int row = 0; row < contacts.jacobians.NumRows(); ++row) {
        outJacWorldFromDofsWide->AppendRow(
            contacts.jacobians.RowInds(row), contacts.jacobians.RowJac(row));
        maxRowSize = Max(maxRowSize, contacts.jacobians.RowSize(row));
      }
    }
    outColliderFeatureIndices->resize(isize(outIndices), 0);
    if (outColliderIntegrationWeights != nullptr) {
      outColliderIntegrationWeights->resize(isize(outIndices), 1_r);
    }
  }

  if (outNDofs != nullptr) {
    *outNDofs = maxRowSize;
  }
}

void GetRimlsAnchorPoints(
    entt::registry const& reg,
    entt::entity colliding,
    entt::entity collider,
    int numPoints,
    std::function<int(int)> const& sampleOf,
    DynamicArray<int>& outAnchored,
    DynamicArray<Real3>& outAnchorPoints) {
  outAnchored.clear();
  outAnchorPoints.clear();
  auto const* index = reg.try_get<CFrictionAnchorIndex<AnchorSet::Active> const>(colliding);
  auto const* anchorSet = reg.try_get<CFrictionAnchors<AnchorSet::Active> const>(colliding);
  if (!index || !anchorSet || anchorSet->anchors.empty()) {
    return;
  }
  Span<FrictionAnchor const> const anchors = MakeConstSpan(anchorSet->anchors);
  auto const colliderId = entt::to_integral(collider);
  int hint = 0;
  bool any = false;
  outAnchored.resize(numPoints, 0);
  outAnchorPoints.resize(numPoints, Real3{});
  for (int i = 0; i < numPoints; ++i) {
    int const anchor = FindFrictionAnchorFromHint(*index, anchors, sampleOf(i), colliderId, hint);
    // Every contact with a RIMLS surface has collider feature 0 (see FillFrictionAnchorOffsets).
    if (anchor != kSentinelIndex && anchors[anchor].feature == 0) {
      outAnchored[i] = 1;
      outAnchorPoints[i] = anchors[anchor].point;
      any = true;
    }
  }
  if (!any) {
    outAnchored.clear();
    outAnchorPoints.clear();
  }
}

real RimlsLever(real beta, real thickness, real side) {
  return beta - side * thickness;
}

real RimlsSampleSide(
    rimls::RimlsMesh const& meshStageStart,
    Real3 const& sample,
    Span<int const> vertices,
    Span<real const> weights,
    Span<real const> frameWeights) {
  thread_local DynamicArray<Real3> coefs;
  coefs.resize_noinit(vertices.size());
  Real3 ref;
  Real3 m;
  real length = 0_r;
  std::ignore = meshStageStart.ChartFrame(vertices, weights, frameWeights, MakeSpan(coefs), ref) &&
      meshStageStart.ChartFrameNormal(
          vertices, weights, frameWeights, MakeConstSpan(coefs), ref, m, length);
  Real3 blend = {};
  for (int k = 0; k < isize(vertices); ++k) {
    blend += weights[k] * meshStageStart.Positions()[vertices[k]];
  }
  return Dot(m, sample - blend) < 0_r ? -1_r : 1_r;
}

bool RimlsChartedMaterialPoint::Chart(
    rimls::RimlsMesh const& meshStageStart,
    rimls::RimlsParams const& params,
    Real3 const* anchorRelative,
    Real3 const& unanchoredPoint,
    real thickness,
    Span<int const> pointVertices,
    Span<real const> pointWeights) {
  Span<Real3 const> const positions = meshStageStart.Positions();
  blendStageStart = {};
  for (int k = 0; k < isize(pointVertices); ++k) {
    blendStageStart += pointWeights[k] * positions[pointVertices[k]];
  }
  meshStageStart.FrameSupport(pointVertices, pointWeights, vertices, weights, frameWeights);
  Real3 const anchorPoint = anchorRelative ? blendStageStart + *anchorRelative : unanchoredPoint;
  alphas.resize_noinit(isize(vertices));
  frameCoefs.resize_noinit(isize(vertices));
  if (!meshStageStart.ChartPoint(
          anchorPoint,
          MakeConstSpan(vertices),
          MakeConstSpan(weights),
          MakeConstSpan(frameWeights),
          params,
          MakeSpan(alphas),
          beta,
          MakeSpan(frameCoefs),
          frameRef)) {
    return false;
  }
  // Moving the point along the frame normal changes β only.
  beta = RimlsLever(
      beta,
      thickness,
      RimlsSampleSide(
          meshStageStart,
          unanchoredPoint,
          MakeConstSpan(vertices),
          MakeConstSpan(weights),
          MakeConstSpan(frameWeights)));
  chartedStageStart = meshStageStart.ChartedPosition(
      MakeConstSpan(vertices),
      MakeConstSpan(weights),
      MakeConstSpan(frameWeights),
      MakeConstSpan(alphas),
      beta,
      MakeConstSpan(frameCoefs),
      frameRef);
  return true;
}

void ExpandBoundsToRimlsSurface(CRimlsCollider const& collider, CBoundingVolume& outBounds) {
  outBounds.localShape = ExpandShape(outBounds.localShape, collider.params.radius);
}

// Stage-start derivatives of a contact at stage-start sample position x (see
// RimlsStageStartJacobian), by central finite differences of the stage-start surface, which scratch
// holds and gets back. For a sample of the actor itself (self-contact), selfSample leaves out the
// vertices around it, as every other evaluation of the surface for it does. False if the surface is
// not defined at x.
static bool ComputeRimlsStageStartJacobian(
    CRimlsCollider const& collider,
    rimls::RimlsMesh& scratch,
    Real3 const& x,
    RimlsSelfSample const* selfSample,
    bool chart,
    Real3 const* anchorRelative,
    real thickness,
    RimlsStageStartJacobian& out) {
  rimls::RimlsParams const& params = collider.params;
  DynamicArray<int> candidates;
  collider.hashTableStageStart.IteratePointsNearPosition(
      x, [&](int vertexIndex) { candidates.push_back(vertexIndex); });
  collider.ExcludeSelfNeighborhood(candidates, selfSample);
  std::sort(candidates.begin(), candidates.end());
  real distance = 0_r;
  Real3 grad;
  DynamicArray<Real3> vertexGrads;
  if (candidates.empty() ||
      !scratch.Evaluate(
          x, MakeConstSpan(candidates), params, distance, grad, &out.vertices, &vertexGrads)) {
    return false;
  }
  // The weights are nonzero in the support only, where the distance depends on the vertices; the
  // frame of a chart has the neighbors of the material point too (see
  // rimls::RimlsMesh::FrameSupport).
  DynamicArray<int> pointVertices;
  DynamicArray<real> pointWeights;
  if (chart &&
      scratch.MaterialPoint(x, MakeConstSpan(candidates), params, pointVertices, pointWeights)) {
    DynamicArray<int> frameVertices;
    DynamicArray<real> frameWeights;
    DynamicArray<real> unused;
    scratch.FrameSupport(
        MakeConstSpan(pointVertices),
        MakeConstSpan(pointWeights),
        frameVertices,
        unused,
        frameWeights);
    for (int const vertex : frameVertices) {
      out.vertices.push_back(vertex);
    }
    std::sort(out.vertices.begin(), out.vertices.end());
    out.vertices.erase(std::unique(out.vertices.begin(), out.vertices.end()), out.vertices.end());
  }
  int const numVertices = isize(out.vertices);
  auto weightsAt = [&](Real3 const& at, DynamicArray<real>& outWeights) {
    outWeights.clear();
    outWeights.resize(numVertices, 0_r);
    if (!scratch.MaterialPoint(at, MakeConstSpan(candidates), params, pointVertices, pointWeights)) {
      return;
    }
    for (int k = 0; k < isize(pointVertices); ++k) {
      auto const it = std::lower_bound(out.vertices.begin(), out.vertices.end(), pointVertices[k]);
      MOCHI_ASSERT_VERBOSE(it != out.vertices.end() && *it == pointVertices[k]);
      if (it != out.vertices.end() && *it == pointVertices[k]) {
        outWeights[static_cast<int>(it - out.vertices.begin())] = pointWeights[k];
      }
    }
  };
  weightsAt(x, out.weights);

  // The chart at the anchor point, as QueryRimlsCollider charts it: the anchor point relative to the
  // blend, or the sample.
  Real3 anchorPoint = x;
  if (anchorRelative) {
    Real3 blend = {};
    for (int k = 0; k < numVertices; ++k) {
      blend += out.weights[k] * scratch.Positions()[out.vertices[k]];
    }
    anchorPoint = blend + *anchorRelative;
  }
  out.alphas.resize(numVertices, 0_r);
  // The lever of the chart (see RimlsLever), on the side of the sample, which the derivatives
  // leave as it is.
  out.frameWeights.resize(numVertices, 0_r);
  scratch.SpreadFrameWeights(
      MakeConstSpan(out.vertices), MakeConstSpan(out.weights), MakeSpan(out.frameWeights));
  real const sampleSide = RimlsSampleSide(
      scratch,
      x,
      MakeConstSpan(out.vertices),
      MakeConstSpan(out.weights),
      MakeConstSpan(out.frameWeights));
  auto clampLever = [&](real beta) { return RimlsLever(beta, thickness, sampleSide); };
  out.frameCoefs.resize(numVertices, Real3{});
  out.charted = chart &&
      scratch.ChartPoint(
          anchorPoint,
          MakeConstSpan(out.vertices),
          MakeConstSpan(out.weights),
          MakeConstSpan(out.frameWeights),
          params,
          MakeSpan(out.alphas),
          out.beta,
          MakeSpan(out.frameCoefs),
          out.frameRef);
  out.beta = clampLever(out.beta);

  // The distance is |d| - thickness on a two-sided surface: its derivatives take the side of d.
  real const side = (collider.twoSided && distance < 0_r) ? -1_r : 1_r;
  int const numColumns = out.NumColumns();
  out.dDistance.resize_noinit(numColumns);
  out.dGrad.resize_noinit(numColumns);
  out.dWeights.resize_noinit(numVertices * numColumns);
  real const h = (MOCHI_USE_DOUBLE_PRECISION ? 1e-5_r : 1e-2_r) * params.radius;
  DynamicArray<real> weightsPlus;
  DynamicArray<real> weightsMinus;
  // The chart at the anchor point, for the weights at the scratch surface as it is.
  DynamicArray<real> alphasPlus(numVertices);
  DynamicArray<real> alphasMinus(numVertices);
  real betaPlus = 0_r;
  real betaMinus = 0_r;
  DynamicArray<Real3> coefsPlus(numVertices);
  DynamicArray<Real3> coefsMinus(numVertices);
  Real3 refPlus;
  Real3 refMinus;
  DynamicArray<real> frameWeightsPlus(numVertices);
  DynamicArray<real> frameWeightsMinus(numVertices);
  auto chartAt = [&](Real3 const& at, DynamicArray<real> const& w, DynamicArray<real>& alphas,
                     real& beta, DynamicArray<Real3>& coefs, Real3& ref,
                     DynamicArray<real>& frameWeights) {
    scratch.SpreadFrameWeights(
        MakeConstSpan(out.vertices), MakeConstSpan(w), MakeSpan(frameWeights));
    if (!scratch.ChartPoint(
            at,
            MakeConstSpan(out.vertices),
            MakeConstSpan(w),
            MakeConstSpan(frameWeights),
            params,
            MakeSpan(alphas),
            beta,
            MakeSpan(coefs),
            ref)) {
      std::fill(alphas.begin(), alphas.end(), 0_r);
      beta = 0_r;
    }
    beta = clampLever(beta);
  };
  if (out.charted) {
    out.dAlphas.resize_noinit(numVertices * numColumns);
    out.dBeta.resize_noinit(numColumns);
    out.dAlphasAnchor.resize_noinit(numVertices * kSpaceDim3);
    out.dFrameCoefs.resize_noinit(numVertices * numColumns);
    out.dFrameRef.resize_noinit(numColumns);
    for (int c = 0; c < kSpaceDim3; ++c) {
      Real3 delta = {};
      delta[c] = h;
      chartAt(
          anchorPoint + delta,
          out.weights,
          alphasPlus,
          betaPlus,
          coefsPlus,
          refPlus,
          frameWeightsPlus);
      chartAt(
          anchorPoint - delta,
          out.weights,
          alphasMinus,
          betaMinus,
          coefsMinus,
          refMinus,
          frameWeightsMinus);
      for (int k = 0; k < numVertices; ++k) {
        out.dAlphasAnchor[k * kSpaceDim3 + c] = (0.5_r / h) * (alphasPlus[k] - alphasMinus[k]);
      }
      out.dBetaAnchor[c] = (0.5_r / h) * (betaPlus - betaMinus);
    }
  }
  // Evaluates the surface at x moved by dx, with the scratch surface as it is.
  auto evaluate = [&](Real3 const& at, real& outDistance, Real3& outGrad, DynamicArray<real>& w) {
    outDistance = 0_r;
    outGrad = {};
    scratch.EvaluateWithEdgeFade(
        at, MakeConstSpan(candidates), params, collider.twoSided, outDistance, outGrad);
    weightsAt(at, w);
  };
  for (int variable = 0; variable <= numVertices; ++variable) {
    for (int c = 0; c < kSpaceDim3; ++c) {
      real distancePlus = 0_r;
      real distanceMinus = 0_r;
      Real3 gradPlus;
      Real3 gradMinus;
      if (variable == 0) {
        Real3 delta = {};
        delta[c] = h;
        evaluate(x + delta, distancePlus, gradPlus, weightsPlus);
        evaluate(x - delta, distanceMinus, gradMinus, weightsMinus);
      } else {
        int const vertex = out.vertices[variable - 1];
        Real3 const position = scratch.Positions()[vertex];
        Real3 moved = position;
        moved[c] = position[c] + h;
        scratch.SetPosition(vertex, moved);
        evaluate(x, distancePlus, gradPlus, weightsPlus);
        moved[c] = position[c] - h;
        scratch.SetPosition(vertex, moved);
        evaluate(x, distanceMinus, gradMinus, weightsMinus);
        scratch.SetPosition(vertex, position);
      }
      int const column = kSpaceDim3 * variable + c;
      real const scale = 0.5_r / h;
      if (out.charted) {
        // The chart at the fixed anchor point, of the perturbed weights and surface.
        if (variable == 0) {
          chartAt(
              anchorPoint,
              weightsPlus,
              alphasPlus,
              betaPlus,
              coefsPlus,
              refPlus,
              frameWeightsPlus);
          chartAt(
              anchorPoint,
              weightsMinus,
              alphasMinus,
              betaMinus,
              coefsMinus,
              refMinus,
              frameWeightsMinus);
        } else {
          int const vertex = out.vertices[variable - 1];
          Real3 const position = scratch.Positions()[vertex];
          Real3 moved = position;
          moved[c] = position[c] + h;
          scratch.SetPosition(vertex, moved);
          chartAt(
              anchorPoint,
              weightsPlus,
              alphasPlus,
              betaPlus,
              coefsPlus,
              refPlus,
              frameWeightsPlus);
          moved[c] = position[c] - h;
          scratch.SetPosition(vertex, moved);
          chartAt(
              anchorPoint,
              weightsMinus,
              alphasMinus,
              betaMinus,
              coefsMinus,
              refMinus,
              frameWeightsMinus);
          scratch.SetPosition(vertex, position);
        }
        for (int k = 0; k < numVertices; ++k) {
          out.dAlphas[k * numColumns + column] = scale * (alphasPlus[k] - alphasMinus[k]);
          out.dFrameCoefs[k * numColumns + column] = scale * (coefsPlus[k] - coefsMinus[k]);
        }
        out.dBeta[column] = scale * (betaPlus - betaMinus);
        out.dFrameRef[column] = scale * (refPlus - refMinus);
      }
      out.dDistance[column] = side * scale * (distancePlus - distanceMinus);
      out.dGrad[column] = side * scale * (gradPlus - gradMinus);
      for (int k = 0; k < numVertices; ++k) {
        out.dWeights[k * numColumns + column] = scale * (weightsPlus[k] - weightsMinus[k]);
      }
    }
  }
  return true;
}

// Sets the stage-start derivatives of the frozen contacts of a surface.
static void ComputeRimlsStageStartJacobians(entt::registry& reg, entt::entity e) {
  auto& collider = reg.get<CRimlsCollider>(e);
  // The half thickness of the surface, as GetRimlsThickness gives it.
  real const thickness =
      collider.twoSided ? reg.get<CPointCloudColliderParams const>(e).radius : 0_r;
  for (auto& contacts : collider.frozenContacts) {
    contacts.stageStartJacobians.clear();
    contacts.stageStartJacobianIndices.clear();
    contacts.stageStartJacobianIndices.resize(isize(contacts.inContact), -1);
    // The contacts of the stage start that the current detection misses are added to the current
    // ones (see AddMissingStageStartCollisions): they need the derivatives too. Their positions are
    // relative to the blend of their material points, which is not charted.
    DynamicArray<int> needed(contacts.inContact.begin(), contacts.inContact.end());
    auto addStageStart = [&](auto const* collisions) {
      if (!collisions) {
        return;
      }
      for (ActiveCollision const& collision : *collisions) {
        if (collision.colliderEntity == e) {
          for (int const sample : collision.collisionResult.sampleIndices) {
            needed[sample] = 1;
          }
        }
      }
    };
    addStageStart(
        reg.try_get<CActiveCollisions</*kIsSync*/ false, TimeStep::StageStart>>(contacts.colliding));
    addStageStart(
        reg.try_get<CActiveCollisions</*kIsSync*/ true, TimeStep::StageStart>>(contacts.colliding));
    RimlsSampleFrame const frame =
        GetRimlsSampleFrame<TimeStep::StageStart>(reg, contacts.colliding, e);
    DynamicArray<int> samples;
    for (int sample = 0; sample < isize(contacts.inContact); ++sample) {
      if (needed[sample] != 0) {
        samples.push_back(sample);
      }
    }
    // The samples are independent: each task moves the vertices of its own copy of the surface.
    int const numSamples = isize(samples);
    // With self-contact, the samples of the actor itself do not see the surface around them.
    DynamicArray<RimlsSelfSample> selfSamples;
    DynamicArray<int> isSelfSample;
    selfSamples.resize(numSamples);
    isSelfSample.resize(numSamples, 0);
    for (int i = 0; i < numSamples; ++i) {
      isSelfSample[i] =
          GetRimlsSelfSample(reg, contacts.colliding, e, samples[i], selfSamples[i]) ? 1 : 0;
    }
    // The anchors of the samples, at whose points their material points are charted.
    DynamicArray<int> anchored;
    DynamicArray<Real3> anchorPoints;
    GetRimlsAnchorPoints(
        reg, contacts.colliding, e, numSamples, [&](int i) { return samples[i]; }, anchored,
        anchorPoints);
    DynamicArray<RimlsStageStartJacobian> jacobians;
    jacobians.resize(numSamples);
    DynamicArray<int> computed;
    computed.resize(numSamples, 0);
    constexpr int kSamplesPerTask = 16;
    ParallelForRange(
        "ComputeRimlsStageStartJacobians",
        0,
        numSamples,
        kSamplesPerTask,
        kSamplesPerTask,
        [&](int begin, int end) {
          rimls::RimlsMesh scratch = collider.meshStageStart;
          for (int i = begin; i < end; ++i) {
            computed[i] = ComputeRimlsStageStartJacobian(
                              collider,
                              scratch,
                              frame(samples[i]),
                              isSelfSample[i] != 0 ? &selfSamples[i] : nullptr,
                              /*chart=*/contacts.inContact[samples[i]] != 0,
                              (!anchored.empty() && anchored[i] != 0) ? &anchorPoints[i] : nullptr,
                              thickness,
                              jacobians[i])
                ? 1
                : 0;
          }
        });
    for (int i = 0; i < numSamples; ++i) {
      if (computed[i] != 0) {
        contacts.stageStartJacobianIndices[samples[i]] = isize(contacts.stageStartJacobians);
        contacts.stageStartJacobians.push_back(std::move(jacobians[i]));
      }
    }
  }
}

// The terms of the chart of a charted contact in the gradient of yBar · D, with D = X(P) - X(P0)
// the move of its charted point in the step (see RimlsChartedMaterialPoint), through the chart
// (α, β), its frame (c, g) and the weights w of the blended normal in it: per column of the
// stage-start derivatives, at fixed anchor point (outColumns), and wrt the anchor point
// (outAnchor). Without the explicit dependence of X(P0) on the stage-start vertices (see
// AddChartedJacobianAdjoint).
static void ChartAdjoint(
    CRimlsCollider const& collider,
    RimlsStageStartJacobian const& jacobian,
    Real3 const& yBar,
    ColumnVectorView<real const> displacements,
    ColumnVectorView<real const> displacementsStageStart,
    DynamicArray<real>& outColumns,
    Real3& outAnchor) {
  int const numVertices = isize(jacobian.vertices);
  int const numColumns = jacobian.NumColumns();
  Span<int const> const vertices = MakeConstSpan(jacobian.vertices);
  Span<real const> const weights = MakeConstSpan(jacobian.weights);
  Span<real const> const frameWeights = MakeConstSpan(jacobian.frameWeights);
  Span<Real3 const> const coefs = MakeConstSpan(jacobian.frameCoefs);
  // yBar · ∂D/∂α_k, yBar · ∂D/∂β, and yBar · ∂D/∂c_k, yBar · ∂D/∂g and yBar · ∂D/∂w_k through the
  // frame normals (see rimls::RimlsMesh::ChartFrame), with m = w / |w|, w = cof(A) g + ρ U,
  // ρ = ε ‖A‖², U = Σ_k w_k n_k: yBar · ∂m/∂w = z, z = (I - m mᵀ) yBar / |w|, then
  // yBar · ∂m/∂c_k[i] = (W_iᵀ z + 2 ε (z · U) a_i) · (p_k - p̄), yBar · ∂m/∂g_i = z · cof(A) e_i
  // and yBar · ∂m/∂w_k = ρ z · n_k, on each surface. The frame weights f_k enter A through c_k
  // only: p̄ = Σ_k f_k p_k drops out of it, as Σ_k c_k = 0.
  struct FrameAdjoint {
    Real3 normal;
    std::array<Real3, 3> u = {};
    Real3 dRef = {};
    Real3 mean = {};
    Real3 dNormals = {}; // ρ z
  };
  auto frameAdjoint = [&](rimls::RimlsMesh const& mesh) {
    FrameAdjoint out;
    real length = 0_r;
    if (!mesh.ChartFrameNormal(
            vertices, weights, frameWeights, coefs, jacobian.frameRef, out.normal, length)) {
      return out;
    }
    std::array<Real3, 3> const a = mesh.ChartFrameColumns(vertices, frameWeights, coefs);
    Real3 const z = (yBar - Dot(out.normal, yBar) * out.normal) / length;
    Real3 const& g = jacobian.frameRef;
    for (int i = 0; i < kSpaceDim3; ++i) {
      int const i1 = (i + 1) % kSpaceDim3;
      int const i2 = (i + 2) % kSpaceDim3;
      // W_i δ = g_i1 a_i2 × δ - g_i2 a_i1 × δ, so W_iᵀ z = g_i1 z × a_i2 - g_i2 z × a_i1.
      out.u[i] = g[i1] * Cross(z, a[i2]) - g[i2] * Cross(z, a[i1]);
      out.dRef[i] = Dot(z, Cross(a[i1], a[i2]));
    }
    Real3 blended = {};
    for (int k = 0; k < numVertices; ++k) {
      out.mean += frameWeights[k] * mesh.Positions()[vertices[k]];
      blended += weights[k] * mesh.Normals()[vertices[k]];
    }
    real const eps = rimls::kChartFrameNormalBlend;
    real const zDotU = Dot(z, blended);
    for (int i = 0; i < kSpaceDim3; ++i) {
      out.u[i] += (2_r * eps * zDotU) * a[i];
    }
    out.dNormals = eps * (NormSqr(a[0]) + NormSqr(a[1]) + NormSqr(a[2])) * z;
    return out;
  };
  FrameAdjoint const current = frameAdjoint(collider.mesh);
  FrameAdjoint const stageStart = frameAdjoint(collider.meshStageStart);
  real const yDotDm = Dot(yBar, current.normal - stageStart.normal);
  outColumns.clear();
  outColumns.resize(numColumns, 0_r);
  outAnchor = jacobian.dBetaAnchor * yDotDm;
  Span<Real3 const> const positions = collider.mesh.Positions();
  Span<Real3 const> const positions0 = collider.meshStageStart.Positions();
  for (int k = 0; k < numVertices; ++k) {
    int const vertex = vertices[k];
    real const yDotMove = Dot(
        yBar,
        collider.VertexPosition(displacements, vertex) -
            collider.VertexPosition(displacementsStageStart, vertex));
    Real3 gradCoef;
    for (int i = 0; i < kSpaceDim3; ++i) {
      gradCoef[i] = jacobian.beta *
          (Dot(current.u[i], positions[vertex] - current.mean) -
           Dot(stageStart.u[i], positions0[vertex] - stageStart.mean));
    }
    Span<real const> const dAlpha =
        MakeConstSpan(jacobian.dAlphas).subspan(static_cast<size_t>(k * numColumns), numColumns);
    Span<Real3 const> const dCoef = MakeConstSpan(jacobian.dFrameCoefs)
                                        .subspan(static_cast<size_t>(k * numColumns), numColumns);
    Span<real const> const dWeight =
        MakeConstSpan(jacobian.dWeights).subspan(static_cast<size_t>(k * numColumns), numColumns);
    real const gradWeight = jacobian.beta *
        (Dot(current.dNormals, collider.mesh.Normals()[vertex]) -
         Dot(stageStart.dNormals, collider.meshStageStart.Normals()[vertex]));
    for (int column = 0; column < numColumns; ++column) {
      outColumns[column] += yDotMove * dAlpha[column] + Dot(gradCoef, dCoef[column]) +
          gradWeight * dWeight[column];
    }
    for (int c = 0; c < kSpaceDim3; ++c) {
      outAnchor[c] += yDotMove * jacobian.dAlphasAnchor[k * kSpaceDim3 + c];
    }
  }
  Real3 const gradRef = jacobian.beta * (current.dRef - stageStart.dRef);
  for (int column = 0; column < numColumns; ++column) {
    outColumns[column] +=
        yDotDm * jacobian.dBeta[column] + Dot(gradRef, jacobian.dFrameRef[column]);
  }
}

// Adds scale K_jᵀ yBar to the DoFs of the vertices, with K_j the Jacobians of the charted point of
// a contact on a surface (see rimls::RimlsMesh::ChartedJacobians), offset by dofsOffset.
static void AddChartedJacobianAdjoint(
    CRimlsCollider const& collider,
    rimls::RimlsMesh const& mesh,
    RimlsStageStartJacobian const& jacobian,
    Real3 const& yBar,
    real scale,
    int dofsOffset,
    ColumnVectorView<real> out) {
  thread_local DynamicArray<int> vertices;
  thread_local DynamicArray<NdArray<real, 3, 3>> jacs;
  mesh.ChartedJacobians(
      MakeConstSpan(jacobian.vertices),
      MakeConstSpan(jacobian.weights),
      MakeConstSpan(jacobian.frameWeights),
      MakeConstSpan(jacobian.alphas),
      jacobian.beta,
      MakeConstSpan(jacobian.frameCoefs),
      jacobian.frameRef,
      vertices,
      jacs);
  for (int v = 0; v < isize(vertices); ++v) {
    int const offset = dofsOffset + kSpaceDim3 * collider.VertexNode(vertices[v]);
    for (int c = 0; c < kSpaceDim3; ++c) {
      real value = 0_r;
      for (int r = 0; r < kSpaceDim3; ++r) {
        value += jacs[v][r][c] * yBar[r];
      }
      out[offset + c] += scale * value;
    }
  }
}

void RimlsChartedAnchorSolveTerms(
    CRimlsCollider const& collider,
    RimlsStageStartJacobian const& jacobian,
    ColumnVectorView<real const> displacements,
    ColumnVectorView<real const> displacementsStageStart,
    ColumnVectorView<real const> mu,
    Real3& outJacMove,
    std::array<Real3, 3>& outDMoveDAnchor,
    std::array<Real3, 3>& outDJacMoveDAnchor) {
  Span<int const> const vertices = MakeConstSpan(jacobian.vertices);
  Span<real const> const weights = MakeConstSpan(jacobian.weights);
  Span<real const> const frameWeights = MakeConstSpan(jacobian.frameWeights);
  auto muAt = [&](int vertex) {
    int const offset = kSpaceDim3 * collider.VertexNode(vertex);
    return Real3{mu[offset], mu[offset + 1], mu[offset + 2]};
  };
  thread_local DynamicArray<int> jacVertices;
  thread_local DynamicArray<NdArray<real, 3, 3>> jacs;
  // Σ_j K_j mu_j, and the move of the frame normal dm[mu] = Σ_j ∂m/∂p_j mu_j.
  Span<Real3 const> const coefs = MakeConstSpan(jacobian.frameCoefs);
  collider.mesh.ChartedJacobians(
      vertices,
      weights,
      frameWeights,
      MakeConstSpan(jacobian.alphas),
      jacobian.beta,
      coefs,
      jacobian.frameRef,
      jacVertices,
      jacs);
  outJacMove = {};
  for (int v = 0; v < isize(jacVertices); ++v) {
    Real3 const m = muAt(jacVertices[v]);
    for (int r = 0; r < kSpaceDim3; ++r) {
      outJacMove[r] += jacs[v][r][0] * m[0] + jacs[v][r][1] * m[1] + jacs[v][r][2] * m[2];
    }
  }
  thread_local DynamicArray<real> zeroAlphas;
  zeroAlphas.clear();
  zeroAlphas.resize(isize(vertices), 0_r);
  collider.mesh.ChartedJacobians(
      vertices,
      weights,
      frameWeights,
      MakeConstSpan(zeroAlphas),
      1_r,
      coefs,
      jacobian.frameRef,
      jacVertices,
      jacs);
  Real3 normalMove = {};
  for (int v = 0; v < isize(jacVertices); ++v) {
    Real3 const m = muAt(jacVertices[v]);
    for (int r = 0; r < kSpaceDim3; ++r) {
      normalMove[r] += jacs[v][r][0] * m[0] + jacs[v][r][1] * m[1] + jacs[v][r][2] * m[2];
    }
  }
  Real3 m;
  Real3 m0;
  real length = 0_r;
  std::ignore = collider.mesh.ChartFrameNormal(
      vertices, weights, frameWeights, coefs, jacobian.frameRef, m, length);
  std::ignore = collider.meshStageStart.ChartFrameNormal(
      vertices, weights, frameWeights, coefs, jacobian.frameRef, m0, length);
  for (int c = 0; c < kSpaceDim3; ++c) {
    outDMoveDAnchor[c] = jacobian.dBetaAnchor[c] * (m - m0);
    outDJacMoveDAnchor[c] = jacobian.dBetaAnchor[c] * normalMove;
  }
  for (int k = 0; k < isize(vertices); ++k) {
    Real3 const move = collider.VertexPosition(displacements, vertices[k]) -
        collider.VertexPosition(displacementsStageStart, vertices[k]);
    Real3 const muK = muAt(vertices[k]);
    for (int c = 0; c < kSpaceDim3; ++c) {
      real const dAlpha = jacobian.dAlphasAnchor[k * kSpaceDim3 + c];
      outDMoveDAnchor[c] += dAlpha * move;
      outDJacMoveDAnchor[c] += dAlpha * muK;
    }
  }
}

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
    ColumnVectorView<real> outRes) {
  int const numContacts = isize(query.sampleIndices);
  if (isize(inOutResponse.dEnergyDGradStageStart) != numContacts ||
      isize(query.sdfInfoStageStart.grad) != numContacts) {
    return false;
  }
  for (int s : pointRange) {
    if (!frozen.FindStageStartJacobian(query.sampleIndices[s])) {
      return false;
    }
  }
  DynamicArray<real> columnGrad;
  DynamicArray<real> slipWeights;
  DynamicArray<real> chartColumns;
  for (int s : pointRange) {
    int const sample = query.sampleIndices[s];
    RimlsStageStartJacobian const& jacobian = *frozen.FindStageStartJacobian(sample);
    int const numVertices = isize(jacobian.vertices);
    int const numColumns = jacobian.NumColumns();
    real const dDistance = inOutResponse.dEnergyDDistanceStageStart[s];
    Real3 const dGrad = inOutResponse.dEnergyDGradStageStart[s];
    // The force is minus the gradient wrt the stage-start position, with the distance term along
    // the gradient of the distance: the gradient wrt the relative displacement p - p0 is the rest.
    Real3 const dRel = inOutResponse.force[s] + dDistance * query.sdfInfoStageStart.grad[s];
    if (jacobian.charted) {
      // p - p0 = x - x0 - (X(P) - X(P0)), with X the charted point: the gradient wrt the columns
      // through the chart, and wrt the anchor point, which moves with x0 at fixed anchor offset.
      Real3 anchorGrad;
      ChartAdjoint(
          collider, jacobian, dRel, displacements, displacementsStageStart, chartColumns,
          anchorGrad);
      columnGrad.resize_noinit(numColumns);
      for (int column = 0; column < numColumns; ++column) {
        columnGrad[column] = dDistance * jacobian.dDistance[column] +
            Dot(dGrad, jacobian.dGrad[column]) - chartColumns[column];
      }
      Real3 gradSample;
      for (int c = 0; c < kSpaceDim3; ++c) {
        gradSample[c] = -dRel[c] + columnGrad[c] - anchorGrad[c];
      }
      inOutResponse.force[s] = -gradSample;
      if (!outRes.empty()) {
        real const intWeight = intWeights[sample];
        // X(P0) moves with the stage-start vertices by K0_j.
        AddChartedJacobianAdjoint(
            collider, collider.meshStageStart, jacobian, dRel, intWeight, colliderDofsOffset,
            outRes);
        for (int k = 0; k < numVertices; ++k) {
          int const offset =
              colliderDofsOffset + kSpaceDim3 * collider.VertexNode(jacobian.vertices[k]);
          for (int c = 0; c < kSpaceDim3; ++c) {
            outRes[offset + c] += intWeight * columnGrad[kSpaceDim3 * (1 + k) + c];
          }
        }
      }
      continue;
    }
    // p - p0 = x - x0 - Σ_k w_k (v_k - v0_k): its derivative wrt w_k.
    slipWeights.resize_noinit(numVertices);
    for (int k = 0; k < numVertices; ++k) {
      int const vertex = jacobian.vertices[k];
      slipWeights[k] = -Dot(
          dRel,
          collider.VertexPosition(displacements, vertex) -
              collider.VertexPosition(displacementsStageStart, vertex));
    }
    columnGrad.resize_noinit(numColumns);
    for (int column = 0; column < numColumns; ++column) {
      real value = dDistance * jacobian.dDistance[column] + Dot(dGrad, jacobian.dGrad[column]);
      for (int k = 0; k < numVertices; ++k) {
        value += slipWeights[k] * jacobian.dWeights[k * numColumns + column];
      }
      columnGrad[column] = value;
    }
    // The sample: p - p0 moves with -x0.
    Real3 gradSample;
    for (int c = 0; c < kSpaceDim3; ++c) {
      gradSample[c] = -dRel[c] + columnGrad[c];
    }
    inOutResponse.force[s] = -gradSample;
    // The vertices: p - p0 moves with w_k v0_k.
    if (!outRes.empty()) {
      real const intWeight = intWeights[sample];
      for (int k = 0; k < numVertices; ++k) {
        int const offset = colliderDofsOffset + kSpaceDim3 * collider.VertexNode(jacobian.vertices[k]);
        for (int c = 0; c < kSpaceDim3; ++c) {
          outRes[offset + c] += intWeight *
              (jacobian.weights[k] * dRel[c] + columnGrad[kSpaceDim3 * (1 + k) + c]);
        }
      }
    }
  }
  return true;
}

RimlsSelfSample const* GetRimlsSelfSample(
    entt::registry const& reg,
    entt::entity colliding,
    entt::entity collider,
    int sample,
    RimlsSelfSample& outSample) {
  auto const& rimlsCollider = reg.get<CRimlsCollider const>(collider);
  if (colliding != collider || rimlsCollider.selfExclusionRadius <= 0_r) {
    return nullptr;
  }
  outSample.restPosition = deformable::ContactSampleRestPosition(reg, colliding, sample);
  outSample.numCorners = 0;
  if (!rimlsCollider.geodesicOffsets.empty()) {
    // The vertices of a shell are its nodes.
    deformable::ForEachContactSampleNode(reg, colliding, sample, [&](int dof, real /*weight*/) {
      MOCHI_ASSERT_VERBOSE(
          outSample.numCorners < RimlsSelfSample::kMaxCorners, "Too many sample nodes.");
      outSample.corners[outSample.numCorners++] = dof / kSpaceDim3;
    });
  }
  return &outSample;
}

Real3 AddRimlsSlipAdjoint(
    CRimlsCollider const& collider,
    RimlsStageStartJacobian const& jacobian,
    Real3 const& slipBar,
    ColumnVectorView<real const> displacements,
    ColumnVectorView<real const> displacementsStageStart,
    ColumnVectorView<real> outCurr,
    ColumnVectorView<real> outPrev,
    Real3& outAnchorOffsetGrad) {
  int const numVertices = isize(jacobian.vertices);
  int const numColumns = jacobian.NumColumns();
  outAnchorOffsetGrad = {};
  if (jacobian.charted) {
    // p - p0 = x - x0 - (X(P) - X(P0)), with the anchor point A = x0 - z.
    DynamicArray<real> chartColumns;
    Real3 anchorGrad;
    ChartAdjoint(
        collider, jacobian, slipBar, displacements, displacementsStageStart, chartColumns,
        anchorGrad);
    AddChartedJacobianAdjoint(collider, collider.mesh, jacobian, slipBar, -1_r, 0, outCurr);
    AddChartedJacobianAdjoint(
        collider, collider.meshStageStart, jacobian, slipBar, 1_r, 0, outPrev);
    for (int k = 0; k < numVertices; ++k) {
      int const offset = kSpaceDim3 * collider.VertexNode(jacobian.vertices[k]);
      for (int c = 0; c < kSpaceDim3; ++c) {
        outPrev[offset + c] -= chartColumns[kSpaceDim3 * (1 + k) + c];
      }
    }
    outAnchorOffsetGrad = anchorGrad;
    Real3 sampleGrad;
    for (int c = 0; c < kSpaceDim3; ++c) {
      sampleGrad[c] = -chartColumns[c] - anchorGrad[c];
    }
    return sampleGrad;
  }
  Real3 sampleGrad = {};
  for (int k = 0; k < numVertices; ++k) {
    int const vertex = jacobian.vertices[k];
    int const offset = kSpaceDim3 * collider.VertexNode(vertex);
    real const weight = jacobian.weights[k];
    // The derivative of the slip wrt w_k, and the vertices at the end and the stage start.
    real const slipWeight = -Dot(
        slipBar,
        collider.VertexPosition(displacements, vertex) -
            collider.VertexPosition(displacementsStageStart, vertex));
    for (int c = 0; c < kSpaceDim3; ++c) {
      outCurr[offset + c] -= weight * slipBar[c];
      outPrev[offset + c] += weight * slipBar[c];
    }
    Span<real const> const dWeight =
        MakeConstSpan(jacobian.dWeights).subspan(static_cast<size_t>(k * numColumns), numColumns);
    for (int c = 0; c < kSpaceDim3; ++c) {
      sampleGrad[c] += slipWeight * dWeight[c];
    }
    for (int j = 0; j < numVertices; ++j) {
      int const offsetJ = kSpaceDim3 * collider.VertexNode(jacobian.vertices[j]);
      for (int c = 0; c < kSpaceDim3; ++c) {
        outPrev[offsetJ + c] += slipWeight * dWeight[kSpaceDim3 * (1 + j) + c];
      }
    }
  }
  return sampleGrad;
}

void FreezeRimlsContacts(
    entt::registry& reg,
    Span<entt::entity const> actors,
    std::function<void()> const& detect) {
  // An entry for each actor that may collide with each surface, which its detection fills.
  for (entt::entity const e : actors) {
    if (auto* collider = reg.try_get<CRimlsCollider>(e)) {
      collider->frozen = false;
      collider->capturing = true;
      collider->frozenContacts.clear();
      for (entt::entity const colliding : actors) {
        if (auto const* samples =
                reg.try_get<CContactSamples<TimeStep::Current> const>(colliding)) {
          DynamicArray<int> inContact;
          inContact.resize(isize(samples->positions), 0);
          collider->frozenContacts.push_back(
              {.colliding = colliding, .inContact = std::move(inContact)});
        }
      }
    }
  }
  detect();
  for (entt::entity const e : actors) {
    if (auto* collider = reg.try_get<CRimlsCollider>(e)) {
      collider->capturing = false;
      collider->frozen = true;
      ComputeRimlsStageStartJacobians(reg, e);
    }
  }
}

Real3 AddRimlsGradientAdjoint(
    entt::registry const& reg,
    entt::entity colliding,
    entt::entity collider,
    int sample,
    bool stageStart,
    Real3 const& gBar,
    ColumnVectorView<real> outGrad) {
  real const gBarNorm = Norm(gBar);
  if (gBarNorm == 0_r) {
    return {};
  }
  auto const& rimls = reg.get<CRimlsCollider const>(collider);
  rimls::RimlsMesh const& mesh = stageStart ? rimls.meshStageStart : rimls.mesh;
  SpatialHashTable const& hashTable = stageStart ? rimls.hashTableStageStart : rimls.hashTable;
  Real3 const x = stageStart
      ? GetRimlsSampleFrame<TimeStep::StageStart>(reg, colliding, collider)(sample)
      : GetRimlsSampleFrame<TimeStep::Current>(reg, colliding, collider)(sample);
  // The candidates of x serve both evaluations: Evaluate leaves out those beyond the radius.
  DynamicArray<int> candidates;
  hashTable.IteratePointsNearPosition(
      x, [&](int vertexIndex) { candidates.push_back(vertexIndex); });
  RimlsSelfSample selfSample;
  rimls.ExcludeSelfNeighborhood(
      candidates, GetRimlsSelfSample(reg, colliding, collider, sample, selfSample));
  std::sort(candidates.begin(), candidates.end());
  real distance = 0_r;
  Real3 grad;
  if (candidates.empty() ||
      !mesh.EvaluateWithEdgeFade(
          x, MakeConstSpan(candidates), rimls.params, rimls.twoSided, distance, grad)) {
    return {};
  }
  real const side = (rimls.twoSided && distance < 0_r) ? -1_r : 1_r;
  // Central differences along gBar, of a step small against the support radius, over which the
  // surface varies.
  real const h = (sizeof(real) == sizeof(float) ? 1e-3_r : 1e-6_r) * rimls.params.radius;
  Real3 const direction = gBar / gBarNorm;
  real const scale = side * gBarNorm / (2_r * h);
  DynamicArray<int> vertices[2];
  DynamicArray<Real3> vertexGrads[2];
  Real3 grads[2];
  for (int k = 0; k < 2; ++k) {
    Real3 const xk = x + (k == 0 ? h : -h) * direction;
    if (!mesh.EvaluateWithEdgeFade(
            xk,
            MakeConstSpan(candidates),
            rimls.params,
            rimls.twoSided,
            distance,
            grads[k],
            &vertices[k],
            &vertexGrads[k])) {
      return {};
    }
  }
  for (int k = 0; k < 2; ++k) {
    real const sign = k == 0 ? scale : -scale;
    for (int j = 0; j < isize(vertices[k]); ++j) {
      int const offset = kSpaceDim3 * rimls.VertexNode(vertices[k][j]);
      for (int c = 0; c < kSpaceDim3; ++c) {
        outGrad[offset + c] += sign * vertexGrads[k][j][c];
      }
    }
  }
  return scale * (grads[0] - grads[1]);
}

void RebaseRimlsFrictionAnchors(entt::registry& reg, entt::entity colliding) {
  auto rebase = [&](auto* collisions) {
    if (!collisions) {
      return;
    }
    DynamicArray<int> pointVertices;
    DynamicArray<real> pointWeights;
    for (ActiveCollision& collision : *collisions) {
      auto const* collider = std::as_const(reg).try_get<CRimlsCollider const>(collision.colliderEntity);
      ContactDetectionResult& result = collision.collisionResult;
      if (!collider || result.keepsAnchor.empty()) {
        continue;
      }
      // The material point of the next step is that of the stage-start surface at the stage-start
      // position of the sample: the surface and the positions of this step's end, which the last
      // collision detection evaluated.
      RimlsSampleFrame const frame =
          GetRimlsSampleFrame<TimeStep::Current>(reg, colliding, collision.colliderEntity);
      Span<Real3 const> const vertexPositions = collider->mesh.Positions();
      for (int k = 0; k < isize(result.sampleIndices); ++k) {
        Real3 const x = frame(result.sampleIndices[k]);
        RimlsSelfSample selfSample;
        if (!collider->MaterialPointOnScratch(
                x,
                pointVertices,
                pointWeights,
                GetRimlsSelfSample(
                    reg, colliding, collision.colliderEntity, result.sampleIndices[k], selfSample))) {
          continue;
        }
        Real3 materialPosition = {};
        for (int v = 0; v < isize(pointVertices); ++v) {
          materialPosition += pointWeights[v] * vertexPositions[pointVertices[v]];
        }
        result.posColliding[k] = x - materialPosition;
      }
    }
  };
  rebase(reg.try_get<CActiveCollisions</*kIsSync*/ false, TimeStep::Current>>(colliding));
  rebase(reg.try_get<CActiveCollisions</*kIsSync*/ true, TimeStep::Current>>(colliding));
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
  ecs::RegisterComponent<TagRimlsSelfContact>(reg);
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
  // The vertices of the surface are the shell's nodes, whose DoFs move them: the point cloud must
  // be nodal.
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

  MOCHI_ERROR_IF_NOT(
      params.edgeFadeEnd == 0_r ||
          (params.edgeFadeBegin >= 0_r && params.edgeFadeEnd > params.edgeFadeBegin &&
           params.edgeFadeEnd <= 1_r),
      error,
      "IMLS collider edge fade: edgeFadeEnd must be at most 1 and exceed edgeFadeBegin, which "
      "must not be negative, or be 0 to turn the fade off.");
  MOCHI_ERROR_RETURN(error);

  rimls::RimlsParams const rimlsParams{
      .radius = params.radius,
      .sigmaR = params.sigmaR,
      .sigmaN = params.sigmaN,
      .edgeFadeBegin = params.edgeFadeBegin,
      .edgeFadeEnd = params.edgeFadeEnd};
  MOCHI_ERROR_IF(
      params.selfContact && params.selfContactExclusionRadius != 0_r &&
          !(params.selfContactExclusionRadius > params.radius),
      error,
      "IMLS self-contact exclusion radius must exceed the support radius, or be 0 for the default.");
  MOCHI_ERROR_RETURN(error);
  // Without self-contact on the surface, a shell's own contacts are those of its point cloud, which
  // differentiable scenes do not support (see ValidateShellDifferentiabilitySupport).
  MOCHI_ERROR_IF(
      isShell && !params.selfContact && reg.try_ctx<TagDifferentiableScene>() &&
          reg.get<CPointCloudColliderParams const>(e).selfContact,
      error,
      "Differentiable shells do not support point-cloud self-contact "
      "(PointCloudColliderParams::selfContact). Use ImlsColliderParams::selfContact instead.");
  MOCHI_ERROR_RETURN(error);
  if (isShell) {
    EnableForShell(reg, e, rimlsParams, error);
  } else {
    EnableForSoft(reg, e, rimlsParams, error);
  }
  MOCHI_ERROR_RETURN(error);

  auto& collider = reg.get<CRimlsCollider>(e);
  collider.selfExclusionRadius = !params.selfContact ? 0_r
      : params.selfContactExclusionRadius > 0_r      ? params.selfContactExclusionRadius
                                                     : 2_r * params.radius;
  // Shells measure the exclusion along their surface.
  if (isShell && collider.selfExclusionRadius > 0_r) {
    collider.ComputeGeodesicNeighborhoods(
        reg.get<CTriangularMesh const>(e).mesh->GetElementConnectivity());
  }
  UpdateRimlsCollider(
      reg.get<CFinalDisplacementRef<TimeStep::Current> const>(e),
      reg.get<CFinalDisplacementRef<TimeStep::StageStart> const>(e),
      collider);
  // Contacts are positioned relative to their material point, which follows the material.
  reg.emplace_or_replace<TagDeformableFrictionAnchors>(e);
  // Without self-contact on the surface, a shell's own contacts are those of its point cloud.
  if (collider.selfExclusionRadius > 0_r) {
    reg.emplace_or_replace<TagRimlsSelfContact>(e);
  } else {
    reg.remove<TagRimlsSelfContact>(e);
  }
}
} // namespace rimls_contact

} // namespace mochi
