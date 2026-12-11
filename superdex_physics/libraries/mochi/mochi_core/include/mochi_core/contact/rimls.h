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

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/span.h>

namespace mochi::rimls {

/**
 * @brief Parameters of the Robust Implicit Moving Least Squares (RIMLS)
 * surface.
 *
 * The RIMLS surface of a set of oriented points {c_k, n_k} is the zero level
 * set of
 *
 *   d(x) = Σ_k w_k(x) s_k(x) / Σ_k w_k(x),   s_k(x) = (x - c_k)·n_k,
 *
 * where w_k = φ_k · exp(-(s_k - f0)² / (σr h)²) · exp(-|n_k - ∇f0|² / σn²),
 * φ_k = (1 - |x - c_k|² / h²)⁴ is a compactly supported weight of radius h, and
 * f0 = Σ φ_k s_k / Σ φ_k is the plain IMLS distance that the robust weights
 * refine (one RIMLS iteration). The weight is C² at its support boundary, so d
 * is C² wherever some point is within the radius.
 *
 * See Du, Li, Coros and Thomaszewski, "Robust and Artefact-Free Deformable
 * Contact with Smooth Surface Representations", Computer Graphics Forum 43(8),
 * 2024, and Öztireli, Guennebaud and Gross, "Feature Preserving Point Set
 * Surfaces based on Non-Linear Kernel Regression", 2009.
 */
struct RimlsParams {
  /// Support radius h of the compact weight. Points farther than h from x don't
  /// contribute. The paper recommends 2 to 3 times the largest edge length of
  /// the mesh.
  real radius = 1_r;
  /// Scale σr of the residual weight, relative to the radius. It down-weights
  /// points whose tangent plane disagrees with the IMLS estimate (sharp
  /// features, the far side of thin parts).
  real sigmaR = 0.5_r;
  /// Scale σn of the normal weight, which down-weights points whose normal
  /// disagrees with the IMLS gradient. The paper uses 0.5 (sharper) to 1.5
  /// (smoother).
  real sigmaN = 1_r;
};

/**
 * @brief Evaluates the RIMLS signed distance at x and its gradients.
 *
 * @param[in] x Query point.
 * @param[in] centers Point positions c_k.
 * @param[in] normals Unit point normals n_k, 1-to-1 with centers.
 * @param[in] params Surface parameters.
 * @param[out] outDistance Signed distance d(x).
 * @param[out] outGradX Gradient ∂d/∂x.
 * @param[out] outGradCenters Optional: ∂d/∂c_k, 1-to-1 with centers, or empty
 * to skip.
 * @param[out] outGradNormals Optional: ∂d/∂n_k, 1-to-1 with centers, or empty
 * to skip.
 *
 * @return False, with all outputs zero, if no point is within the support
 * radius of x.
 *
 * @note The gradients are exact: they include the dependency of the robust
 * weights on f0 and ∇f0.
 * @note Computed in double precision regardless of the precision of real.
 */
bool EvaluateRimls(
    Real3 const& x,
    Span<Real3 const> centers,
    Span<Real3 const> normals,
    RimlsParams const& params,
    real& outDistance,
    Real3& outGradX,
    Span<Real3> outGradCenters = {},
    Span<Real3> outGradNormals = {});

/**
 * @brief RIMLS surface of a deforming triangle mesh, whose points are the mesh
 * vertices and whose normals are the normalized area-weighted vertex normals
 * (the sum of the incident face normals).
 *
 * Gradients with respect to the normals are chained to the vertex positions
 * through the incident triangles, so the distance can couple a query point to
 * the mesh DoFs.
 *
 * @note Call @ref UpdatePositions whenever the vertices move, before @ref
 * Evaluate.
 * @note Unlike WuKong's fixed-valence one-ring fan, the vertex normals sum the
 * incident triangles, which handles boundary vertices and any valence.
 */
class RimlsMesh {
 public:
  RimlsMesh() = default;
  RimlsMesh(int numVertices, Span<Int3 const> triangles);

  /// @brief Sets the vertex positions and recomputes the vertex normals.
  void UpdatePositions(Span<Real3 const> positions);

  [[nodiscard]] int NumVertices() const {
    return static_cast<int>(_positions.size());
  }

  [[nodiscard]] Span<Real3 const> Positions() const {
    return MakeConstSpan(_positions);
  }

  [[nodiscard]] Span<Real3 const> Normals() const {
    return MakeConstSpan(_normals);
  }

  /**
   * @brief Evaluates the RIMLS signed distance at x from the given candidate
   * vertices.
   *
   * @param[in] x Query point.
   * @param[in] candidates Indices of the vertices that may be within the
   * support radius of x (e.g. from a spatial query). Vertices outside the
   * radius are ignored. For self-contact, the caller excludes the vertices near
   * the query point on the surface.
   * @param[in] params Surface parameters.
   * @param[out] outDistance Signed distance.
   * @param[out] outGradX Gradient with respect to x.
   * @param[out] outVertexIndices Optional: vertices whose position the distance
   * depends on.
   * @param[out] outVertexGrads Optional: ∂d/∂p of each vertex in
   * outVertexIndices, 1-to-1.
   *
   * @return False if no candidate is within the support radius of x.
   */
  bool Evaluate(
      Real3 const& x,
      Span<int const> candidates,
      RimlsParams const& params,
      real& outDistance,
      Real3& outGradX,
      DynamicArray<int>* outVertexIndices = nullptr,
      DynamicArray<Real3>* outVertexGrads = nullptr) const;

 private:
  DynamicArray<Int3> _triangles;
  // Incident triangles of each vertex, in CSR format.
  DynamicArray<int> _incidentOffsets;
  DynamicArray<int> _incidentTriangles;

  DynamicArray<Real3> _positions;
  DynamicArray<Real3> _normals;
  // Norm of the unnormalized vertex normal (twice the incident area-weighted
  // normal sum).
  DynamicArray<real> _normalLengths;

  // Scratch for Evaluate.
  mutable DynamicArray<Real3> _scratchCenters;
  mutable DynamicArray<Real3> _scratchNormals;
  mutable DynamicArray<Real3> _scratchGradCenters;
  mutable DynamicArray<Real3> _scratchGradNormals;
  mutable DynamicArray<int> _scratchIndices;
};

} // namespace mochi::rimls
