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

#include <array>

namespace mochi::rimls {

/// Weight ε of the blended normal in the frame vector of a chart (see RimlsMesh::ChartFrame).
inline constexpr real kChartFrameNormalBlend = 0.01_r;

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
  /// Fade of the surface past its edges (see @ref ComputeEdgeLift): the support weight at which
  /// the fade begins and ends, as that of a single vertex at these fractions of the radius. 0 for
  /// edgeFadeEnd turns the fade off.
  real edgeFadeBegin = 0_r;
  real edgeFadeEnd = 0_r;
  /// Regularization ε of the chart of a material point (see @ref RimlsMesh::ChartPoint): the
  /// tangential moment matrix of its vertices gains ε h² I where the vertices are nearly
  /// collinear, which bounds its inverse. The share goes smoothly to zero as the smaller
  /// eigenvalue of the matrix reaches 0.01 h²: vertices that span a plane get none, so that their
  /// chart reproduces the point exactly.
  real chartRegularization = 1e-3_r;
};

/**
 * @brief Lift of the distance where the surface has little support, past its edges.
 *
 * Within the radius of the last vertices of an open surface, such as a sheet past its free edges,
 * the distance extends the surface as a smooth continuation, where no material is. There, the
 * support weight S = Σ_k φ_k of the vertices, with φ_k the compact weights (see @ref RimlsParams),
 * is small: that of vertices far from x. The lift
 *
 *   Φ = L τ³,   τ = (S1 - S) / (S1 - S0),   L = h / 20,
 *
 * for S < S1 and 0 otherwise, with S1 and S0 the weights (1 - a²)⁴ and (1 - b²)⁴ of a single
 * vertex at the edgeFadeBegin and edgeFadeEnd fractions a and b of the radius h, raises the
 * contact distance by Φ, so that the penalty and the friction of a contact fade out smoothly (C²)
 * as the support weakens, by up to about h / 20. The lift depends on x and the vertices only, like
 * the distance.
 *
 * @param[in] params Surface parameters: the fade is off if edgeFadeEnd is 0.
 * @param[in] support Support weight S.
 * @param[out] outDLift dΦ/dS, 0 without lift.
 *
 * @return The lift Φ.
 */
double ComputeEdgeLift(RimlsParams const& params, double support, double& outDLift);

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
 * @param[out] outWeights Optional: normalized robust weights w_k / Σ w, 1-to-1 with centers, or
 * empty to skip. They sum to one, and are zero for points outside the support.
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
    Span<Real3> outGradNormals = {},
    Span<real> outWeights = {});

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

  /// @brief Sets the position of one vertex and recomputes the normals it changes: those of the
  /// vertices of its incident triangles. Equivalent to @ref UpdatePositions with only that vertex
  /// moved.
  void SetPosition(int vertex, Real3 const& position);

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

  /**
   * @brief The material point of the surface near x: the normalized robust weights w_j of the
   * vertices in the support of x (see EvaluateRimls). The point Σ_j w_j p_j blends the vertices
   * that the distance at x depends on most, and moves smoothly with x and the vertices, unlike the
   * nearest vertex.
   *
   * @param[out] outVertices Vertices with a nonzero weight, sorted.
   * @param[out] outWeights Their weights, 1-to-1, which sum to one.
   *
   * @return False if no candidate is within the support radius of x.
   */
  bool MaterialPoint(
      Real3 const& x,
      Span<int const> candidates,
      RimlsParams const& params,
      DynamicArray<int>& outVertices,
      DynamicArray<real>& outWeights) const;

  /**
   * @brief Like @ref Evaluate, with the lift of the distance of @ref ComputeEdgeLift: the distance
   * is d + σ Φ, with σ the sign of d on a two-sided surface and 1 otherwise, so that the contact
   * distance |d| or d grows by Φ. outGradX and outVertexGrads are its derivatives. Equivalent to
   * @ref Evaluate where Φ is 0.
   *
   * @param[in] twoSided Whether the contact distance is |d| rather than d.
   * @param[out] outLift Optional: Φ.
   */
  bool EvaluateWithEdgeFade(
      Real3 const& x,
      Span<int const> candidates,
      RimlsParams const& params,
      bool twoSided,
      real& outDistance,
      Real3& outGradX,
      DynamicArray<int>* outVertexIndices = nullptr,
      DynamicArray<Real3>* outVertexGrads = nullptr,
      real* outLift = nullptr) const;

  /**
   * @brief Evaluates the contact fields of a query point against the surface, in the form that
   * the contact pipeline uses for deformable colliders: a material point of the collider that the
   * contact is attached to, and the Jacobian of its position with respect to the vertex positions.
   *
   * The material point is q = Σ_j w_j p_j for given weights w_j, for example those of
   * @ref MaterialPoint at a reference state, held fixed. The Jacobian of the material point with
   * respect to vertex j is the 3x3 matrix
   *
   *   M_j = w_j (I - ĝ ĝᵀ) - ĝ (∂d/∂p_j)ᵀ / |g|,   g = ∂d/∂x,  ĝ = g / |g|.
   *
   * Tangentially the material point moves with the blend of the vertices, which defines the slip
   * that friction acts on. Along the normal it reproduces the exact gradient of the distance: for
   * vertex displacements δp_j, the distance changes by -g · Σ_j M_j δp_j = Σ_j ∂d/∂p_j · δp_j.
   * The matrices sum to the identity, so a rigid translation of the mesh moves the material point
   * with it.
   *
   * Friction may act in the plane of another normal n, such as that of the surface at the start of
   * a time step. Then the material point moves with the blend of the vertices in that plane, and
   * the normal part is along n instead:
   *
   *   M_j = w_j (I - n gᵀ / (n·g)) - n (∂d/∂p_j)ᵀ / (n·g),
   *
   * so that Σ_j M_jᵀ f = Σ_j w_j f for a force f ⊥ n, the exact gradient of a friction potential
   * of the blended slip, while the distance changes as above. The matrices still sum to the
   * identity. Where n is nearly perpendicular to ĝ (|n̂·ĝ| below 1e-3), ĝ is used instead.
   *
   * @param[in] pointVertices Vertices of the material point, sorted and unique. They need not be
   * in the support of x.
   * @param[in] pointWeights Their weights, 1-to-1, which sum to one.
   * @param[out] outVertexIndices Vertices the contact depends on, sorted and unique: those of the
   * distance and of the material point.
   * @param[out] outVertexJacs M_j of each vertex in outVertexIndices, 1-to-1, row-major.
   * @param[in] slipNormal Optional: the normal n of the plane of the slip, or nullptr for ĝ.
   * @param[in] twoSided Whether the contact distance is |d| rather than d: the side of the lift of
   * the distance past the edges of the surface (see @ref EvaluateWithEdgeFade), which the distance
   * and the Jacobians include.
   *
   * @return False if no candidate is within the support radius of x, or the gradient vanishes.
   */
  /**
   * @brief Charts a point near a material point (see @ref MaterialPoint) in local coordinates of the
   * surface, from the vertices and weights w_j of the material point, on this surface: the shape
   * functions α_j of a moving least squares fit with a linear basis in the tangent plane, and the
   * height β along the frame normal m (see @ref ChartFrameNormal), so that
   *
   *   X(α, β) = Σ_j α_j p_j + β m
   *
   * reproduces the point on this surface, and moves it with the vertices on another: exactly with
   * a rigid motion of the vertices, and with an affine motion in the plane of a flat support. With
   * p̄ = Σ_j w_j p_j, T an orthonormal basis of the plane normal to m and
   * C = Σ_j w_j Tᵀ (p_j - p̄)(p_j - p̄)ᵀ T, plus ε h² I where the vertices are nearly collinear
   * (see RimlsParams::chartRegularization),
   *
   *   α_j = w_j (1 + (p_j - p̄)ᵀ T C⁻¹ Tᵀ (y - p̄)),   β = m · (y - Σ_j α_j p_j),
   *
   * which do not depend on the choice of T. The α_j sum to one; they may be negative. The frame of
   * the chart (see @ref ChartFrame) is that of this surface, with the frame weights.
   *
   * @param[in] point The point y to chart.
   * @param[in] vertices Vertices of the material point and of its frame (see @ref FrameSupport),
   * sorted and unique.
   * @param[in] weights Their weights in the material point, 1-to-1, which sum to one.
   * @param[in] frameWeights Their weights in the frame, 1-to-1, which sum to one.
   * @param[out] outAlphas α_j, 1-to-1 with the vertices.
   * @param[out] outFrameCoefs The coefficients c_j of the frame, 1-to-1 with the vertices.
   * @param[out] outFrameRef The reference normal g of the frame.
   *
   * @return False if the frame normal vanishes.
   */
  bool ChartPoint(
      Real3 const& point,
      Span<int const> vertices,
      Span<real const> weights,
      Span<real const> frameWeights,
      RimlsParams const& params,
      Span<real> outAlphas,
      real& outBeta,
      Span<Real3> outFrameCoefs,
      Real3& outFrameRef) const;

  /**
   * @brief Blended normal of a material point: m = U / |U|, U = Σ_j w_j n_j, with n_j the vertex
   * normals of this surface. False, with m zero, if U vanishes.
   */
  bool FrameNormal(
      Span<int const> vertices,
      Span<real const> weights,
      Real3& outNormal,
      real& outLength) const;

  /**
   * @brief The vertices and weights of the frame of a chart of a material point (see @ref
   * ChartFrame). A material point on a shell may have only two vertices, on a line: then each
   * vertex keeps half its weight and spreads the other half evenly over its neighbors, the other
   * vertices of its triangles, if it has any, so that the affine fit of the frame has a plane. The
   * share goes smoothly to zero as the fit of the material point alone gets a plane, which it
   * then keeps. The weights of the material point, the frame weights, and the vertices, sorted
   * and unique, are 1-to-1.
   */
  void FrameSupport(
      Span<int const> vertices,
      Span<real const> weights,
      DynamicArray<int>& outVertices,
      DynamicArray<real>& outWeights,
      DynamicArray<real>& outFrameWeights) const;

  /**
   * @brief The frame weights of a material point (see @ref FrameSupport) within given vertices,
   * sorted and unique, with the weights of the material point 1-to-1: the weights of the neighbors
   * outside them are left out, and the others normalized.
   */
  void SpreadFrameWeights(
      Span<int const> vertices,
      Span<real const> weights,
      Span<real> outFrameWeights) const;

  /**
   * @brief The frame of a chart on this surface, from the weights w_j of the material point and
   * the frame weights f_j (see @ref FrameSupport): the coefficients c_j = f_j (p_j - p̄) of the
   * vertices, with p̄ = Σ_j f_j p_j, and the reference normal g, the blended normal of the
   * material point (see @ref FrameNormal). On a surface P, the frame normal of the chart (see
   * @ref ChartFrameNormal) is that of the affine fit A(P) = Σ_j (p_j - p̄) c_jᵀ of the vertices:
   * m = w / |w|, w = cof(A) g + ε ‖A‖² U, which a rotation of the vertices rotates, with
   * U = Σ_j w_j n_j the blended normal of the material point on P and ε = kChartFrameNormalBlend:
   * where the fit is degenerate (vertices on a line, without triangles), m is the blended normal.
   * Through g and U, the frame depends on the vertices of the material point and their neighbors
   * only. The other frame functions take the same weights. False if the blended normal vanishes.
   */
  bool ChartFrame(
      Span<int const> vertices,
      Span<real const> weights,
      Span<real const> frameWeights,
      Span<Real3> outCoefs,
      Real3& outRef) const;

  /// @brief The columns a_i = A e_i = Σ_j c_j[i] (p_j - p̄) of the affine fit of a frame (see
  /// @ref ChartFrame) on this surface.
  [[nodiscard]] std::array<Real3, 3> ChartFrameColumns(
      Span<int const> vertices,
      Span<real const> frameWeights,
      Span<Real3 const> frameCoefs) const;

  /// @brief Frame normal m = w / |w| of a frame (see @ref ChartFrame) on this surface, and |w|.
  /// False, with m zero, if it vanishes.
  bool ChartFrameNormal(
      Span<int const> vertices,
      Span<real const> weights,
      Span<real const> frameWeights,
      Span<Real3 const> frameCoefs,
      Real3 const& frameRef,
      Real3& outNormal,
      real& outLength) const;

  /// @brief Position X = Σ_j α_j p_j + β m on this surface of a point charted by @ref ChartPoint.
  [[nodiscard]] Real3 ChartedPosition(
      Span<int const> vertices,
      Span<real const> weights,
      Span<real const> frameWeights,
      Span<real const> alphas,
      real beta,
      Span<Real3 const> frameCoefs,
      Real3 const& frameRef) const;

  /**
   * @brief Jacobians of the position of a charted point (see @ref ChartedPosition) wrt the vertex
   * positions, K_j = α_j I + β ∂m/∂p_j, with ∂m/∂p_j that of the frame normal (see @ref
   * ChartFrame), through the affine fit and the vertex normals: nonzero on the vertices of the
   * frame and their neighbors. They sum to zero but for the identity: a translation moves the
   * point with it.
   *
   * @param[out] outVertices The vertices, sorted and unique.
   * @param[out] outJacs K_j, 1-to-1, row-major.
   */
  void ChartedJacobians(
      Span<int const> vertices,
      Span<real const> weights,
      Span<real const> frameWeights,
      Span<real const> alphas,
      real beta,
      Span<Real3 const> frameCoefs,
      Real3 const& frameRef,
      DynamicArray<int>& outVertices,
      DynamicArray<NdArray<real, 3, 3>>& outJacs) const;

  /**
   * @brief Like @ref EvaluateContact, with a material point that moves with the vertices by the
   * Jacobians K_j, such as those of @ref ChartedJacobians, rather than with fixed weights. The
   * Jacobian of the contact wrt vertex j is
   *
   *   M_j = (I - n gᵀ / (n·g)) K_j - n (∂d/∂p_j)ᵀ / (n·g),
   *
   * which is that of @ref EvaluateContact where K_j = w_j I.
   *
   * @param[in] pointVertices Vertices of the material point, sorted and unique.
   * @param[in] pointJacs K_j, 1-to-1, row-major.
   */
  bool EvaluateContactWithPointJacobians(
      Real3 const& x,
      Span<int const> candidates,
      RimlsParams const& params,
      Span<int const> pointVertices,
      Span<NdArray<real, 3, 3> const> pointJacs,
      real& outDistance,
      Real3& outGradX,
      DynamicArray<int>& outVertexIndices,
      DynamicArray<NdArray<real, 3, 3>>& outVertexJacs,
      Real3 const* slipNormal = nullptr,
      bool twoSided = false) const;

  bool EvaluateContact(
      Real3 const& x,
      Span<int const> candidates,
      RimlsParams const& params,
      Span<int const> pointVertices,
      Span<real const> pointWeights,
      real& outDistance,
      Real3& outGradX,
      DynamicArray<int>& outVertexIndices,
      DynamicArray<NdArray<real, 3, 3>>& outVertexJacs,
      Real3 const* slipNormal = nullptr,
      bool twoSided = false) const;

 private:
  // U = Σ_j w_j n_j.
  [[nodiscard]] Double3 BlendedNormal(Span<int const> vertices, Span<real const> weights) const;
  // The share of the weights of a material point that its vertices spread over their neighbors in
  // its frame (see FrameSupport), from the flatness of its own affine fit.
  [[nodiscard]] double SpreadFraction(Span<int const> vertices, Span<real const> weights) const;

  // Recomputes the normal of a vertex from the positions.
  void UpdateNormal(int vertex);

  // Evaluates the distance and gradients; optionally returns the vertices in the support and their
  // normalized robust weights, 1-to-1.
  bool EvaluateImpl(
      Real3 const& x,
      Span<int const> candidates,
      RimlsParams const& params,
      real& outDistance,
      Real3& outGradX,
      DynamicArray<int>* outVertexIndices,
      DynamicArray<Real3>* outVertexGrads,
      DynamicArray<int>* outSupport,
      DynamicArray<real>* outSupportWeights) const;

  DynamicArray<Int3> _triangles;
  // Incident triangles of each vertex, in CSR format.
  DynamicArray<int> _incidentOffsets;
  DynamicArray<int> _incidentTriangles;

  DynamicArray<Real3> _positions;
  DynamicArray<Real3> _normals;
  // Norm of the unnormalized vertex normal (twice the incident area-weighted
  // normal sum).
  DynamicArray<real> _normalLengths;
};

} // namespace mochi::rimls
