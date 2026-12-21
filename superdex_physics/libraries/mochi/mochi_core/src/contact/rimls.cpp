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

#include <mochi_core/contact/rimls.h>

#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/math_utils.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <tuple>

namespace mochi::rimls {

namespace {

using D3 = Double3;

D3 ToD(Real3 const& v) {
  return D3{double(v[0]), double(v[1]), double(v[2])};
}

Real3 ToR(D3 const& v) {
  return Real3{real(v[0]), real(v[1]), real(v[2])};
}

// Per-point quantities of the evaluation, kept for the reverse pass.
struct PointTerms {
  D3 r; // x - c
  D3 n;
  double s = 0.0;   // r·n
  double a = 0.0;   // 1 - |r|²/h², clamped to [0, 1]
  double phi = 0.0; // a⁴
  double g = 0.0;   // ∇φ = g r, g = -8 a³ / h²
  double e = 0.0;   // exp(-(s - f0)²/(σr h)² - |n - ∇f0|²/σn²)
  double w = 0.0;   // φ e
};

// Scratch of the evaluations, reused by the evaluations of a thread, which don't yield, so that they
// don't allocate. Each function has its own, as they call each other.
struct EvaluateRimlsScratch {
  DynamicArray<PointTerms> terms;
  DynamicArray<double> barS;
  DynamicArray<double> barPhi;
  DynamicArray<D3> barN;
};

struct EvaluateImplScratch {
  DynamicArray<int> supportIndices;
  DynamicArray<Real3> centers;
  DynamicArray<Real3> normals;
  DynamicArray<Real3> gradCenters;
  DynamicArray<Real3> gradNormals;
  DynamicArray<real> weights;
  DynamicArray<int> indices;
  DynamicArray<Real3> grads;
  DynamicArray<int> order;
};

struct MaterialPointScratch {
  DynamicArray<int> support;
  DynamicArray<real> weights;
  DynamicArray<int> order;
};

struct ChartScratch {
  DynamicArray<int> indices;
  DynamicArray<D3> rows; // Three per entry: the gradients of β m_0, β m_1 and β m_2.
  DynamicArray<int> order;
  DynamicArray<std::array<D3, 3>> merged;
};

struct EvaluateContactScratch {
  DynamicArray<int> gradIndices;
  DynamicArray<Real3> vertexGrads;
};

template <class ScratchT>
ScratchT& GetScratch() {
  thread_local ScratchT scratch;
  return scratch;
}

} // namespace

bool EvaluateRimls(
    Real3 const& xIn,
    Span<Real3 const> centers,
    Span<Real3 const> normals,
    RimlsParams const& params,
    real& outDistance,
    Real3& outGradX,
    Span<Real3> outGradCenters,
    Span<Real3> outGradNormals,
    Span<real> outWeights) {
  MOCHI_ASSERT(centers.size() == normals.size(), "Centers and normals must be 1-to-1.");
  MOCHI_ASSERT(
      outWeights.empty() || outWeights.size() == centers.size(),
      "outWeights must be empty or 1-to-1 with centers.");
  std::fill(outWeights.begin(), outWeights.end(), 0_r);
  MOCHI_ASSERT(
      outGradCenters.empty() || outGradCenters.size() == centers.size(),
      "outGradCenters must be empty or 1-to-1 with centers.");
  MOCHI_ASSERT(
      outGradNormals.empty() || outGradNormals.size() == centers.size(),
      "outGradNormals must be empty or 1-to-1 with centers.");
  MOCHI_ASSERT(params.radius > 0_r && params.sigmaR > 0_r && params.sigmaN > 0_r);

  outDistance = 0_r;
  outGradX = Real3{};
  std::fill(outGradCenters.begin(), outGradCenters.end(), Real3{});
  std::fill(outGradNormals.begin(), outGradNormals.end(), Real3{});

  size_t const numPoints = centers.size();
  double const h2 = double(params.radius) * double(params.radius);
  double const invSr2 = 1.0 / (double(params.sigmaR) * double(params.sigmaR) * h2);
  double const invSn2 = 1.0 / (double(params.sigmaN) * double(params.sigmaN));
  D3 const x = ToD(xIn);

  DynamicArray<PointTerms>& terms = GetScratch<EvaluateRimlsScratch>().terms;
  terms.clear();
  terms.resize(numPoints);

  // Forward pass 1: IMLS distance f0 and its gradient v = ∇f0.
  double W = 0.0; // Σ φ
  double F = 0.0; // Σ φ s
  D3 GW = {};     // Σ ∇φ
  D3 GF = {};     // Σ ∇φ s
  D3 N = {};      // Σ φ n
  for (size_t k = 0; k < numPoints; ++k) {
    PointTerms& t = terms[k];
    t.r = x - ToD(centers[k]);
    t.n = ToD(normals[k]);
    t.s = Dot(t.r, t.n);
    double const q = Dot(t.r, t.r);
    if (q >= h2) {
      continue; // Outside the support: all of a, φ, g and w stay zero.
    }
    t.a = 1.0 - q / h2;
    double const a2 = t.a * t.a;
    t.phi = a2 * a2;
    t.g = -8.0 * a2 * t.a / h2;
    W += t.phi;
    F += t.phi * t.s;
    GW += t.g * t.r;
    GF += (t.g * t.s) * t.r;
    N += t.phi * t.n;
  }
  if (!(W > 0.0)) {
    return false;
  }
  double const f0 = F / W;
  D3 const v = (GF - f0 * GW + N) / W;

  // Forward pass 2: robust weights and the RIMLS distance d = A / B.
  double A = 0.0;
  double B = 0.0;
  for (PointTerms& t : terms) {
    if (t.phi == 0.0) {
      continue;
    }
    double const res = t.s - f0;
    D3 const m = t.n - v;
    t.e = std::exp(-res * res * invSr2 - Dot(m, m) * invSn2);
    t.w = t.phi * t.e;
    A += t.w * t.s;
    B += t.w;
  }
  if (!(B > 0.0)) {
    // All robust weights underflowed. Falling back to f0 would make d
    // discontinuous, so report no surface instead.
    return false;
  }
  double const d = A / B;
  if (!outWeights.empty()) {
    for (size_t k = 0; k < numPoints; ++k) {
      outWeights[k] = real(terms[k].w / B);
    }
  }

  // Reverse pass 2. d̄ = 1.
  double const barA = 1.0 / B;
  double const barB = -d / B;
  double barF0 = 0.0;
  D3 barV = {};
  // Adjoints per point accumulated below.
  EvaluateRimlsScratch& scratch = GetScratch<EvaluateRimlsScratch>();
  DynamicArray<double>& barS = scratch.barS;
  DynamicArray<double>& barPhi = scratch.barPhi;
  DynamicArray<D3>& barN = scratch.barN;
  barS.clear();
  barS.resize(numPoints, 0.0);
  barPhi.clear();
  barPhi.resize(numPoints, 0.0);
  barN.clear();
  barN.resize(numPoints, D3{});
  for (size_t k = 0; k < numPoints; ++k) {
    PointTerms const& t = terms[k];
    if (t.phi == 0.0) {
      continue;
    }
    double const barW = barA * t.s + barB;
    barS[k] += barA * t.w;
    barPhi[k] += barW * t.e;
    double const barLogE = barW * t.w; // ∂/∂(exponent) of w = φ exp(·)
    double const res = t.s - f0;
    D3 const m = t.n - v;
    double const barRes = barLogE * (-2.0 * res * invSr2);
    D3 const barM = (barLogE * (-2.0 * invSn2)) * m;
    barS[k] += barRes;
    barF0 -= barRes;
    barN[k] += barM;
    barV -= barM;
  }

  // Reverse pass 1: v = (GF - f0 GW + N) / W, f0 = F / W.
  D3 const barGF = barV / W;
  D3 const barGW = (-f0 / W) * barV;
  D3 const barNsum = barV / W;
  barF0 += -Dot(GW, barV) / W;
  double barW = -Dot(v, barV) / W;
  double const barF = barF0 / W;
  barW += -f0 * barF0 / W;

  D3 barX = {};
  for (size_t k = 0; k < numPoints; ++k) {
    PointTerms const& t = terms[k];
    if (t.phi == 0.0) {
      continue;
    }
    double barPhiK = barPhi[k] + barW + barF * t.s + Dot(barNsum, t.n);
    double barSK = barS[k] + barF * t.phi;
    double const rDotBarGF = Dot(barGF, t.r);
    double const barG = Dot(barGW, t.r) + t.s * rDotBarGF;
    barSK += t.g * rDotBarGF;
    D3 barR = t.g * barGW + (t.g * t.s) * barGF;
    D3 barNK = barN[k] + t.phi * barNsum;

    // s = r·n
    barR += barSK * t.n;
    barNK += barSK * t.r;

    // φ = a⁴, g = -8 a³ / h², a = 1 - r·r / h²
    double const barAK = barPhiK * 4.0 * t.a * t.a * t.a + barG * (-24.0 * t.a * t.a / h2);
    barR += (-2.0 * barAK / h2) * t.r;

    // r = x - c
    barX += barR;
    if (!outGradCenters.empty()) {
      outGradCenters[k] = ToR(-barR);
    }
    if (!outGradNormals.empty()) {
      outGradNormals[k] = ToR(barNK);
    }
  }

  outDistance = real(d);
  outGradX = ToR(barX);
  return true;
}

RimlsMesh::RimlsMesh(int numVertices, Span<Int3 const> triangles)
    : _triangles(triangles.begin(), triangles.end()) {
  MOCHI_ASSERT(numVertices >= 0);
  _incidentOffsets.resize(numVertices + 1, 0);
  for (Int3 const& tri : _triangles) {
    for (int i = 0; i < 3; ++i) {
      MOCHI_ASSERT(tri[i] >= 0 && tri[i] < numVertices, "Triangle vertex index out of range.");
      ++_incidentOffsets[tri[i] + 1];
    }
  }
  std::partial_sum(_incidentOffsets.begin(), _incidentOffsets.end(), _incidentOffsets.begin());
  _incidentTriangles.resize(_incidentOffsets.back());
  DynamicArray<int> cursor(_incidentOffsets.begin(), _incidentOffsets.end() - 1);
  for (int t = 0; t < static_cast<int>(_triangles.size()); ++t) {
    for (int i = 0; i < 3; ++i) {
      _incidentTriangles[cursor[_triangles[t][i]]++] = t;
    }
  }
  _positions.resize(numVertices, Real3{});
  _normals.resize(numVertices, Real3{});
  _normalLengths.resize(numVertices, 0_r);
}

static D3 TriangleCross(Span<Real3 const> positions, Int3 const& tri) {
  D3 const p0 = ToD(positions[tri[0]]);
  return Cross(ToD(positions[tri[1]]) - p0, ToD(positions[tri[2]]) - p0);
}

void RimlsMesh::UpdateNormal(int vertex) {
  Span<Real3 const> const pos = MakeConstSpan(_positions);
  D3 u = {};
  for (int j = _incidentOffsets[vertex]; j < _incidentOffsets[vertex + 1]; ++j) {
    u += TriangleCross(pos, _triangles[_incidentTriangles[j]]);
  }
  double const len = Norm(u);
  _normalLengths[vertex] = real(len);
  _normals[vertex] = len > 0.0 ? ToR(u / len) : Real3{};
}

void RimlsMesh::UpdatePositions(Span<Real3 const> positions) {
  MOCHI_ASSERT(positions.size() == _positions.size(), "Wrong number of vertex positions.");
  std::copy(positions.begin(), positions.end(), _positions.begin());
  for (int i = 0; i < NumVertices(); ++i) {
    UpdateNormal(i);
  }
}

void RimlsMesh::SetPosition(int vertex, Real3 const& position) {
  MOCHI_ASSERT(vertex >= 0 && vertex < NumVertices(), "Vertex index out of range.");
  _positions[vertex] = position;
  for (int j = _incidentOffsets[vertex]; j < _incidentOffsets[vertex + 1]; ++j) {
    for (int const v : _triangles[_incidentTriangles[j]]) {
      UpdateNormal(v);
    }
  }
}

bool RimlsMesh::Evaluate(
    Real3 const& x,
    Span<int const> candidates,
    RimlsParams const& params,
    real& outDistance,
    Real3& outGradX,
    DynamicArray<int>* outVertexIndices,
    DynamicArray<Real3>* outVertexGrads) const {
  return EvaluateImpl(
      x,
      candidates,
      params,
      outDistance,
      outGradX,
      outVertexIndices,
      outVertexGrads,
      nullptr,
      nullptr);
}

bool RimlsMesh::MaterialPoint(
    Real3 const& x,
    Span<int const> candidates,
    RimlsParams const& params,
    DynamicArray<int>& outVertices,
    DynamicArray<real>& outWeights) const {
  outVertices.clear();
  outWeights.clear();
  real distance = 0_r;
  Real3 grad;
  MaterialPointScratch& scratch = GetScratch<MaterialPointScratch>();
  DynamicArray<int>& support = scratch.support;
  DynamicArray<real>& weights = scratch.weights;
  if (!EvaluateImpl(x, candidates, params, distance, grad, nullptr, nullptr, &support, &weights)) {
    return false;
  }
  DynamicArray<int>& order = scratch.order;
  order.resize_noinit(support.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) { return support[a] < support[b]; });
  for (int const o : order) {
    if (weights[o] > 0_r) {
      outVertices.push_back(support[o]);
      outWeights.push_back(weights[o]);
    }
  }
  return !outVertices.empty();
}

double ComputeEdgeLift(RimlsParams const& params, double support, double& outDLift) {
  outDLift = 0.0;
  if (!(params.edgeFadeEnd > 0_r)) {
    return 0.0;
  }
  MOCHI_ASSERT_VERBOSE(params.edgeFadeBegin >= 0_r && params.edgeFadeEnd > params.edgeFadeBegin);
  auto weightAt = [](double fraction) {
    double const a = std::max(0.0, 1.0 - fraction * fraction);
    return a * a * a * a;
  };
  double const begin = weightAt(double(params.edgeFadeBegin));
  double const end = weightAt(double(params.edgeFadeEnd));
  if (!(support < begin)) {
    return 0.0;
  }
  // Φ = L τ³, with L = h / 20 and τ = (S1 - S) / (S1 - S0): dΦ/dS = -3 L τ² / (S1 - S0).
  double const length = double(params.radius) / 20.0;
  double const tau = (begin - support) / (begin - end);
  outDLift = -3.0 * length * tau * tau / (begin - end);
  return length * tau * tau * tau;
}

bool RimlsMesh::EvaluateWithEdgeFade(
    Real3 const& x,
    Span<int const> candidates,
    RimlsParams const& params,
    bool twoSided,
    real& outDistance,
    Real3& outGradX,
    DynamicArray<int>* outVertexIndices,
    DynamicArray<Real3>* outVertexGrads,
    real* outLift) const {
  if (outLift) {
    *outLift = 0_r;
  }
  if (!EvaluateImpl(
          x,
          candidates,
          params,
          outDistance,
          outGradX,
          outVertexIndices,
          outVertexGrads,
          nullptr,
          nullptr)) {
    return false;
  }
  if (!(params.edgeFadeEnd > 0_r)) {
    return true;
  }
  // The support weight S = Σ φ_k over the vertices of the evaluation, φ_k = (1 - |x - c_k|²/h²)⁴,
  // and its gradient ∂S/∂x = Σ -8 a³ (x - c_k) / h², which is minus that wrt c_k.
  double const h2 = double(params.radius) * double(params.radius);
  D3 const xd = ToD(x);
  double support = 0.0;
  D3 dSupport{};
  for (int const k : candidates) {
    if (!(_normalLengths[k] > 0_r)) {
      continue;
    }
    D3 const r = xd - ToD(_positions[k]);
    double const a = 1.0 - NormSqr(r) / h2;
    if (a > 0.0) {
      support += a * a * a * a;
      dSupport += (-8.0 * a * a * a / h2) * r;
    }
  }
  double dLift = 0.0;
  double const lift = ComputeEdgeLift(params, support, dLift);
  if (!(lift > 0.0)) {
    return true;
  }
  double const sign = (twoSided && outDistance < 0_r) ? -1.0 : 1.0;
  outDistance = real(double(outDistance) + sign * lift);
  outGradX = ToR(ToD(outGradX) + (sign * dLift) * dSupport);
  if (outLift) {
    *outLift = real(lift);
  }
  if (!outVertexIndices) {
    return true;
  }
  // The distance depends on the position of every vertex in the support: each has its entry.
  for (int const k : candidates) {
    if (!(_normalLengths[k] > 0_r)) {
      continue;
    }
    D3 const r = xd - ToD(_positions[k]);
    double const a = 1.0 - NormSqr(r) / h2;
    if (!(a > 0.0)) {
      continue;
    }
    auto const it = std::lower_bound(outVertexIndices->begin(), outVertexIndices->end(), k);
    MOCHI_ASSERT_VERBOSE(it != outVertexIndices->end() && *it == k);
    if (it != outVertexIndices->end() && *it == k) {
      Real3& grad = (*outVertexGrads)[static_cast<size_t>(it - outVertexIndices->begin())];
      grad = ToR(ToD(grad) + (sign * dLift * 8.0 * a * a * a / h2) * r);
    }
  }
  return true;
}

bool RimlsMesh::EvaluateContact(
    Real3 const& x,
    Span<int const> candidates,
    RimlsParams const& params,
    Span<int const> pointVertices,
    Span<real const> pointWeights,
    real& outDistance,
    Real3& outGradX,
    DynamicArray<int>& outVertexIndices,
    DynamicArray<NdArray<real, 3, 3>>& outVertexJacs,
    Real3 const* slipNormal,
    bool twoSided) const {
  MOCHI_ASSERT(
      pointVertices.size() == pointWeights.size() && !pointVertices.empty(),
      "The material point needs vertices and their weights.");
  MOCHI_ASSERT_VERBOSE(std::is_sorted(pointVertices.begin(), pointVertices.end()));
  outVertexIndices.clear();
  outVertexJacs.clear();
  EvaluateContactScratch& scratch = GetScratch<EvaluateContactScratch>();
  DynamicArray<int>& gradIndices = scratch.gradIndices;
  DynamicArray<Real3>& vertexGrads = scratch.vertexGrads;
  bool const found = EvaluateWithEdgeFade(
      x, candidates, params, twoSided, outDistance, outGradX, &gradIndices, &vertexGrads);
  D3 const g = ToD(outGradX);
  double const gNorm = Norm(g);
  if (!found || !(gNorm > 0.0)) {
    return false;
  }
  D3 const gHat = g / gNorm;
  // Normal n of the slip and 1 / (n·g): ĝ and 1 / |g| by default.
  D3 n = gHat;
  double invNDotG = 1.0 / gNorm;
  if (slipNormal) {
    D3 const given = ToD(*slipNormal);
    double const givenNorm = Norm(given);
    if (givenNorm > 0.0) {
      D3 const nHat = given / givenNorm;
      double const alignment = Dot(nHat, gHat);
      if (std::abs(alignment) >= 0.001) {
        n = nHat;
        invNDotG = 1.0 / (alignment * gNorm);
      }
    }
  }

  // Merge the sorted vertices of the distance and of the material point.
  size_t a = 0;
  size_t b = 0;
  while (a < gradIndices.size() || b < pointVertices.size()) {
    bool const takeA = a < gradIndices.size() &&
        (b == pointVertices.size() || gradIndices[a] <= pointVertices[b]);
    bool const takeB = b < pointVertices.size() &&
        (a == gradIndices.size() || pointVertices[b] <= gradIndices[a]);
    MOCHI_ASSERT_VERBOSE(!takeB || (pointVertices[b] >= 0 && pointVertices[b] < NumVertices()));
    // Normal part -n (∂d/∂p_j)ᵀ / (n·g), and tangential part w_j (I - n gᵀ / (n·g)).
    D3 const row = takeA ? ToD(vertexGrads[a]) * invNDotG : D3{};
    double const w = takeB ? double(pointWeights[b]) : 0.0;
    NdArray<real, 3, 3> jac;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        jac[r][c] =
            real(-n[r] * row[c] + w * ((r == c ? 1.0 : 0.0) - n[r] * g[c] * invNDotG));
      }
    }
    outVertexIndices.push_back(takeA ? gradIndices[a] : pointVertices[b]);
    outVertexJacs.push_back(jac);
    a += takeA ? 1 : 0;
    b += takeB ? 1 : 0;
  }
  return true;
}

bool RimlsMesh::FrameNormal(
    Span<int const> vertices,
    Span<real const> weights,
    Real3& outNormal,
    real& outLength) const {
  MOCHI_ASSERT_VERBOSE(vertices.size() == weights.size());
  D3 u = {};
  for (size_t k = 0; k < vertices.size(); ++k) {
    u += double(weights[k]) * ToD(_normals[vertices[k]]);
  }
  double const len = Norm(u);
  outLength = real(len);
  outNormal = len > 0.0 ? ToR(u / len) : Real3{};
  return len > 0.0;
}

void RimlsMesh::FrameSupport(
    Span<int const> vertices,
    Span<real const> weights,
    DynamicArray<int>& outVertices,
    DynamicArray<real>& outWeights,
    DynamicArray<real>& outFrameWeights) const {
  MOCHI_ASSERT_VERBOSE(vertices.size() == weights.size());
  outVertices.assign(vertices.begin(), vertices.end());
  for (int const vertex : SpreadFraction(vertices, weights) > 0.0 ? vertices : Span<int const>{}) {
    for (int j = _incidentOffsets[vertex]; j < _incidentOffsets[vertex + 1]; ++j) {
      for (int const corner : _triangles[_incidentTriangles[j]]) {
        outVertices.push_back(corner);
      }
    }
  }
  std::sort(outVertices.begin(), outVertices.end());
  outVertices.erase(std::unique(outVertices.begin(), outVertices.end()), outVertices.end());
  outWeights.clear();
  outWeights.resize(outVertices.size(), 0_r);
  for (size_t k = 0; k < vertices.size(); ++k) {
    auto const it = std::lower_bound(outVertices.begin(), outVertices.end(), vertices[k]);
    outWeights[static_cast<size_t>(it - outVertices.begin())] = weights[k];
  }
  outFrameWeights.resize_noinit(outVertices.size());
  SpreadFrameWeights(
      MakeConstSpan(outVertices), MakeConstSpan(outWeights), MakeSpan(outFrameWeights));
}

void RimlsMesh::SpreadFrameWeights(
    Span<int const> vertices,
    Span<real const> weights,
    Span<real> outFrameWeights) const {
  MOCHI_ASSERT_VERBOSE(
      vertices.size() == weights.size() && outFrameWeights.size() == vertices.size());
  std::fill(outFrameWeights.begin(), outFrameWeights.end(), 0_r);
  // Per thread, so that it doesn't allocate.
  thread_local DynamicArray<int> ring;
  double const spread = SpreadFraction(vertices, weights);
  double sum = 0.0;
  auto add = [&](int vertex, double weight) {
    auto const it = std::lower_bound(vertices.begin(), vertices.end(), vertex);
    if (it != vertices.end() && *it == vertex) {
      outFrameWeights[static_cast<size_t>(it - vertices.begin())] += real(weight);
      sum += weight;
    }
  };
  for (size_t k = 0; k < vertices.size(); ++k) {
    double const w = double(weights[k]);
    if (w == 0.0) {
      continue;
    }
    int const vertex = vertices[k];
    ring.clear();
    for (int j = _incidentOffsets[vertex]; j < _incidentOffsets[vertex + 1]; ++j) {
      for (int const corner : _triangles[_incidentTriangles[j]]) {
        if (corner != vertex) {
          ring.push_back(corner);
        }
      }
    }
    std::sort(ring.begin(), ring.end());
    ring.erase(std::unique(ring.begin(), ring.end()), ring.end());
    if (ring.empty() || spread == 0.0) {
      add(vertex, w);
      continue;
    }
    add(vertex, (1.0 - spread) * w);
    for (int const neighbor : ring) {
      add(neighbor, spread * w / double(ring.size()));
    }
  }
  if (sum > 0.0) {
    for (real& weight : outFrameWeights) {
      weight = real(double(weight) / sum);
    }
  }
}

bool RimlsMesh::ChartFrame(
    Span<int const> vertices,
    Span<real const> weights,
    Span<real const> frameWeights,
    Span<Real3> outCoefs,
    Real3& outRef) const {
  MOCHI_ASSERT_VERBOSE(vertices.size() == weights.size() && outCoefs.size() == vertices.size());
  MOCHI_ASSERT_VERBOSE(frameWeights.size() == vertices.size());
  real length = 0_r;
  if (!FrameNormal(vertices, weights, outRef, length)) {
    std::fill(outCoefs.begin(), outCoefs.end(), Real3{});
    return false;
  }
  D3 mean = {};
  for (size_t k = 0; k < vertices.size(); ++k) {
    mean += double(frameWeights[k]) * ToD(_positions[vertices[k]]);
  }
  for (size_t k = 0; k < vertices.size(); ++k) {
    outCoefs[k] = ToR(double(frameWeights[k]) * (ToD(_positions[vertices[k]]) - mean));
  }
  return true;
}

namespace {
// See RimlsMesh::ChartPoint.
constexpr double kChartWellConditioned = 0.01;
} // namespace
namespace {
// The columns a_i = Σ_j c_j[i] (p_j - p̄) of the affine fit of a chart frame.
std::array<D3, 3> FrameColumns(
    Span<Real3 const> positions,
    Span<int const> vertices,
    Span<real const> weights,
    Span<Real3 const> frameCoefs) {
  MOCHI_ASSERT_VERBOSE(vertices.size() == weights.size() && frameCoefs.size() == vertices.size());
  D3 mean = {};
  for (size_t k = 0; k < vertices.size(); ++k) {
    mean += double(weights[k]) * ToD(positions[vertices[k]]);
  }
  std::array<D3, 3> a = {};
  for (size_t k = 0; k < vertices.size(); ++k) {
    D3 const d = ToD(positions[vertices[k]]) - mean;
    for (int i = 0; i < 3; ++i) {
      a[i] += double(frameCoefs[k][i]) * d;
    }
  }
  return a;
}

// cof(A) g = g_0 a_1 × a_2 + g_1 a_2 × a_0 + g_2 a_0 × a_1.
D3 CofactorTimes(std::array<D3, 3> const& a, D3 const& g) {
  return g[0] * Cross(a[1], a[2]) + g[1] * Cross(a[2], a[0]) + g[2] * Cross(a[0], a[1]);
}

// The cross-product matrix [x]×, row-major.
std::array<D3, 3> CrossMatrix(D3 const& x) {
  return {D3{0.0, -x[2], x[1]}, D3{x[2], 0.0, -x[0]}, D3{-x[1], x[0], 0.0}};
}

// W_i = ∂(cof(A) g)/∂a_i, row-major: W_0 = g_1 [a_2]× - g_2 [a_1]×, and cyclically.
std::array<std::array<D3, 3>, 3> CofactorJacobians(std::array<D3, 3> const& a, D3 const& g) {
  std::array<std::array<D3, 3>, 3> out;
  for (int i = 0; i < 3; ++i) {
    int const i1 = (i + 1) % 3;
    int const i2 = (i + 2) % 3;
    std::array<D3, 3> const x1 = CrossMatrix(a[i2]);
    std::array<D3, 3> const x2 = CrossMatrix(a[i1]);
    for (int r = 0; r < 3; ++r) {
      out[i][r] = g[i1] * x1[r] - g[i2] * x2[r];
    }
  }
  return out;
}
} // namespace

namespace {
// ‖A‖² = Σ_i |a_i|².
double FrobeniusSqr(std::array<D3, 3> const& a) {
  return Dot(a[0], a[0]) + Dot(a[1], a[1]) + Dot(a[2], a[2]);
}

// w = cof(A) g + ε ‖A‖² U: the frame vector of a chart, which falls back to the blended normal U
// where the affine fit is degenerate (see RimlsMesh::ChartFrame).
D3 FrameVector(std::array<D3, 3> const& a, D3 const& g, D3 const& u) {
  return CofactorTimes(a, g) + double(kChartFrameNormalBlend) * FrobeniusSqr(a) * u;
}
} // namespace

double RimlsMesh::SpreadFraction(Span<int const> vertices, Span<real const> weights) const {
  // The flatness δ = |cof(A) g| / ‖A‖² of the affine fit of the material point alone, A the
  // weighted covariance of its vertices: about 1/2 for a fit with a plane, 0 for vertices on a
  // line.
  Real3 g;
  real length = 0_r;
  if (!FrameNormal(vertices, weights, g, length)) {
    return 0.0;
  }
  D3 mean = {};
  for (size_t k = 0; k < vertices.size(); ++k) {
    mean += double(weights[k]) * ToD(_positions[vertices[k]]);
  }
  std::array<D3, 3> a = {};
  for (size_t k = 0; k < vertices.size(); ++k) {
    D3 const d = ToD(_positions[vertices[k]]) - mean;
    for (int i = 0; i < 3; ++i) {
      a[i] += double(weights[k]) * d[i] * d;
    }
  }
  double const norm = FrobeniusSqr(a);
  if (!(norm > 0.0)) {
    return 0.5;
  }
  double const flatness = Norm(CofactorTimes(a, ToD(g))) / norm;
  // 1/2 below kFlat0, 0 above kFlat1, and C² in between.
  constexpr double kFlat0 = 0.05;
  constexpr double kFlat1 = 0.2;
  double const t = std::clamp((flatness - kFlat0) / (kFlat1 - kFlat0), 0.0, 1.0);
  return 0.5 * (1.0 - t * t * t * (10.0 - t * (15.0 - 6.0 * t)));
}

std::array<Real3, 3> RimlsMesh::ChartFrameColumns(
    Span<int const> vertices,
    Span<real const> frameWeights,
    Span<Real3 const> frameCoefs) const {
  std::array<D3, 3> const a =
      FrameColumns(MakeConstSpan(_positions), vertices, frameWeights, frameCoefs);
  return {ToR(a[0]), ToR(a[1]), ToR(a[2])};
}

bool RimlsMesh::ChartFrameNormal(
    Span<int const> vertices,
    Span<real const> weights,
    Span<real const> frameWeights,
    Span<Real3 const> frameCoefs,
    Real3 const& frameRef,
    Real3& outNormal,
    real& outLength) const {
  D3 const w = FrameVector(
      FrameColumns(MakeConstSpan(_positions), vertices, frameWeights, frameCoefs),
      ToD(frameRef),
      BlendedNormal(vertices, weights));
  double const len = Norm(w);
  outLength = real(len);
  outNormal = len > 0.0 ? ToR(w / len) : Real3{};
  return len > 0.0;
}

D3 RimlsMesh::BlendedNormal(Span<int const> vertices, Span<real const> weights) const {
  D3 u = {};
  for (size_t k = 0; k < vertices.size(); ++k) {
    u += double(weights[k]) * ToD(_normals[vertices[k]]);
  }
  return u;
}

bool RimlsMesh::ChartPoint(
    Real3 const& point,
    Span<int const> vertices,
    Span<real const> weights,
    Span<real const> frameWeights,
    RimlsParams const& params,
    Span<real> outAlphas,
    real& outBeta,
    Span<Real3> outFrameCoefs,
    Real3& outFrameRef) const {
  MOCHI_ASSERT_VERBOSE(vertices.size() == weights.size() && outAlphas.size() == vertices.size());
  MOCHI_ASSERT_VERBOSE(frameWeights.size() == vertices.size());
  Real3 mR;
  real uLength = 0_r;
  if (!ChartFrame(vertices, weights, frameWeights, outFrameCoefs, outFrameRef) ||
      !ChartFrameNormal(
          vertices,
          weights,
          frameWeights,
          MakeConstSpan(outFrameCoefs),
          outFrameRef,
          mR,
          uLength)) {
    std::fill(outAlphas.begin(), outAlphas.end(), 0_r);
    outBeta = 0_r;
    return false;
  }

  D3 const m = ToD(mR);
  // An orthonormal basis of the plane normal to m, from the axis least aligned with it.
  int axis = 0;
  for (int c = 1; c < 3; ++c) {
    if (std::abs(m[c]) < std::abs(m[axis])) {
      axis = c;
    }
  }
  D3 e = {};
  e[axis] = 1.0;
  D3 t1 = Cross(m, e);
  t1 = t1 / Norm(t1);
  D3 const t2 = Cross(m, t1);
  D3 mean = {};
  for (size_t k = 0; k < vertices.size(); ++k) {
    mean += double(weights[k]) * ToD(_positions[vertices[k]]);
  }
  double c00 = 0.0;
  double c01 = 0.0;
  double c11 = 0.0;
  for (size_t k = 0; k < vertices.size(); ++k) {
    D3 const d = ToD(_positions[vertices[k]]) - mean;
    double const a = Dot(t1, d);
    double const b = Dot(t2, d);
    double const w = double(weights[k]);
    c00 += w * a * a;
    c01 += w * a * b;
    c11 += w * b * b;
  }
  // The regularization keeps the chart from reproducing the point, by ε h² C⁻¹ Tᵀ (y - p̄), a
  // vector that does not turn with the surface: it is only for vertices near a line. It goes
  // smoothly to zero as the smaller eigenvalue of the moment matrix reaches
  // kChartWellConditioned h², far below that of vertices that span a plane.
  double const radiusSqr = double(params.radius) * double(params.radius);
  double const halfDiff = 0.5 * (c00 - c11);
  double const minEigenvalue = 0.5 * (c00 + c11) - std::sqrt(halfDiff * halfDiff + c01 * c01);
  double const conditioned =
      std::clamp(minEigenvalue / (kChartWellConditioned * radiusSqr), 0.0, 1.0);
  double const fade = (1.0 - conditioned) * (1.0 - conditioned) * (1.0 - conditioned);
  double const reg = double(params.chartRegularization) * radiusSqr * fade;
  c00 += reg;
  c11 += reg;
  double const det = c00 * c11 - c01 * c01;
  D3 const y = ToD(point) - mean;
  double const ya = Dot(t1, y);
  double const yb = Dot(t2, y);
  // C⁻¹ Tᵀ (y - p̄).
  double const ga = det > 0.0 ? (c11 * ya - c01 * yb) / det : 0.0;
  double const gb = det > 0.0 ? (c00 * yb - c01 * ya) / det : 0.0;
  D3 reproduced = {};
  for (size_t k = 0; k < vertices.size(); ++k) {
    D3 const p = ToD(_positions[vertices[k]]);
    D3 const d = p - mean;
    double const alpha = double(weights[k]) * (1.0 + Dot(t1, d) * ga + Dot(t2, d) * gb);
    outAlphas[k] = real(alpha);
    reproduced += alpha * p;
  }
  outBeta = real(Dot(m, ToD(point) - reproduced));
  return true;
}

Real3 RimlsMesh::ChartedPosition(
    Span<int const> vertices,
    Span<real const> weights,
    Span<real const> frameWeights,
    Span<real const> alphas,
    real beta,
    Span<Real3 const> frameCoefs,
    Real3 const& frameRef) const {
  MOCHI_ASSERT_VERBOSE(vertices.size() == weights.size() && alphas.size() == vertices.size());
  D3 position = {};
  for (size_t k = 0; k < vertices.size(); ++k) {
    position += double(alphas[k]) * ToD(_positions[vertices[k]]);
  }
  Real3 m;
  real length = 0_r;
  std::ignore = ChartFrameNormal(vertices, weights, frameWeights, frameCoefs, frameRef, m, length);
  return ToR(position + double(beta) * ToD(m));
}

void RimlsMesh::ChartedJacobians(
    Span<int const> vertices,
    Span<real const> weights,
    Span<real const> frameWeights,
    Span<real const> alphas,
    real beta,
    Span<Real3 const> frameCoefs,
    Real3 const& frameRef,
    DynamicArray<int>& outVertices,
    DynamicArray<NdArray<real, 3, 3>>& outJacs) const {
  MOCHI_ASSERT_VERBOSE(vertices.size() == weights.size() && alphas.size() == vertices.size());
  MOCHI_ASSERT_VERBOSE(
      frameWeights.size() == vertices.size() && frameCoefs.size() == vertices.size());
  outVertices.clear();
  outJacs.clear();
  ChartScratch& scratch = GetScratch<ChartScratch>();
  DynamicArray<int>& indices = scratch.indices;
  DynamicArray<D3>& rows = scratch.rows;
  indices.clear();
  rows.clear();
  double const b = double(beta);
  // ∂m/∂p_j = (I - m mᵀ) / |w| ∂w/∂p_j, with w = cof(A) g + ε ‖A‖² U (see FrameVector),
  // ∂w/∂p_j = Σ_i ĉ_j[i] (W_i + 2 ε U a_iᵀ) + ε ‖A‖² ∂U/∂p_j, ĉ_j = c_j - f_j Σ_k c_k, and U
  // moving with the vertex normals. Rows of β ∂m_r/∂p_j, three per entry.
  std::array<D3, 3> const a =
      FrameColumns(MakeConstSpan(_positions), vertices, frameWeights, frameCoefs);
  D3 const g = ToD(frameRef);
  D3 const u = BlendedNormal(vertices, weights);
  double const eps = double(kChartFrameNormalBlend);
  double const rho = eps * FrobeniusSqr(a);
  D3 const w = CofactorTimes(a, g) + rho * u;
  double const len = Norm(w);
  bool const hasFrame = b != 0.0 && len > 0.0;
  // β (I - m mᵀ) / |w| (W_i + 2 ε U a_iᵀ), row-major, per column a_i.
  std::array<std::array<D3, 3>, 3> proj = {};
  D3 sum = {};
  D3 m = {};
  if (hasFrame) {
    m = w / len;
    std::array<std::array<D3, 3>, 3> const jw = CofactorJacobians(a, g);
    for (int i = 0; i < 3; ++i) {
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          double value = 0.0;
          for (int t = 0; t < 3; ++t) {
            double const dw = jw[i][t][c] + 2.0 * eps * u[t] * a[i][c];
            value += ((r == t ? 1.0 : 0.0) - m[r] * m[t]) * dw;
          }
          proj[i][r][c] = b * value / len;
        }
      }
    }
    for (size_t k = 0; k < vertices.size(); ++k) {
      sum += ToD(frameCoefs[k]);
    }
  }
  // The α_j I part, and the fit part.
  for (size_t k = 0; k < vertices.size(); ++k) {
    indices.push_back(vertices[k]);
    D3 const coef = hasFrame ? ToD(frameCoefs[k]) - double(frameWeights[k]) * sum : D3{};
    for (int r = 0; r < 3; ++r) {
      D3 row = {};
      for (int c = 0; c < 3; ++c) {
        for (int i = 0; i < 3; ++i) {
          row[c] += coef[i] * proj[i][r][c];
        }
      }
      rows.push_back(row);
    }
  }
  if (hasFrame && rho > 0.0) {
    Span<Real3 const> const pos = MakeConstSpan(_positions);
    // Row r: β ε ‖A‖² times the gradient of (I - m mᵀ) U / |w| along e_r: Ū = β ρ (I - m mᵀ) e_r /
    // |w|, n̄_k = w_k Ū, and n_k = u_k / |u_k|  =>  ū_k = (I - n_k n_kᵀ) n̄_k / |u_k|, through the
    // incident triangles.
    for (size_t k = 0; k < vertices.size(); ++k) {
      int const vertex = vertices[k];
      double const wk = double(weights[k]);
      D3 const n = ToD(_normals[vertex]);
      double const nLen = double(_normalLengths[vertex]);
      if (!(nLen > 0.0) || wk == 0.0) {
        continue;
      }
      std::array<D3, 3> barU;
      for (int r = 0; r < 3; ++r) {
        D3 e = {};
        e[r] = 1.0;
        D3 const barN = (b * rho * wk / len) * (e - m[r] * m);
        barU[r] = (barN - Dot(n, barN) * n) / nLen;
      }
      for (int t = _incidentOffsets[vertex]; t < _incidentOffsets[vertex + 1]; ++t) {
        Int3 const& tri = _triangles[_incidentTriangles[t]];
        D3 const p0 = ToD(pos[tri[0]]);
        D3 const e1 = ToD(pos[tri[1]]) - p0;
        D3 const e2 = ToD(pos[tri[2]]) - p0;
        std::array<std::array<D3, 3>, 3> grads; // [corner][row]
        for (int r = 0; r < 3; ++r) {
          D3 const barE1 = Cross(e2, barU[r]);
          D3 const barE2 = Cross(barU[r], e1);
          grads[0][r] = -(barE1 + barE2);
          grads[1][r] = barE1;
          grads[2][r] = barE2;
        }
        for (int corner = 0; corner < 3; ++corner) {
          indices.push_back(tri[corner]);
          for (int r = 0; r < 3; ++r) {
            rows.push_back(grads[corner][r]);
          }
        }
      }
    }
  }
  // Merge duplicates, sorted by vertex.
  DynamicArray<int>& order = scratch.order;
  order.resize_noinit(indices.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(
      order.begin(), order.end(), [&](int x, int y) { return indices[x] < indices[y]; });
  DynamicArray<std::array<D3, 3>>& merged = scratch.merged;
  merged.clear();
  for (int const o : order) {
    if (outVertices.empty() || outVertices.back() != indices[o]) {
      outVertices.push_back(indices[o]);
      merged.push_back({});
    }
    for (int r = 0; r < 3; ++r) {
      merged.back()[r] += rows[3 * o + r];
    }
  }
  outJacs.resize_noinit(outVertices.size());
  size_t k = 0;
  for (size_t v = 0; v < outVertices.size(); ++v) {
    double alpha = 0.0;
    while (k < vertices.size() && vertices[k] < outVertices[v]) {
      ++k;
    }
    if (k < vertices.size() && vertices[k] == outVertices[v]) {
      alpha = double(alphas[k]);
    }
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        outJacs[v][r][c] = real((r == c ? alpha : 0.0) + merged[v][r][c]);
      }
    }
  }
}

bool RimlsMesh::EvaluateContactWithPointJacobians(
    Real3 const& x,
    Span<int const> candidates,
    RimlsParams const& params,
    Span<int const> pointVertices,
    Span<NdArray<real, 3, 3> const> pointJacs,
    real& outDistance,
    Real3& outGradX,
    DynamicArray<int>& outVertexIndices,
    DynamicArray<NdArray<real, 3, 3>>& outVertexJacs,
    Real3 const* slipNormal,
    bool twoSided) const {
  MOCHI_ASSERT(
      pointVertices.size() == pointJacs.size() && !pointVertices.empty(),
      "The material point needs vertices and their Jacobians.");
  MOCHI_ASSERT_VERBOSE(std::is_sorted(pointVertices.begin(), pointVertices.end()));
  outVertexIndices.clear();
  outVertexJacs.clear();
  EvaluateContactScratch& scratch = GetScratch<EvaluateContactScratch>();
  DynamicArray<int>& gradIndices = scratch.gradIndices;
  DynamicArray<Real3>& vertexGrads = scratch.vertexGrads;
  bool const found = EvaluateWithEdgeFade(
      x, candidates, params, twoSided, outDistance, outGradX, &gradIndices, &vertexGrads);
  D3 const g = ToD(outGradX);
  double const gNorm = Norm(g);
  if (!found || !(gNorm > 0.0)) {
    return false;
  }
  D3 const gHat = g / gNorm;
  D3 n = gHat;
  double invNDotG = 1.0 / gNorm;
  if (slipNormal) {
    D3 const given = ToD(*slipNormal);
    double const givenNorm = Norm(given);
    if (givenNorm > 0.0) {
      D3 const nHat = given / givenNorm;
      double const alignment = Dot(nHat, gHat);
      if (std::abs(alignment) >= 0.001) {
        n = nHat;
        invNDotG = 1.0 / (alignment * gNorm);
      }
    }
  }
  size_t a = 0;
  size_t b = 0;
  while (a < gradIndices.size() || b < pointVertices.size()) {
    bool const takeA = a < gradIndices.size() &&
        (b == pointVertices.size() || gradIndices[a] <= pointVertices[b]);
    bool const takeB = b < pointVertices.size() &&
        (a == gradIndices.size() || pointVertices[b] <= gradIndices[a]);
    D3 const row = takeA ? ToD(vertexGrads[a]) * invNDotG : D3{};
    NdArray<real, 3, 3> jac;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        double tangential = 0.0;
        if (takeB) {
          NdArray<real, 3, 3> const& k = pointJacs[b];
          for (int s = 0; s < 3; ++s) {
            tangential += ((r == s ? 1.0 : 0.0) - n[r] * g[s] * invNDotG) * double(k[s][c]);
          }
        }
        jac[r][c] = real(-n[r] * row[c] + tangential);
      }
    }
    outVertexIndices.push_back(takeA ? gradIndices[a] : pointVertices[b]);
    outVertexJacs.push_back(jac);
    a += takeA ? 1 : 0;
    b += takeB ? 1 : 0;
  }
  return true;
}

bool RimlsMesh::EvaluateImpl(
    Real3 const& x,
    Span<int const> candidates,
    RimlsParams const& params,
    real& outDistance,
    Real3& outGradX,
    DynamicArray<int>* outVertexIndices,
    DynamicArray<Real3>* outVertexGrads,
    DynamicArray<int>* outSupport,
    DynamicArray<real>* outSupportWeights) const {
  MOCHI_ASSERT(
      (outVertexIndices == nullptr) == (outVertexGrads == nullptr),
      "Request both vertex indices and gradients, or neither.");
  if (outVertexIndices) {
    outVertexIndices->clear();
    outVertexGrads->clear();
  }

  // Keep the candidates within the support, with a valid normal. The scratch is per thread, so
  // that concurrent evaluations don't share state.
  real const h2 = params.radius * params.radius;
  EvaluateImplScratch& scratch = GetScratch<EvaluateImplScratch>();
  DynamicArray<int>& supportIndices = scratch.supportIndices;
  DynamicArray<Real3>& centers = scratch.centers;
  DynamicArray<Real3>& normals = scratch.normals;
  supportIndices.clear();
  centers.clear();
  normals.clear();
  for (int const k : candidates) {
    MOCHI_ASSERT_VERBOSE(k >= 0 && k < NumVertices());
    if (_normalLengths[k] > 0_r && NormSqr(x - _positions[k]) < h2) {
      supportIndices.push_back(k);
      centers.push_back(_positions[k]);
      normals.push_back(_normals[k]);
    }
  }

  bool const wantVertexGrads = (outVertexIndices != nullptr);
  size_t const numPoints = supportIndices.size();
  DynamicArray<Real3>& gradCenters = scratch.gradCenters;
  DynamicArray<Real3>& gradNormals = scratch.gradNormals;
  DynamicArray<real>& weights = scratch.weights;
  gradCenters.resize_noinit(wantVertexGrads ? numPoints : 0);
  gradNormals.resize_noinit(wantVertexGrads ? numPoints : 0);
  weights.resize_noinit(outSupportWeights ? numPoints : 0);
  if (!EvaluateRimls(
          x,
          MakeConstSpan(centers),
          MakeConstSpan(normals),
          params,
          outDistance,
          outGradX,
          MakeSpan(gradCenters),
          MakeSpan(gradNormals),
          MakeSpan(weights))) {
    return false;
  }
  if (outSupportWeights) {
    outSupport->assign(supportIndices.begin(), supportIndices.end());
    outSupportWeights->assign(weights.begin(), weights.end());
  }
  if (!wantVertexGrads) {
    return true;
  }

  // Chain the gradients to the vertex positions, then merge duplicate vertices.
  DynamicArray<int>& indices = scratch.indices;
  DynamicArray<Real3>& grads = scratch.grads;
  indices.clear();
  grads.clear();
  Span<Real3 const> const pos = MakeConstSpan(_positions);
  for (size_t p = 0; p < numPoints; ++p) {
    int const k = supportIndices[p];
    indices.push_back(k);
    grads.push_back(gradCenters[p]);

    // n = u / |u|  =>  ū = (I - n nᵀ) n̄ / |u|
    D3 const n = ToD(_normals[k]);
    D3 const barN = ToD(gradNormals[p]);
    D3 const barU = (barN - Dot(n, barN) * n) / double(_normalLengths[k]);

    // u = Σ (p1 - p0) × (p2 - p0) over the incident triangles.
    for (int j = _incidentOffsets[k]; j < _incidentOffsets[k + 1]; ++j) {
      Int3 const& tri = _triangles[_incidentTriangles[j]];
      D3 const p0 = ToD(pos[tri[0]]);
      D3 const e1 = ToD(pos[tri[1]]) - p0;
      D3 const e2 = ToD(pos[tri[2]]) - p0;
      D3 const barE1 = Cross(e2, barU);
      D3 const barE2 = Cross(barU, e1);
      indices.push_back(tri[0]);
      grads.push_back(ToR(-(barE1 + barE2)));
      indices.push_back(tri[1]);
      grads.push_back(ToR(barE1));
      indices.push_back(tri[2]);
      grads.push_back(ToR(barE2));
    }
  }

  // Merge duplicates, sorted by vertex index.
  DynamicArray<int>& order = scratch.order;
  order.resize_noinit(indices.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) { return indices[a] < indices[b]; });
  for (int const o : order) {
    if (!outVertexIndices->empty() && outVertexIndices->back() == indices[o]) {
      outVertexGrads->back() += grads[o];
    } else {
      outVertexIndices->push_back(indices[o]);
      outVertexGrads->push_back(grads[o]);
    }
  }
  return true;
}

} // namespace mochi::rimls
