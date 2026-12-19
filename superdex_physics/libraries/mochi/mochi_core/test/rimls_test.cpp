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
#include <mochi_core/utils/math_utils.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

#include <gtest/gtest.h>

using namespace mochi;
using namespace mochi::rimls;

namespace {

// Finite-difference step and tolerance, scaled to the precision of real.
constexpr real kEps = sizeof(real) == sizeof(float) ? 1e-3_r : 1e-6_r;
constexpr real kTol = sizeof(real) == sizeof(float) ? 2e-2_r : 1e-5_r;

void ExpectNear3(Real3 const& expected, Real3 const& actual, real tol, char const* what) {
  real const scale = std::max(1_r, Norm(expected));
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(expected[i], actual[i], tol * scale) << what << " component " << i;
  }
}

// Oriented points on a noisy, curved patch z = 0.2 sin(x) cos(y), with jittered
// normals.
void MakeNoisyPatch(DynamicArray<Real3>& centers, DynamicArray<Real3>& normals) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> jitter(-0.05f, 0.05f);
  for (int i = -4; i <= 4; ++i) {
    for (int j = -4; j <= 4; ++j) {
      real const x = 0.25_r * i + real(jitter(rng));
      real const y = 0.25_r * j + real(jitter(rng));
      real const z = 0.2_r * std::sin(x) * std::cos(y);
      centers.push_back(Real3{x, y, z});
      Real3 n = {
          -0.2_r * std::cos(x) * std::cos(y) + real(jitter(rng)),
          0.2_r * std::sin(x) * std::sin(y) + real(jitter(rng)),
          1_r};
      normals.push_back(Normalize(n));
    }
  }
}

// A triangulated grid in the z = 0 plane, lifted by a bump, with consistent +z
// orientation.
void MakeGridMesh(int n, real spacing, DynamicArray<Real3>& positions, DynamicArray<Int3>& tris) {
  for (int i = 0; i <= n; ++i) {
    for (int j = 0; j <= n; ++j) {
      real const x = spacing * (i - n / 2_r);
      real const y = spacing * (j - n / 2_r);
      positions.push_back(Real3{x, y, 0.1_r * std::exp(-(x * x + y * y))});
    }
  }
  auto id = [n](int i, int j) { return i * (n + 1) + j; };
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      tris.push_back(Int3{id(i, j), id(i + 1, j), id(i + 1, j + 1)});
      tris.push_back(Int3{id(i, j), id(i + 1, j + 1), id(i, j + 1)});
    }
  }
}

DynamicArray<int> AllIndices(int n) {
  DynamicArray<int> indices(n);
  std::iota(indices.begin(), indices.end(), 0);
  return indices;
}

} // namespace

TEST(Rimls, PlaneDistanceIsExact) {
  DynamicArray<Real3> centers;
  DynamicArray<Real3> normals;
  for (int i = -3; i <= 3; ++i) {
    for (int j = -3; j <= 3; ++j) {
      centers.push_back(Real3{0.3_r * i, 0.3_r * j, 0_r});
      normals.push_back(Real3{0_r, 0_r, 1_r});
    }
  }
  RimlsParams const params{.radius = 0.8_r};
  for (real z : {-0.2_r, -0.05_r, 0_r, 0.1_r, 0.3_r}) {
    real d = 0_r;
    Real3 grad;
    ASSERT_TRUE(EvaluateRimls(
        Real3{0.1_r, -0.2_r, z},
        MakeConstSpan(centers),
        MakeConstSpan(normals),
        params,
        d,
        grad));
    EXPECT_NEAR(d, z, 1e-5_r);
    ExpectNear3(Real3{0_r, 0_r, 1_r}, grad, 1e-4_r, "grad");
  }
}

TEST(Rimls, SphereDistanceIsApproximatelyRadial) {
  // Fibonacci sphere of radius 1 with outward normals.
  DynamicArray<Real3> centers;
  DynamicArray<Real3> normals;
  int const n = 1000;
  real const golden = real(M_PI) * (3_r - std::sqrt(5_r));
  for (int i = 0; i < n; ++i) {
    real const y = 1_r - 2_r * (i + 0.5_r) / n;
    real const r = std::sqrt(1_r - y * y);
    Real3 const p = {r * std::cos(golden * i), y, r * std::sin(golden * i)};
    centers.push_back(p);
    normals.push_back(p);
  }
  // Tangent planes of a convex surface lie outside it, so the distance is
  // biased inwards, more so for a larger support radius; the radius is kept
  // small against the sphere's.
  RimlsParams const params{.radius = 0.3_r};
  for (real radius : {0.95_r, 1_r, 1.05_r}) {
    Real3 const x = radius * Normalize(Real3{0.3_r, 0.5_r, -0.8_r});
    real d = 0_r;
    Real3 grad;
    ASSERT_TRUE(EvaluateRimls(x, MakeConstSpan(centers), MakeConstSpan(normals), params, d, grad));
    EXPECT_NEAR(d, radius - 1_r, 1e-2_r);
    EXPECT_GT(Dot(Normalize(grad), Normalize(x)), 0.99_r);
  }
}

TEST(Rimls, NoPointInSupportReturnsFalse) {
  DynamicArray<Real3> centers = {Real3{0_r, 0_r, 0_r}};
  DynamicArray<Real3> normals = {Real3{0_r, 0_r, 1_r}};
  real d = 1_r;
  Real3 grad = {1_r, 1_r, 1_r};
  EXPECT_FALSE(EvaluateRimls(
      Real3{0_r, 0_r, 2_r},
      MakeConstSpan(centers),
      MakeConstSpan(normals),
      RimlsParams{.radius = 1_r},
      d,
      grad));
  EXPECT_EQ(d, 0_r);
  ExpectNear3(Real3{}, grad, 0_r, "grad");
}

TEST(Rimls, GradientsMatchFiniteDifferences) {
  DynamicArray<Real3> centers;
  DynamicArray<Real3> normals;
  MakeNoisyPatch(centers, normals);
  RimlsParams const params{.radius = 0.6_r, .sigmaR = 0.3_r, .sigmaN = 0.5_r};
  Real3 const x = {0.1_r, -0.15_r, 0.07_r};

  auto eval = [&](Real3 const& xq) {
    real d = 0_r;
    Real3 grad;
    EXPECT_TRUE(EvaluateRimls(xq, MakeConstSpan(centers), MakeConstSpan(normals), params, d, grad));
    return d;
  };

  real d = 0_r;
  Real3 gradX;
  DynamicArray<Real3> gradC(centers.size());
  DynamicArray<Real3> gradN(centers.size());
  ASSERT_TRUE(EvaluateRimls(
      x,
      MakeConstSpan(centers),
      MakeConstSpan(normals),
      params,
      d,
      gradX,
      MakeSpan(gradC),
      MakeSpan(gradN)));

  // ∂d/∂x
  Real3 fdX;
  for (int i = 0; i < 3; ++i) {
    Real3 xp = x;
    Real3 xm = x;
    xp[i] += kEps;
    xm[i] -= kEps;
    fdX[i] = (eval(xp) - eval(xm)) / (2_r * kEps);
  }
  ExpectNear3(fdX, gradX, kTol, "gradX");

  // ∂d/∂c and ∂d/∂n, for every point.
  int numActive = 0;
  for (size_t k = 0; k < centers.size(); ++k) {
    Real3 fdC;
    Real3 fdN;
    for (int i = 0; i < 3; ++i) {
      Real3 const c = centers[k];
      centers[k][i] = c[i] + kEps;
      real const dcp = eval(x);
      centers[k][i] = c[i] - kEps;
      real const dcm = eval(x);
      centers[k] = c;
      fdC[i] = (dcp - dcm) / (2_r * kEps);

      Real3 const n = normals[k];
      normals[k][i] = n[i] + kEps;
      real const dnp = eval(x);
      normals[k][i] = n[i] - kEps;
      real const dnm = eval(x);
      normals[k] = n;
      fdN[i] = (dnp - dnm) / (2_r * kEps);
    }
    ExpectNear3(fdC, gradC[k], kTol, "gradC");
    ExpectNear3(fdN, gradN[k], kTol, "gradN");
    numActive += (NormSqr(gradC[k]) > 0_r);
  }
  EXPECT_GT(numActive, 5); // The test exercises several points in the support.
}

TEST(RimlsMesh, VertexNormalsFollowOrientation) {
  DynamicArray<Real3> positions;
  DynamicArray<Int3> tris;
  MakeGridMesh(6, 0.2_r, positions, tris);
  RimlsMesh mesh(static_cast<int>(positions.size()), MakeConstSpan(tris));
  mesh.UpdatePositions(MakeConstSpan(positions));
  for (Real3 const& n : mesh.Normals()) {
    EXPECT_NEAR(Norm(n), 1_r, 1e-5_r);
    EXPECT_GT(n[2], 0.5_r); // Boundary vertices included.
  }
}

// Moving one vertex with SetPosition updates the normals as UpdatePositions does.
TEST(RimlsMesh, SetPositionMatchesUpdatePositions) {
  DynamicArray<Real3> positions;
  DynamicArray<Int3> tris;
  MakeGridMesh(6, 0.2_r, positions, tris);
  int const numVertices = static_cast<int>(positions.size());
  RimlsMesh mesh(numVertices, MakeConstSpan(tris));
  mesh.UpdatePositions(MakeConstSpan(positions));
  for (int const vertex : {0, 10, 24}) {
    positions[vertex] += Real3{0.03_r, -0.02_r, 0.05_r};
    mesh.SetPosition(vertex, positions[vertex]);
  }
  RimlsMesh expected(numVertices, MakeConstSpan(tris));
  expected.UpdatePositions(MakeConstSpan(positions));
  for (int i = 0; i < numVertices; ++i) {
    EXPECT_EQ(mesh.Positions()[i], expected.Positions()[i]) << "vertex " << i;
    // Up to rounding: the compiler may contract the two loops differently.
    EXPECT_LT(Norm(mesh.Normals()[i] - expected.Normals()[i]), 1e-5_r) << "vertex " << i;
  }
}

TEST(RimlsMesh, VertexGradientsMatchFiniteDifferences) {
  DynamicArray<Real3> positions;
  DynamicArray<Int3> tris;
  MakeGridMesh(8, 0.15_r, positions, tris);
  int const numVertices = static_cast<int>(positions.size());
  RimlsMesh mesh(numVertices, MakeConstSpan(tris));
  mesh.UpdatePositions(MakeConstSpan(positions));
  DynamicArray<int> const candidates = AllIndices(numVertices);
  RimlsParams const params{.radius = 0.4_r, .sigmaR = 0.3_r, .sigmaN = 0.5_r};
  Real3 const x = {0.05_r, 0.12_r, 0.14_r};

  real d = 0_r;
  Real3 gradX;
  DynamicArray<int> vertexIndices;
  DynamicArray<Real3> vertexGrads;
  ASSERT_TRUE(
      mesh.Evaluate(x, MakeConstSpan(candidates), params, d, gradX, &vertexIndices, &vertexGrads));
  ASSERT_EQ(vertexIndices.size(), vertexGrads.size());
  EXPECT_TRUE(std::is_sorted(vertexIndices.begin(), vertexIndices.end()));
  EXPECT_TRUE(
      std::adjacent_find(vertexIndices.begin(), vertexIndices.end()) == vertexIndices.end());

  // Dense analytic gradient, zero for vertices the distance doesn't depend on.
  DynamicArray<Real3> dense(numVertices, Real3{});
  for (size_t i = 0; i < vertexIndices.size(); ++i) {
    dense[vertexIndices[i]] = vertexGrads[i];
  }

  auto evalAt = [&]() {
    mesh.UpdatePositions(MakeConstSpan(positions));
    real dq = 0_r;
    Real3 gq;
    EXPECT_TRUE(mesh.Evaluate(x, MakeConstSpan(candidates), params, dq, gq));
    return dq;
  };

  for (int v = 0; v < numVertices; ++v) {
    Real3 fd;
    for (int i = 0; i < 3; ++i) {
      Real3 const p = positions[v];
      positions[v][i] = p[i] + kEps;
      real const dp = evalAt();
      positions[v][i] = p[i] - kEps;
      real const dm = evalAt();
      positions[v] = p;
      fd[i] = (dp - dm) / (2_r * kEps);
    }
    ExpectNear3(fd, dense[v], kTol, "vertex grad");
  }
  mesh.UpdatePositions(MakeConstSpan(positions));

  // Translating the whole mesh with x is a symmetry: the gradients sum to zero.
  Real3 sum = gradX;
  for (Real3 const& g : vertexGrads) {
    sum += g;
  }
  ExpectNear3(Real3{}, sum, 1e-4_r, "translation invariance");
}

TEST(RimlsMesh, CandidatesOutsideSupportAreIgnored) {
  DynamicArray<Real3> positions;
  DynamicArray<Int3> tris;
  MakeGridMesh(4, 0.2_r, positions, tris);
  RimlsMesh mesh(static_cast<int>(positions.size()), MakeConstSpan(tris));
  mesh.UpdatePositions(MakeConstSpan(positions));
  DynamicArray<int> const candidates = AllIndices(mesh.NumVertices());
  real d = 0_r;
  Real3 grad;
  EXPECT_FALSE(mesh.Evaluate(
      Real3{0_r, 0_r, 5_r},
      MakeConstSpan(candidates),
      RimlsParams{.radius = 0.3_r},
      d,
      grad));
}

// Material-point weights at x: a partition of unity over the support, smooth in x.
TEST(RimlsMesh, MaterialPointWeights) {
  DynamicArray<Real3> positions;
  DynamicArray<Int3> tris;
  MakeGridMesh(8, 0.15_r, positions, tris);
  int const numVertices = static_cast<int>(positions.size());
  RimlsMesh mesh(numVertices, MakeConstSpan(tris));
  mesh.UpdatePositions(MakeConstSpan(positions));
  DynamicArray<int> const candidates = AllIndices(numVertices);
  RimlsParams const params{.radius = 0.4_r, .sigmaR = 0.3_r, .sigmaN = 0.5_r};
  Real3 const x = {0.05_r, 0.12_r, 0.14_r};

  DynamicArray<int> vertices;
  DynamicArray<real> weights;
  ASSERT_TRUE(mesh.MaterialPoint(x, MakeConstSpan(candidates), params, vertices, weights));
  ASSERT_EQ(vertices.size(), weights.size());
  ASSERT_GT(vertices.size(), 1u);
  EXPECT_TRUE(std::is_sorted(vertices.begin(), vertices.end()));
  real sum = 0_r;
  for (size_t i = 0; i < vertices.size(); ++i) {
    EXPECT_GT(weights[i], 0_r);
    EXPECT_LT(Norm(positions[vertices[i]] - x), params.radius);
    sum += weights[i];
  }
  EXPECT_NEAR(sum, 1_r, 10 * kTol);

  // The point Σ w_j p_j moves continuously with x.
  auto point = [&](Real3 const& y) {
    DynamicArray<int> v;
    DynamicArray<real> w;
    EXPECT_TRUE(mesh.MaterialPoint(y, MakeConstSpan(candidates), params, v, w));
    Real3 q = {};
    for (size_t i = 0; i < v.size(); ++i) {
      q += w[i] * positions[v[i]];
    }
    return q;
  };
  Real3 const step = {kEps, 0.5_r * kEps, 0_r};
  ExpectNear3(point(x), point(x + step), 100 * kEps, "material point");

  EXPECT_FALSE(mesh.MaterialPoint(
      Real3{0_r, 0_r, 10_r}, MakeConstSpan(candidates), params, vertices, weights));
}

TEST(RimlsMesh, ContactJacobiansReproduceDistanceGradient) {
  DynamicArray<Real3> positions;
  DynamicArray<Int3> tris;
  MakeGridMesh(8, 0.15_r, positions, tris);
  int const numVertices = static_cast<int>(positions.size());
  RimlsMesh mesh(numVertices, MakeConstSpan(tris));
  mesh.UpdatePositions(MakeConstSpan(positions));
  DynamicArray<int> const candidates = AllIndices(numVertices);
  RimlsParams const params{.radius = 0.4_r, .sigmaR = 0.3_r, .sigmaN = 0.5_r};
  Real3 const x = {0.05_r, 0.12_r, 0.14_r};

  real d = 0_r;
  Real3 grad;
  DynamicArray<int> gradIndices;
  DynamicArray<Real3> vertexGrads;
  ASSERT_TRUE(
      mesh.Evaluate(x, MakeConstSpan(candidates), params, d, grad, &gradIndices, &vertexGrads));

  // Material points: the weights at a nearby point, in the support, and one with a vertex outside
  // the support.
  DynamicArray<int> nearVertices;
  DynamicArray<real> nearWeights;
  ASSERT_TRUE(mesh.MaterialPoint(
      x + Real3{0.03_r, -0.02_r, 0_r}, MakeConstSpan(candidates), params, nearVertices, nearWeights));
  int outside = 0;
  for (int v = 0; v < numVertices; ++v) {
    if (Norm(positions[v] - x) > Norm(positions[outside] - x)) {
      outside = v;
    }
  }
  ASSERT_GT(Norm(positions[outside] - x), params.radius);
  int const inside = gradIndices[gradIndices.size() / 2];
  DynamicArray<int> twoVertices = {std::min(inside, outside), std::max(inside, outside)};
  DynamicArray<real> twoWeights = {0.25_r, 0.75_r};

  // Normals of the slip: none (ĝ), one tilted from ĝ, and one nearly perpendicular to it, which
  // falls back to ĝ below 1e-3. The tangent t is perpendicular to the normal in effect.
  Real3 const gHat = Normalize(grad);
  Real3 const side = Normalize(Cross(gHat, Real3{1_r, 0_r, 0_r}));
  Real3 const tilted = -0.8_r * gHat + 0.6_r * side;
  Real3 const nearlyPerpendicular = 1e-4_r * gHat + side;
  struct SlipCase {
    Real3 const* slipNormal;
    Real3 normal;
  };
  for (auto const& [slipNormal, normal] :
       {SlipCase{nullptr, gHat},
        SlipCase{&tilted, Normalize(tilted)},
        SlipCase{&nearlyPerpendicular, gHat}}) {
    Real3 const t = Normalize(Cross(normal, Real3{0_r, 0.3_r, 1_r}));
    for (auto const& [pointVertices, pointWeights] :
         {std::pair{&nearVertices, &nearWeights}, std::pair{&twoVertices, &twoWeights}}) {
      real dContact = 0_r;
      Real3 gradContact;
      DynamicArray<int> indices;
      DynamicArray<NdArray<real, 3, 3>> jacs;
      ASSERT_TRUE(mesh.EvaluateContact(
          x,
          MakeConstSpan(candidates),
          params,
          MakeConstSpan(*pointVertices),
          MakeConstSpan(*pointWeights),
          dContact,
          gradContact,
          indices,
          jacs,
          slipNormal));
      EXPECT_EQ(d, dContact);
      ExpectNear3(grad, gradContact, 0_r, "grad");
      ASSERT_EQ(indices.size(), jacs.size());
      EXPECT_TRUE(std::is_sorted(indices.begin(), indices.end()));
      EXPECT_TRUE(std::adjacent_find(indices.begin(), indices.end()) == indices.end());

      // -gᵀ M_j = ∂d/∂p_j, tᵀ M_j = w_j t for a tangent t ⊥ n, and Σ_j M_j = I.
      NdArray<real, 3, 3> sum = {};
      for (size_t i = 0; i < indices.size(); ++i) {
        auto const inGrad = std::lower_bound(gradIndices.begin(), gradIndices.end(), indices[i]);
        bool const hasGrad = inGrad != gradIndices.end() && *inGrad == indices[i];
        auto const inPoint =
            std::lower_bound(pointVertices->begin(), pointVertices->end(), indices[i]);
        bool const hasWeight = inPoint != pointVertices->end() && *inPoint == indices[i];
        EXPECT_TRUE(hasGrad || hasWeight);
        Real3 gTM, tTM;
        for (int c = 0; c < 3; ++c) {
          gTM[c] = -(grad[0] * jacs[i][0][c] + grad[1] * jacs[i][1][c] + grad[2] * jacs[i][2][c]);
          tTM[c] = t[0] * jacs[i][0][c] + t[1] * jacs[i][1][c] + t[2] * jacs[i][2][c];
        }
        ExpectNear3(
            hasGrad ? vertexGrads[inGrad - gradIndices.begin()] : Real3{}, gTM, 1e-4_r, "normal");
        real const w = hasWeight ? (*pointWeights)[inPoint - pointVertices->begin()] : 0_r;
        ExpectNear3(w * t, tTM, 1e-4_r, "tangential");
        sum += jacs[i];
      }
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          EXPECT_NEAR(sum[r][c], r == c ? 1_r : 0_r, 1e-4_r);
        }
      }
    }
  }
}

// Past the edge of an open surface, where the support weakens, the distance is lifted smoothly,
// and its gradients are exact.
TEST(RimlsMesh, EdgeFadeLiftsDistancePastEdge) {
  DynamicArray<Real3> positions;
  DynamicArray<Int3> tris;
  MakeGridMesh(8, 0.15_r, positions, tris);
  int const numVertices = static_cast<int>(positions.size());
  RimlsMesh mesh(numVertices, MakeConstSpan(tris));
  mesh.UpdatePositions(MakeConstSpan(positions));
  DynamicArray<int> const candidates = AllIndices(numVertices);
  RimlsParams const params{
      .radius = 0.4_r, .sigmaR = 0.3_r, .sigmaN = 0.5_r, .edgeFadeBegin = 0.7_r, .edgeFadeEnd = 0.9_r};
  RimlsParams noFade = params;
  noFade.edgeFadeEnd = 0_r;

  // Over the surface, the support is strong: no lift.
  for (Real3 const& x : {Real3{0.05_r, 0.12_r, 0.14_r}, Real3{0.62_r, 0.07_r, -0.02_r}}) {
    real d = 0_r;
    real dFaded = 0_r;
    real lift = 1_r;
    Real3 grad;
    Real3 gradFaded;
    ASSERT_TRUE(mesh.Evaluate(x, MakeConstSpan(candidates), params, d, grad));
    for (bool const twoSided : {false, true}) {
      ASSERT_TRUE(mesh.EvaluateWithEdgeFade(
          x, MakeConstSpan(candidates), params, twoSided, dFaded, gradFaded, nullptr, nullptr, &lift));
      EXPECT_EQ(lift, 0_r);
      EXPECT_EQ(d, dFaded);
      ExpectNear3(grad, gradFaded, 0_r, "grad");
    }
  }

  // Past the edge at x = 0.6, within the fade, on both sides of the extended surface.
  for (Real3 const& x : {Real3{0.92_r, 0.07_r, 0.03_r}, Real3{0.92_r, 0.07_r, -0.03_r}}) {
    for (bool const twoSided : {false, true}) {
      real d = 0_r;
      real dFaded = 0_r;
      real lift = 0_r;
      Real3 grad;
      Real3 gradFaded;
      DynamicArray<int> indices;
      DynamicArray<Real3> vertexGrads;
      ASSERT_TRUE(mesh.Evaluate(x, MakeConstSpan(candidates), noFade, d, grad));
      ASSERT_TRUE(mesh.EvaluateWithEdgeFade(
          x,
          MakeConstSpan(candidates),
          params,
          twoSided,
          dFaded,
          gradFaded,
          &indices,
          &vertexGrads,
          &lift));
      ASSERT_GT(lift, 0_r);
      ASSERT_LT(lift, 0.05_r * params.radius);
      real const side = (twoSided && d < 0_r) ? -1_r : 1_r;
      EXPECT_NEAR(dFaded, d + side * lift, 1e-12_r);

      auto fadedDistance = [&](RimlsMesh const& m, Real3 const& y) {
        real value = 0_r;
        Real3 g;
        EXPECT_TRUE(
            m.EvaluateWithEdgeFade(y, MakeConstSpan(candidates), params, twoSided, value, g));
        return value;
      };
      Real3 fdX;
      for (int c = 0; c < 3; ++c) {
        Real3 delta = {};
        delta[c] = kEps;
        fdX[c] = (fadedDistance(mesh, x + delta) - fadedDistance(mesh, x - delta)) / (2 * kEps);
      }
      ExpectNear3(fdX, gradFaded, kTol, "faded grad x");
      // The vertices of the support, which the lift depends on too.
      RimlsMesh moved = mesh;
      for (size_t i = 0; i < indices.size(); ++i) {
        int const v = indices[i];
        Real3 fdV;
        for (int c = 0; c < 3; ++c) {
          Real3 p = positions[v];
          p[c] += kEps;
          moved.SetPosition(v, p);
          real const plus = fadedDistance(moved, x);
          p[c] -= 2 * kEps;
          moved.SetPosition(v, p);
          real const minus = fadedDistance(moved, x);
          moved.SetPosition(v, positions[v]);
          fdV[c] = (plus - minus) / (2 * kEps);
        }
        ExpectNear3(fdV, vertexGrads[i], kTol, "faded grad vertex");
      }

      // The contact fields take the lifted distance.
      DynamicArray<int> pointVertices;
      DynamicArray<real> pointWeights;
      ASSERT_TRUE(
          mesh.MaterialPoint(x, MakeConstSpan(candidates), params, pointVertices, pointWeights));
      real dContact = 0_r;
      Real3 gradContact;
      DynamicArray<int> contactIndices;
      DynamicArray<NdArray<real, 3, 3>> jacs;
      ASSERT_TRUE(mesh.EvaluateContact(
          x,
          MakeConstSpan(candidates),
          params,
          MakeConstSpan(pointVertices),
          MakeConstSpan(pointWeights),
          dContact,
          gradContact,
          contactIndices,
          jacs,
          nullptr,
          twoSided));
      EXPECT_EQ(dFaded, dContact);
      ExpectNear3(gradFaded, gradContact, 0_r, "contact grad");
    }
  }

  // The lift grows away from the edge.
  real liftNear = 0_r;
  real liftFar = 0_r;
  real d = 0_r;
  Real3 grad;
  ASSERT_TRUE(mesh.EvaluateWithEdgeFade(
      Real3{0.9_r, 0.07_r, 0.03_r}, MakeConstSpan(candidates), params, true, d, grad, nullptr,
      nullptr, &liftNear));
  ASSERT_TRUE(mesh.EvaluateWithEdgeFade(
      Real3{0.94_r, 0.07_r, 0.03_r}, MakeConstSpan(candidates), params, true, d, grad, nullptr,
      nullptr, &liftFar));
  EXPECT_LT(liftNear, liftFar);
}
