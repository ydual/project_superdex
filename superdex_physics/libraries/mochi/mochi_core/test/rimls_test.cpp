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

  real dContact = 0_r;
  Real3 gradContact;
  int anchor = -1;
  DynamicArray<int> indices;
  DynamicArray<NdArray<real, 3, 3>> jacs;
  ASSERT_TRUE(mesh.EvaluateContact(
      x,
      MakeConstSpan(candidates),
      params,
      dContact,
      gradContact,
      anchor,
      indices,
      jacs));
  EXPECT_EQ(d, dContact);
  ExpectNear3(grad, gradContact, 0_r, "grad");
  ASSERT_EQ(indices.size(), gradIndices.size());
  ASSERT_EQ(indices.size(), jacs.size());

  // -gᵀ M_j = ∂d/∂p_j, and Σ_j M_j = I.
  NdArray<real, 3, 3> sum = {};
  for (size_t i = 0; i < indices.size(); ++i) {
    EXPECT_EQ(indices[i], gradIndices[i]);
    Real3 gTM;
    for (int c = 0; c < 3; ++c) {
      gTM[c] = -(grad[0] * jacs[i][0][c] + grad[1] * jacs[i][1][c] + grad[2] * jacs[i][2][c]);
    }
    ExpectNear3(vertexGrads[i], gTM, 1e-4_r, "normal part");
    sum += jacs[i];
  }
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      EXPECT_NEAR(sum[r][c], r == c ? 1_r : 0_r, 1e-4_r);
    }
  }

  // The anchor is a vertex in the support that the contact depends on.
  ASSERT_GE(anchor, 0);
  EXPECT_LT(Norm(positions[anchor] - x), params.radius);
  EXPECT_TRUE(std::binary_search(indices.begin(), indices.end(), anchor));

  // Tangentially, only the anchor moves the material point.
  Real3 const gHat = Normalize(grad);
  Real3 const t = Normalize(Cross(gHat, Real3{1_r, 0_r, 0_r}));
  for (size_t i = 0; i < indices.size(); ++i) {
    Real3 tTM;
    for (int c = 0; c < 3; ++c) {
      tTM[c] = t[0] * jacs[i][0][c] + t[1] * jacs[i][1][c] + t[2] * jacs[i][2][c];
    }
    ExpectNear3(indices[i] == anchor ? t : Real3{}, tTM, 1e-4_r, "tangential part");
  }
}

// A fixed anchor, in or outside the support, only moves the tangential part of the Jacobians.
TEST(RimlsMesh, ContactJacobiansWithFixedAnchor) {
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
  int freeAnchor = -1;
  DynamicArray<int> freeIndices;
  DynamicArray<NdArray<real, 3, 3>> freeJacs;
  ASSERT_TRUE(mesh.EvaluateContact(
      x, MakeConstSpan(candidates), params, d, grad, freeAnchor, freeIndices, freeJacs));

  // Another vertex in the support, and the vertex farthest from x, outside it.
  int const inSupport = freeIndices[0] == freeAnchor ? freeIndices[1] : freeIndices[0];
  int outside = 0;
  for (int v = 0; v < numVertices; ++v) {
    if (Norm(positions[v] - x) > Norm(positions[outside] - x)) {
      outside = v;
    }
  }
  ASSERT_GT(Norm(positions[outside] - x), params.radius);

  Real3 const gHat = Normalize(grad);
  Real3 const t = Normalize(Cross(gHat, Real3{1_r, 0_r, 0_r}));
  for (int const fixed : {inSupport, outside}) {
    real dFixed = 0_r;
    Real3 gradFixed;
    int anchor = -1;
    DynamicArray<int> indices;
    DynamicArray<NdArray<real, 3, 3>> jacs;
    ASSERT_TRUE(mesh.EvaluateContact(
        x, MakeConstSpan(candidates), params, dFixed, gradFixed, anchor, indices, jacs, fixed));
    EXPECT_EQ(anchor, fixed);
    EXPECT_EQ(d, dFixed);
    EXPECT_TRUE(std::is_sorted(indices.begin(), indices.end()));
    EXPECT_EQ(indices.size(), freeIndices.size() + (fixed == outside ? 1 : 0));
    ASSERT_EQ(indices.size(), jacs.size());
    NdArray<real, 3, 3> sum = {};
    for (size_t i = 0; i < indices.size(); ++i) {
      // The normal part is unchanged: -gᵀ M_j is the same as without a fixed anchor.
      auto const free = std::lower_bound(freeIndices.begin(), freeIndices.end(), indices[i]);
      Real3 expectedGTM;
      if (free != freeIndices.end() && *free == indices[i]) {
        auto const& freeJac = freeJacs[free - freeIndices.begin()];
        for (int c = 0; c < 3; ++c) {
          expectedGTM[c] = -(grad[0] * freeJac[0][c] + grad[1] * freeJac[1][c] +
                             grad[2] * freeJac[2][c]);
        }
      }
      Real3 gTM, tTM;
      for (int c = 0; c < 3; ++c) {
        gTM[c] = -(grad[0] * jacs[i][0][c] + grad[1] * jacs[i][1][c] + grad[2] * jacs[i][2][c]);
        tTM[c] = t[0] * jacs[i][0][c] + t[1] * jacs[i][1][c] + t[2] * jacs[i][2][c];
      }
      ExpectNear3(expectedGTM, gTM, 1e-4_r, "normal part");
      // Tangentially, only the fixed anchor moves the material point.
      ExpectNear3(indices[i] == fixed ? t : Real3{}, tTM, 1e-4_r, "tangential part");
      sum += jacs[i];
    }
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(sum[r][c], r == c ? 1_r : 0_r, 1e-4_r);
      }
    }
  }
}
