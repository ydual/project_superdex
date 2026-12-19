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

// Deformable-deformable contact example scenes: cloth draped over a soft ball (with and without
// point-based cloth self-contact), a ball on a trampoline, soft balls dropped in a soft box, soft
// blocks stacked on a slope, a soft C closing on itself, and a ribbon piling into folds. Each is a
// test case of the DeformableContact suite; its parameters are environment variables, listed with
// their defaults in examples/README.md. Every run prints per-step lines and a SUMMARY line, and
// records replay frames to REC_DIR when it is set.

#include "mochi_differentiable_deformable_test_utils.h"
#include "replay_recorder.h"

#include <mochi_physics/mochi_physics_experimental.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <map>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#if MOCHI_USE_DOUBLE_PRECISION
using namespace mochi;
using namespace mochi::experimental;
namespace rec = mochi::examples::rec;

namespace {
// The value of environment variable k, or d when it is not set.
double Env(char const* k, double d) { return std::getenv(k) ? std::atof(std::getenv(k)) : d; }

struct TetMesh {
  std::vector<Real3> x;
  std::vector<Int4> t;
};

// Keeps the cells of a uniform grid (5 tets each, in i, j, k order) for which keep(i, j, k) holds,
// and compacts the nodes.
TetMesh Voxels(Int3 n, Real3 size, std::function<bool(int, int, int)> keep) {
  auto&& [x, t] = UniformCubeTetMeshData(n, size);
  TetMesh m;
  std::vector<int> map(x.size(), -1);
  for (size_t e = 0; e < t.size(); ++e) {
    int const c = int(e / 5);
    int const i = c % n[0], j = (c / n[0]) % n[1], k = c / (n[0] * n[1]);
    if (!keep(i, j, k)) continue;
    Int4 q;
    for (int a = 0; a < 4; ++a) {
      int& v = map[t[e][a]];
      if (v < 0) {
        v = int(m.x.size());
        m.x.push_back(x[t[e][a]]);
      }
      q[a] = v;
    }
    m.t.push_back(q);
  }
  return m;
}

// A ball of radius r centred at the origin: a cube grid mapped onto the ball.
TetMesh Ball(int n, real r) {
  auto&& [x, t] = UniformCubeTetMeshData(Int3{n, n, n}, Real3{2 * r, 2 * r, 2 * r});
  TetMesh m;
  for (Real3 p : x) {
    p -= Real3{r, r, r};
    real const inf = std::max({std::abs(p[0]), std::abs(p[1]), std::abs(p[2])});
    real const l2 = Norm(p);
    m.x.push_back(l2 > 0 ? p * (inf / l2) : p);
  }
  m.t = t;
  return m;
}

class DeformableContact : public test::MochiSceneTestBase {
 public:
  DeformableContact() { _numWorkerThreads = int(Env("THREADS", 8)); }
  void SetUp() override {
    test::MochiSceneTestBase::SetUp();
    test::SetSceneIntegrationMethod(_scene, IntegrationMethod::BackwardEuler);
    auto sp = _scene->GetSolverParams();
    sp.nonLinearSolver.maxIter = int(Env("NLMAXIT", 100));
    sp.nonLinearSolver.absTol = real(Env("ABSTOL", 1e-6));
    // EXACTFRIC: the exact Hessian of the friction saturation instead of the fitted quadratic one,
    // which is the library's default. The projection of the Hessian to PSD stays on.
    if (std::getenv("EXACTFRIC")) {
      sp.experimentalEval.fittedSaturationHessian.contactFriction = false;
    }
    _scene->SetSolverParams(sp, test::ExpectOK{});
  }
  std::vector<Actor*> _actors;
  std::vector<bool> _soft;
  Actor* _ground = nullptr;

  void Ground() {
    RigidActorParams g;
    g.name = "Ground";
    g.shape = _mochiContext->CreatePlaneShape(Real3{0_r, 1_r, 0_r}, 0_r, test::ExpectOK{});
    g.isStatic = true;
    g.colliderType = ColliderType::Plane;
    _ground = _scene->CreateRigidActor(g, test::ExpectOK{});
  }

  Actor* Soft(TetMesh const& m, Real3 at, real E, real mu, real imlsRadius, char const* name,
              real density = 1000_r) {
    SoftActorParams p;
    p.name = name;
    p.shape = _mochiContext->CreateTetMeshShape(
        Flatten(MakeConstSpan(m.x)), Flatten(MakeConstSpan(m.t)), test::ExpectOK{});
    p.material.density = density;
    p.material.type = SoftMaterialType::NeoHookean;
    p.material.neoHookean.poissonRatio = 0.3_r;
    p.material.neoHookean.youngsModulus = E;
    p.contact.coulombFrictionCoefficient = mu;
    p.contact.preferElastoPlasticFriction = std::getenv("VELFRIC") == nullptr;
    if (std::getenv("PEN")) p.contact.penaltyCoefficient = real(Env("PEN", 1e9));
    p.worldFromLocal.SetTranslation(at);
    ExperimentalSoftActorParams ex;
    ex.colliderType = ColliderType::Sdf;
    Actor* a = CreateSoftActor(_scene, p, ex, test::ExpectOK{});
    ImlsColliderParams ip{.radius = imlsRadius};
    EnableImlsCollider(a, ip, test::ExpectOK{});
    a->RegisterQuery(QueryType::ElementsDeformationGradient, test::ExpectOK{});
    a->RegisterQueryAndCompute(QueryType::NodePositions, test::ExpectOK{});
    a->RegisterQuery(QueryType::ContactPoints, test::ExpectOK{});
    _actors.push_back(a);
    _soft.push_back(true);
    return a;
  }

  Actor* Shell(int n, real size, Real3 at, real E, real thickness, real density, real mu,
               bool selfContact, char const* name) {
    auto&& [c, t] = UniformSquareTriangularMeshData(Int2{n, n}, Real2{size, size}, /*axis*/ 1);
    return ShellMesh(c, t, size / n, at, E, thickness, density, mu, selfContact, name);
  }

  // Rest positions and triangles of the shells, for the layer-gap check.
  struct ShellRest { Actor* a; std::vector<Real3> x; std::vector<Int3> t; real thickness; };
  std::vector<ShellRest> _shellRest;
  // Optional extra gap check of a scene, evaluated with the layer gaps.
  std::function<double()> _extraGap;

  template <class C, class T>
  Actor* ShellMesh(C& c, T& t, real edge, Real3 at, real E, real thickness, real density, real mu,
                   bool selfContact, char const* name) {
    ShellActorParams p;
    p.name = name;
    p.shape = _mochiContext->CreateTriMeshShape(
        Flatten(MakeSpan(c)), Flatten(MakeSpan(t)), test::ExpectOK{});
    p.material = ShellMaterialParamsFrom3dIsotropic(E, 0.3_r, density, thickness, test::ExpectOK{});
    p.pointCloudCollider.radius = real(Env("SHELLR", 0.3)) * edge;
    p.pointCloudCollider.selfContact = std::getenv("PCSELF") != nullptr;
    if (std::getenv("PCEXCL")) p.pointCloudCollider.selfContactExclusionRatio = real(Env("PCEXCL", 1.5));
    p.contact.penaltyCoefficient = real(Env("SHELLPEN", 1e7));
    p.contact.coulombFrictionCoefficient = mu;
    p.contact.preferElastoPlasticFriction = std::getenv("VELFRIC") == nullptr;
    p.worldFromLocal.SetTranslation(at);
    Actor* a = CreateShellActor(_scene, p, test::ExpectOK{});
    {
      ShellRest r{a, {}, {}, p.pointCloudCollider.radius};
      for (auto const& q : c) r.x.push_back(q);
      for (auto const& q : t) r.t.push_back(Int3{q[0], q[1], q[2]});
      _shellRest.push_back(r);
    }
    ImlsColliderParams ip{.radius = real(Env("CLOTHH", 2.5)) * edge, .selfContact = selfContact};
    ip.selfContactExclusionRadius = real(Env("SELFEXCL", 0));
    if (!std::getenv("NOCLOTHIMLS")) EnableImlsCollider(a, ip, test::ExpectOK{});
    a->RegisterQuery(QueryType::ContactPoints, test::ExpectOK{});
    a->RegisterQueryAndCompute(QueryType::NodePositions, test::ExpectOK{});
    _actors.push_back(a);
    _soft.push_back(false);
    return a;
  }

  static Real3 ClosestOnTriangle(Real3 const& p, Real3 const& a, Real3 const& b, Real3 const& c) {
    Real3 const ab = b - a, ac = c - a, ap = p - a;
    real const d1 = Dot(ab, ap), d2 = Dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return a;
    Real3 const bp = p - b;
    real const d3 = Dot(ab, bp), d4 = Dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return b;
    real const vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + (d1 / (d1 - d3)) * ab;
    Real3 const cp = p - c;
    real const d5 = Dot(ab, cp), d6 = Dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return c;
    real const vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + (d2 / (d2 - d6)) * ac;
    real const va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b);
    real const den = 1 / (va + vb + vc);
    return a + ab * (vb * den) + ac * (vc * den);
  }
  // Smallest distance from a node of a shell to a triangle of it whose vertices are all farther
  // than GAPREST from the node at rest: the gap between layers of the shell lying on each other.
  double MinLayerGap(ShellRest const& r) {
    real const rest = real(Env("GAPREST", 0.1));
    auto const x = test::GetWorldNodePositions(*r.a, 3);
    double best = 1e9;
    for (size_t i = 0; i < x.size(); ++i)
      for (Int3 const& tri : r.t) {
        bool far = true;
        for (int k = 0; k < 3; ++k) far = far && NormSqr(r.x[tri[k]] - r.x[i]) > rest * rest;
        if (!far) continue;
        Real3 const q = ClosestOnTriangle(x[i], x[tri[0]], x[tri[1]], x[tri[2]]);
        best = std::min(best, double(Norm(x[i] - q)));
      }
    return best;
  }

  // Steps and records; prints per-step and summary statistics.
  void Run(std::string const& name, int steps, real dt, int recEvery) {
    std::vector<rec::RecordedActor> ra;
    for (Actor* a : _actors) ra.push_back({a, false});
    rec::Open(name, ra);
    rec::Frame();
    int nodes = 0, elems = 0;
    for (Actor* a : _actors) {
      auto m = a->GetMesh();
      nodes += int(m.coordinates.size() / 3);
      elems += int(m.connectivity.size() / m.nodesPerElement);
    }
    long newton = 0;
    int maxNewton = 0, notConverged = 0, maxContacts = 0, maxGround = 0;
    int const cap = _scene->GetSolverParams().nonLinearSolver.maxIter;
    double minDet = 1e30, total = 0, maxStep = 0, minGap = 1e9;
    int lowGapFrames = 0, maxSelf = 0;
    double const minGapLow = Env("GAPLOW", 0.0);
    for (int s = 0; s < steps; ++s) {
      auto t0 = std::chrono::steady_clock::now();
      _scene->Step(dt);
      double const sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      total += sec;
      maxStep = std::max(maxStep, sec);
      auto st = _scene->GetSolverStats();
      newton += st.maxNonLinearIters;
      maxNewton = std::max(maxNewton, st.maxNonLinearIters);
      bool const capped = st.maxNonLinearIters >= cap;
      if (capped) ++notConverged;
      int contacts = 0, ground = 0, selfN = 0;
      double selfMaxF = 0, selfMinD = 1e9, otherMaxF = 0;
      for (size_t i = 0; i < _actors.size(); ++i) {
        Actor* a = _actors[i];
        for (ContactPoint const& c : a->GetContactPointsWorld(test::ExpectOK{})) {
          bool const g = _ground && (c.actorA == _ground->GetHandle() || c.actorB == _ground->GetHandle());
          (g ? ground : contacts) += 1;
          double const fn = Norm(c.force);
          if (c.actorA == c.actorB) { ++selfN; selfMaxF = std::max(selfMaxF, fn); selfMinD = std::min(selfMinD, double(c.distance)); }
          else if (!g) otherMaxF = std::max(otherMaxF, fn);
        }
        if (_soft[i]) {
          auto F = a->GetElementsDeformationGradient(test::ExpectOK{});
          for (size_t e = 0; e + 9 <= F.size(); e += 9) {
            double const d = F[e] * (F[e + 4] * F[e + 8] - F[e + 5] * F[e + 7]) -
                F[e + 1] * (F[e + 3] * F[e + 8] - F[e + 5] * F[e + 6]) +
                F[e + 2] * (F[e + 3] * F[e + 7] - F[e + 4] * F[e + 6]);
            minDet = std::min(minDet, d);
            if (d <= 0) fprintf(stderr, "INVERTED step %d actor %zu elem %zu det %.3f\n", s, i, e / 9, d);
          }
        }
      }
      maxContacts = std::max(maxContacts, contacts);
      maxSelf = std::max(maxSelf, selfN);
      maxGround = std::max(maxGround, ground);
      if (s % int(Env("PRINT_EVERY", 20)) == 0 || capped)
        fprintf(stderr, "STEP %d newton %d status %d res %.2e contacts %d ground %d minDet %.3f %.3fs self %d maxF %.3g minD %.3g otherMaxF %.3g\n", s,
                st.maxNonLinearIters, int(st.convergenceStatus), st.residualNorm, contacts, ground, minDet, sec, selfN, selfMaxF, selfMinD, otherMaxF);
      if ((s + 1) % recEvery == 0) {
        rec::Frame();
        if (rec::File()) {
          // The self-contact points of the frame, after the actor lines.
          std::fprintf(rec::File(), "S");
          for (Actor* a : _actors)
            for (ContactPoint const& c : a->GetContactPointsWorld(test::ExpectOK{}))
              if (c.actorA == c.actorB)
                std::fprintf(rec::File(), " %.5f %.5f %.5f", double(c.posA[0]), double(c.posA[1]), double(c.posA[2]));
          std::fprintf(rec::File(), "\n");
        }
        if (std::getenv("GAPCHECK"))
          for (ShellRest const& r : _shellRest) {
            double const g = MinLayerGap(r);
            minGap = std::min(minGap, g);
            if (g < minGapLow) ++lowGapFrames;
            fprintf(stderr, "GAP step %d minLayerGap %.5f thickness %.5f\n", s, g, double(r.thickness));
          }
        if (std::getenv("GAPCHECK") && _extraGap) {
          double const g = _extraGap();
          minGap = std::min(minGap, g);
          if (g < minGapLow) ++lowGapFrames;
          fprintf(stderr, "GAP step %d armGap %.5f\n", s, g);
        }
      }
    }
    rec::Close();
    fprintf(stderr,
            "SUMMARY %s nodes %d elems %d steps %d newtonTotal %ld newtonMean %.1f newtonMax %d "
            "atNewtonCap %d maxContacts %d maxGround %d minDetF %.3f stepMean %.3fs stepMax %.3fs\n",
            name.c_str(), nodes, elems, steps, newton, double(newton) / steps, maxNewton, notConverged,
            maxContacts, maxGround, minDet, total / steps, maxStep);
    fprintf(stderr, "SELFSUMMARY maxSelfContacts %d minLayerGap %.5f framesBelow %g: %d\n", maxSelf, minGap,
            minGapLow, lowGapFrames);
  }
};

} // namespace

// A square of cloth dropped onto a soft ball resting on the ground.
TEST_F(DeformableContact, Drape) {
  _scene->SetGravity(Real3{0_r, -9.81_r, 0_r});
  Ground();
  real const r = real(Env("R", 0.09));
  int const nb = int(Env("NB", 8));
  Soft(Ball(nb, r), Real3{0_r, r + 1e-3_r, 0_r}, real(Env("E", 3e4)), real(Env("CMU", 0.4)), 2.5_r * 2 * r / nb, "Ball");
  int const nc = int(Env("NC", 30));
  real const L = real(Env("L", 0.5));
  Shell(nc, L, Real3{0.013_r, 2 * r + 0.03_r, -0.021_r}, real(Env("SE", 2e5)),
        real(Env("ST", 1e-3)), real(Env("SRHO", 300)), real(Env("CMU", 0.4)), std::getenv("NOSELF") == nullptr, "Cloth");
  Run(std::getenv("NAME") ? std::getenv("NAME") : "drape", int(Env("STEPS", 300)), real(Env("DT", 0.005)),
      int(Env("REC_EVERY", 2)));
}

// Three soft blocks of different stiffness stacked on a pinned soft slab, under gravity tilted by
// atan(SLOPE) toward +x.
TEST_F(DeformableContact, Stack) {
  real const slope = real(Env("SLOPE", 0.25));
  real const c = 1_r / std::sqrt(1_r + slope * slope);
  _scene->SetGravity(Real3{9.81_r * slope * c, -9.81_r * c, 0_r});
  real const mu = real(Env("MU", 0.5));
  int const sn = int(Env("SLABN", 20));
  TetMesh slab = Voxels(Int3{sn, 2, sn * 3 / 5}, Real3{0.5_r, 0.05_r, 0.3_r}, [](int, int, int) { return true; });
  Actor* s = Soft(slab, Real3{-0.25_r, 0_r, -0.15_r}, real(Env("SLABE", 1e5)), mu, 2.5_r * 0.5_r / sn, "Slab");
  ConstrainNodesByPosition(s, [](int, Real3 const&) { return true; }, test::ExpectOK{});
  real const b = 0.08_r;
  int const bn = int(Env("BLOCKN", 4));
  TetMesh block = Voxels(Int3{bn, bn, bn}, Real3{b, b, b}, [](int, int, int) { return true; });
  real const Es[3] = {real(Env("E1", 1e5)), real(Env("E2", 3e4)), 1e4_r};
  for (int i = 0; i < int(Env("NBLOCKS", 3)); ++i)
    Soft(block, Real3{-0.1_r - b / 2, 0.05_r + real(Env("GAP", 6e-3)) * (i + 1) + i * b, -b / 2}, Es[i], mu,
         real(Env("BLOCKH", 2.5)) * b / bn, "Block");
  Run(std::getenv("NAME") ? std::getenv("NAME") : "stack", int(Env("STEPS", 150)), real(Env("DT", 0.01)),
      int(Env("REC_EVERY", 1)));
}

// Soft balls dropped into an open soft box resting on the ground.
TEST_F(DeformableContact, Cup) {
  _scene->SetGravity(Real3{0_r, -9.81_r, 0_r});
  Ground();
  int const n = 18, w = 2;
  real const cell = 0.015_r;
  TetMesh cup = Voxels(Int3{n, 9, n}, Real3{n * cell, 9 * cell, n * cell}, [&](int i, int j, int k) {
    return j < w || i < w || i >= n - w || k < w || k >= n - w;
  });
  Soft(cup, Real3{-n * cell / 2, 1e-3_r, -n * cell / 2}, real(Env("CE", 1e5)), 0.3_r, 2.5_r * cell, "Cup");
  real const r = 0.05_r;
  int const nb = 6;
  TetMesh ball = Ball(nb, r);
  real const Es[4] = {3e4_r, 1e5_r, real(Env("E3", 4e4)), 5e4_r};
  Real3 const at[4] = {{-0.045_r, 0.17_r, -0.04_r}, {0.05_r, 0.25_r, 0.035_r}, {-0.03_r, 0.34_r, 0.05_r},
                       {0.02_r, 0.44_r, -0.03_r}};
  for (int i = 0; i < int(Env("NBALLS", 4)); ++i) Soft(ball, at[i], Es[i], 0.3_r, 2.5_r * 2 * r / nb, "Ball");
  Run(std::getenv("NAME") ? std::getenv("NAME") : "cup", int(Env("STEPS", 300)), real(Env("DT", 0.005)),
      int(Env("REC_EVERY", 2)));
}

// A soft ball dropped onto a cloth pinned along its boundary.
TEST_F(DeformableContact, Trampoline) {
  _scene->SetGravity(Real3{0_r, -9.81_r, 0_r});
  Ground();
  int const n = int(Env("NC", 24));
  real const L = 0.6_r, h = 0.3_r;
  Actor* t = Shell(n, L, Real3{0_r, h, 0_r}, real(Env("SE", 1e5)), real(Env("ST", 2e-3)), 500_r, 0.3_r,
                   false, "Trampoline");
  ConstrainNodesByPosition(
      t, [=](int, Real3 const& x) { return std::abs(x[0]) > L / 2 - 1e-4_r || std::abs(x[2]) > L / 2 - 1e-4_r; },
      test::ExpectOK{});
  real const r = 0.06_r;
  int const nb = 6;
  Soft(Ball(nb, r), Real3{0.03_r, h + 0.2_r, -0.02_r}, real(Env("E", 5e4)), 0.3_r, 2.5_r * 2 * r / nb, "Ball");
  Run(std::getenv("NAME") ? std::getenv("NAME") : "trampoline", int(Env("STEPS", 300)), real(Env("DT", 0.005)),
      int(Env("REC_EVERY", 2)));
}

// A long ribbon of cloth, held vertical and slightly tilted, dropped onto the ground, where it piles
// up in folds that rest on each other.
TEST_F(DeformableContact, Ribbon) {
  _scene->SetGravity(Real3{0_r, -9.81_r, 0_r});
  Ground();
  real const len = real(Env("RL", 1.2)), wid = real(Env("RW", 0.06));
  int const nl = int(Env("RNL", 80)), nw = int(Env("RNW", 4));
  real const edge = len / nl;
  auto&& [c, t] = UniformSquareTriangularMeshData(Int2{nl, nw}, Real2{len, wid}, /*axis*/ 1);
  // The first dimension (z) along the ribbon, made vertical and tilted by TILT in x.
  real const tilt = real(Env("TILT", 0.25));
  for (auto& q : c) {
    real const s = q[2] + 0.5_r * len, w = q[0];
    q = Real3{s * std::sin(tilt) + real(Env("WAVE", 0.01)) * std::sin(12 * s), 0.02_r + s * std::cos(tilt), w};
  }
  ShellMesh(c, t, edge, Real3{}, real(Env("SE", 1e5)), real(Env("ST", 3e-3)), real(Env("SRHO", 300)),
            real(Env("CMU", 0.4)), std::getenv("NOSELF") == nullptr, "Ribbon");
  Run(std::getenv("NAME") ? std::getenv("NAME") : "ribbon", int(Env("STEPS", 600)), real(Env("DT", 0.002)),
      int(Env("REC_EVERY", 4)));
}

// A soft C lying on the ground, open toward +x: its upper arm sags under its weight onto the lower
// one, which it then rests and slides on.
TEST_F(DeformableContact, SoftC) {
  _scene->SetGravity(Real3{0_r, -9.81_r, 0_r});
  Ground();
  real const cell = real(Env("CCELL", 0.02));
  int const nx = int(Env("CNX", 20)), arm = int(Env("CARM", 2)), gap = int(Env("CGAP", 4)), nz = int(Env("CNZ", 3));
  int const ny = 2 * arm + gap;
  TetMesh m = Voxels(Int3{nx, ny, nz}, Real3{nx * cell, ny * cell, nz * cell}, [&](int i, int j, int) {
    return j < arm || j >= arm + gap || i < arm;
  });
  real const h = real(Env("CH", 2)) * cell;
  SoftActorParams p;
  p.name = "C";
  p.shape = _mochiContext->CreateTetMeshShape(Flatten(MakeConstSpan(m.x)), Flatten(MakeConstSpan(m.t)), test::ExpectOK{});
  p.material.density = 1000_r;
  p.material.type = SoftMaterialType::NeoHookean;
  p.material.neoHookean.poissonRatio = 0.3_r;
  p.material.neoHookean.youngsModulus = real(Env("E", 1e4));
  p.contact.coulombFrictionCoefficient = real(Env("CMU", 0.4));
  p.contact.preferElastoPlasticFriction = std::getenv("VELFRIC") == nullptr;
  if (std::getenv("PEN")) p.contact.penaltyCoefficient = real(Env("PEN", 1e9));
  p.worldFromLocal.SetTranslation(Real3{-0.5_r * nx * cell, 1e-3_r, -0.5_r * nz * cell});
  ExperimentalSoftActorParams ex;
  ex.colliderType = ColliderType::Sdf;
  Actor* a = CreateSoftActor(_scene, p, ex, test::ExpectOK{});
  ImlsColliderParams ip{.radius = h, .selfContact = std::getenv("NOSELF") == nullptr,
                        .selfContactExclusionRadius = real(Env("CEXCL", 3)) * cell};
  EnableImlsCollider(a, ip, test::ExpectOK{});
  a->RegisterQuery(QueryType::ElementsDeformationGradient, test::ExpectOK{});
  a->RegisterQueryAndCompute(QueryType::NodePositions, test::ExpectOK{});
  a->RegisterQuery(QueryType::ContactPoints, test::ExpectOK{});
  _actors.push_back(a);
  _soft.push_back(true);
  // The gap between the arms: over the nodes of the bottom face of the upper arm, past the back, the
  // smallest height above the node of the top face of the lower arm at the same rest x and z.
  std::vector<std::pair<int, int>> facing;
  for (size_t i = 0; i < m.x.size(); ++i) {
    if (std::abs(m.x[i][1] - (arm + gap) * cell) > 1e-6 || m.x[i][0] < (arm + 0.5) * cell) continue;
    for (size_t j = 0; j < m.x.size(); ++j)
      if (std::abs(m.x[j][1] - arm * cell) < 1e-6 && std::abs(m.x[j][0] - m.x[i][0]) < 1e-6 &&
          std::abs(m.x[j][2] - m.x[i][2]) < 1e-6)
        facing.emplace_back(int(i), int(j));
  }
  _extraGap = [a, facing]() {
    auto const x = test::GetWorldNodePositions(*a, 3);
    double g = 1e9;
    for (auto const& [i, j] : facing) g = std::min(g, double(x[i][1] - x[j][1]));
    return g;
  };
  Run(std::getenv("NAME") ? std::getenv("NAME") : "softc", int(Env("STEPS", 300)), real(Env("DT", 0.005)),
      int(Env("REC_EVERY", 2)));
}
#endif // MOCHI_USE_DOUBLE_PRECISION
