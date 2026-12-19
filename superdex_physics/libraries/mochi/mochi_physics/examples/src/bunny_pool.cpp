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

// Bunny pool, after the "Throw Bunny" example of DiffIPC (Huang et al., ACM TOG 2024, Figure 1):
// soft bunny A is launched along a frictional table at soft bunny B, and A's launch velocity is
// optimized so that B's center of mass ends at a target. The target is where B ends for a hidden
// launch (TRUTH); the optimizer starts from V0 and only sees the target. The bunny tet mesh is read
// from BUNNY_TET (made by examples/bunny_mesh/prepare_bunny.sh). Parameters are environment
// variables, listed in examples/README.md.
//
//   BunnyPool.Run      L-BFGS (5 pairs) with Armijo backtracking, as in the paper; FD=1 first checks
//                      the 3x3 Jacobian against central differences at steps 1e-4 and 1e-5 m/s
//                      (FD_ONLY=1 stops after that check).
//   BunnyPool.RunLM    Levenberg-Marquardt with gain-ratio damping, Jacobian from 3 backward passes.
//   BunnyPool.Forward  One recorded forward run at V0.
//
// By default B is turned by 180 degrees, so the bunnies sit back to back. SAME_FACING=1 leaves B
// unturned, as in the DiffIPC teaser: both face -x and A's tail hits B's face.

#include "mochi_differentiable_deformable_test_utils.h"
#include "mochi_differentiable_friction_anchor_test_utils.h"

#include <mochi_physics/mochi_physics_experimental.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <string>
#include <vector>
#if MOCHI_USE_DOUBLE_PRECISION
using namespace mochi;
using namespace mochi::diffsim;
using namespace mochi::experimental;

namespace {
using V3 = std::array<double, 3>;
double Sec(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
double Env(char const* k, double d) { return std::getenv(k) ? std::atof(std::getenv(k)) : d; }
double Dot(V3 a, V3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

class BunnyPool : public test::DeformableGradientTest {
 public:
  BunnyPool() { _numWorkerThreads = int(Env("THREADS", 0)); }
  real kStep = real(Env("DT", 0.015));
  int kSteps = int(Env("STEPS", 100));
  int kRecEvery = int(Env("REC_EVERY", 5));
  Actor* _a = nullptr;
  Actor* _b = nullptr;
  std::vector<real> _coords;
  std::vector<int> _tets;
  int _nn = 0;
  StateHandle _initial{};
  int _newton = 0;

  Actor* CreateBunny(TransformRT const& worldFromLocal, char const* name) {
    SoftActorParams params;
    params.name = name;
    params.shape = _mochiContext->CreateTetMeshShape(Span<real const>(_coords.data(), isize(_coords)),
        Span<int const>(_tets.data(), isize(_tets)), test::ExpectOK{});
    params.material.density = real(Env("RHO", 1000));
    params.material.type = SoftMaterialType::NeoHookean;
    params.material.neoHookean.poissonRatio = real(Env("NU", 0.3));
    params.material.neoHookean.youngsModulus = real(Env("E", 1e5));
    params.contact.penaltyCoefficient = real(Env("PEN", 1e9));
    params.contact.coulombFrictionCoefficient = real(Env("MU", 0.2));
    params.contact.preferElastoPlasticFriction = std::getenv("EP") != nullptr;
    params.contact.preslidingDisplacement = 1e-3_r;
    params.worldFromLocal = worldFromLocal;
    ExperimentalSoftActorParams ex;
    ex.colliderType = ColliderType::Sdf;
    Actor* actor = CreateSoftActor(_scene, params, ex, test::ExpectOK{});
    EnableImlsCollider(actor, ImlsColliderParams{.radius = real(Env("IMLSR", 0.05))}, test::ExpectOK{});
    actor->RegisterQueryAndCompute(QueryType::NodePositions, test::ExpectOK{});
    RecenteringParams rc = actor->GetRecenteringParams();
    rc.useRecentering = false;
    actor->SetRecenteringParams(rc, test::ExpectOK{});
    return actor;
  }
  void Build() {
    std::ifstream in(std::getenv("BUNNY_TET"));
    int nt = 0;
    in >> _nn >> nt;
    _coords.resize(3 * _nn);
    for (auto& c : _coords) in >> c;
    _tets.resize(4 * nt);
    for (auto& i : _tets) in >> i;
    real maxX = -1e9_r;
    for (int i = 0; i < _nn; ++i) maxX = std::max(maxX, _coords[3 * i]);
    Actor* table = test::CreateGroundPlane(_mochiContext, _scene);
    ContactParams tc = table->GetContactParams(test::ExpectOK{});
    tc.coulombFrictionCoefficient = real(Env("MU", 0.2));
    tc.preferElastoPlasticFriction = std::getenv("EP") != nullptr;
    tc.preslidingDisplacement = 1e-3_r;
    table->SetContactParams(tc, test::ExpectOK{});
    real const gap = real(Env("GAP", 0.01));
    TransformRT wa = TransformRT::Identity();
    wa.SetTranslation(Real3{-maxX - gap / 2, 1e-3_r, 0_r});
    TransformRT wb = TransformRT::Identity();
    if (std::getenv("SAME_FACING")) {
      // As in the DiffIPC teaser: both bunnies face -x, so A's tail hits B's face.
      real minX = 1e9_r;
      for (int i = 0; i < _nn; ++i) minX = std::min(minX, _coords[3 * i]);
      wb.SetTranslation(Real3{gap / 2 - minX, 1e-3_r, 0_r});
    } else {
      wb.SetRotation(Quaternion::FromAxisAngle(Real3{0_r, 1_r, 0_r}, kPI));
      wb.SetTranslation(Real3{maxX + gap / 2, 1e-3_r, 0_r});
    }
    _a = CreateBunny(wa, "BunnyA");
    _b = CreateBunny(wb, "BunnyB");
    MakeDifferentiable();
    auto bp = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
    bp.verbosity = VerbosityLevel::Silent;
    bp.validateFiniteDiff = false;
    bp.useDirectInnerSolver = std::getenv("DIRECT") != nullptr;
    SetBackPropagationSolverParams(_scene, bp, test::ExpectOK{});
    auto sp = _scene->GetSolverParams();
    sp.nonLinearSolver.maxIter = 400;
    if (std::getenv("NLMAXIT")) sp.nonLinearSolver.maxIter = int(Env("NLMAXIT", 400));
    if (std::getenv("NLABS")) sp.nonLinearSolver.absTol = real(Env("NLABS", 1e-3));
    printf("NLPARAMS maxIter %d absTol %g relTol %g fadeFriction %d\n", sp.nonLinearSolver.maxIter, double(sp.nonLinearSolver.absTol), double(sp.nonLinearSolver.relTol), int(sp.experimentalEval.fadeFriction));
    _scene->SetSolverParams(sp, test::ExpectOK{});
    // Settle onto the table at rest.
    int const settle = int(Env("SETTLE", 30));
    for (int s = 0; s < settle; ++s) _scene->Step(kStep);
    std::vector<real> zero(_a->GetNumDofs(), 0_r);
    _a->SetNodeVelocitiesLocal(zero, test::ExpectOK{});
    _b->SetNodeVelocitiesLocal(zero, test::ExpectOK{});
    _initial = _scene->CaptureState(test::ExpectOK{});
  }
  V3 CenterB() const {
    auto const p = _b->GetNodePositionsLocal(test::ExpectOK{});
    Real3 c{};
    for (int i = 0; i < _nn; ++i) c += Real3{p[3 * i], p[3 * i + 1], p[3 * i + 2]};
    c = _b->GetRootTransform().TransformPoint(c / real(_nn));
    return {c[0], c[1], c[2]};
  }
  void Record(std::FILE* f) {
    for (Actor* a : {_a, _b}) {
      auto const p = a->GetNodePositionsLocal(test::ExpectOK{});
      TransformRT const T = a->GetRootTransform();
      for (int i = 0; i < _nn; ++i) {
        Real3 w = T.TransformPoint(Real3{p[3 * i], p[3 * i + 1], p[3 * i + 2]});
        std::fprintf(f, "%.5f %.5f %.5f ", double(w[0]), double(w[1]), double(w[2]));
      }
      std::fprintf(f, "\n");
    }
  }
  int _maxIters = 0, _notConverged = 0;
  double _maxRes = 0;
  V3 Simulate(V3 v, std::vector<StateHandle>* pre, std::vector<StateHandle>* post, char const* recPath) {
    _scene->RestoreState(_initial, false, test::ExpectOK{});
    std::vector<real> vel(_a->GetNumDofs());
    for (size_t i = 0; i < vel.size(); ++i) vel[i] = real(v[i % 3]);
    _a->SetNodeVelocitiesLocal(vel, test::ExpectOK{});
    std::FILE* f = recPath ? std::fopen(recPath, "w") : nullptr;
    if (f) Record(f);
    for (int s = 0; s < kSteps; ++s) {
      if (pre) pre->push_back(_scene->CaptureState(test::ExpectOK{}));
      _scene->Step(kStep);
      {
        auto const st = _scene->GetSolverStats();
        _newton += st.maxNonLinearIters;
        _maxIters = std::max(_maxIters, st.maxNonLinearIters);
        _maxRes = std::max(_maxRes, double(st.residualNorm));
        if (st.convergenceStatus != ConvergenceStatus::Converged) ++_notConverged;
      }
      if (post) post->push_back(_scene->CaptureState(test::ExpectOK{}));
      if (f && (s + 1) % kRecEvery == 0) Record(f);
    }
    if (f) std::fclose(f);
    return CenterB();
  }
  // Gradient wrt the launch velocity of seed . centerB, one backward pass.
  V3 Vjp(std::vector<StateHandle> const& pre, std::vector<StateHandle> const& post, V3 seed) {
    V3 g{};
    TransformRT const T = _b->GetRootTransform();
    Real3 const wl = T.TransformDirectionInverse(Real3{real(seed[0]), real(seed[1]), real(seed[2])}) / real(_nn);
    ResetBackPropagation(_scene, test::ExpectOK{});
    for (int i = kSteps - 1; i >= 0; --i) {
      PrepareBackPropagate(_scene, post[i], pre[i], test::ExpectOK{});
      if (i == kSteps - 1) {
        std::vector<real> w(_b->GetNumDofs());
        for (size_t d = 0; d < w.size(); ++d) w[d] = wl[d % 3];
        GetNodePositionsLocalBackward(_b, w, test::ExpectOK{});
      }
      BackPropagate(_scene, test::ExpectOK{});
      if (i == 0) {
        std::vector<real> gr(_a->GetNumDofs());
        SetNodeVelocitiesLocalBackward(_a, gr, test::ExpectOK{});
        for (size_t d = 0; d < gr.size(); ++d) g[d % 3] += double(gr[d]);
      }
    }
    return g;
  }
  static double Loss(V3 c, V3 t) { return Dot(V3{c[0] - t[0], c[1] - t[1], c[2] - t[2]}, V3{c[0] - t[0], c[1] - t[1], c[2] - t[2]}); }
};
} // namespace

TEST_F(BunnyPool, Run) {
  Build();
  std::string const dir = std::getenv("REC_DIR") ? std::getenv("REC_DIR") : ".";
  V3 truth{0, 0, 0}, v{0, 0, 0};
  std::sscanf(std::getenv("TRUTH") ? std::getenv("TRUTH") : "1.5 0 0.3", "%lf %lf %lf", &truth[0], &truth[1], &truth[2]);
  std::sscanf(std::getenv("V0") ? std::getenv("V0") : "0.8 0 -0.2", "%lf %lf %lf", &v[0], &v[1], &v[2]);
  auto t0 = std::chrono::steady_clock::now();
  V3 const target = Simulate(truth, nullptr, nullptr, (dir + "/truth.txt").c_str());
  printf("TARGET %.6f %.6f %.6f (from hidden v %.3f %.3f %.3f) %.1fs\n", target[0], target[1], target[2], truth[0],
         truth[1], truth[2], Sec(t0));
  fflush(stdout);
  _newton = 0;
  int sims = 0;
  // FD check of the Jacobian at the initial guess, at two steps.
  if (std::getenv("FD")) {
    std::vector<StateHandle> pre, post;
    V3 const c = Simulate(v, &pre, &post, nullptr);
    std::array<V3, 3> J{};
    auto t1 = std::chrono::steady_clock::now();
    for (int k = 0; k < 3; ++k) {
      V3 e{};
      e[k] = 1;
      J[k] = Vjp(pre, post, e);
    }
    printf("JAC %.1fs for 3 passes; c %.6f %.6f %.6f\n", Sec(t1), c[0], c[1], c[2]);
    for (auto s : pre) _scene->ReleaseState(s);
    for (auto s : post) _scene->ReleaseState(s);
    for (double h : {1e-4, 1e-5}) {
      for (int j = 0; j < 3; ++j) {
        V3 vp = v, vm = v;
        vp[j] += h;
        vm[j] -= h;
        V3 cp = Simulate(vp, nullptr, nullptr, nullptr), cm = Simulate(vm, nullptr, nullptr, nullptr);
        for (int k = 0; k < 3; ++k) {
          double fd = (cp[k] - cm[k]) / (2 * h);
          printf("FD h %.0e dC%d/dV%d analytic %.6e fd %.6e relErr %.2e\n", h, k, j, J[k][j], fd,
                 std::abs(J[k][j] - fd) / std::max(std::abs(fd), 1e-12));
        }
        fflush(stdout);
      }
    }
    if (std::getenv("FD_ONLY")) return;
    _newton = 0;
  }
  // L-BFGS with backtracking (Armijo), as in the paper.
  int const maxIters = int(Env("ITERS", 15));
  int const m = 5;
  std::deque<std::pair<V3, V3>> hist;  // (s, y)
  auto evalAll = [&](V3 x, int it, bool record, double& L, V3& g, double& fwd, double& bwd) {
    std::vector<StateHandle> pre, post;
    char path[512];
    std::snprintf(path, sizeof path, "%s/iter%02d.txt", dir.c_str(), it);
    auto ta = std::chrono::steady_clock::now();
    V3 const c = Simulate(x, &pre, &post, record ? path : nullptr);
    ++sims;
    fwd = Sec(ta);
    L = Loss(c, target);
    auto tb = std::chrono::steady_clock::now();
    g = Vjp(pre, post, V3{2 * (c[0] - target[0]), 2 * (c[1] - target[1]), 2 * (c[2] - target[2])});
    if (std::getenv("FIXVY")) g[1] = 0;
    bwd = Sec(tb);
    for (auto s : pre) _scene->ReleaseState(s);
    for (auto s : post) _scene->ReleaseState(s);
    return c;
  };
  double L, fwd, bwd;
  V3 g;
  V3 c = evalAll(v, 0, true, L, g, fwd, bwd);
  auto tStart = std::chrono::steady_clock::now();
  double totalFwd = fwd, totalBwd = bwd;
  for (int it = 0;; ++it) {
    printf("ITER %d v %.17g %.17g %.17g c %.6f %.6f %.6f loss %.6e dist %.3e m grad %.4e fwd %.1fs bwd %.1fs newton %d sims %d\n",
           it, v[0], v[1], v[2], c[0], c[1], c[2], L, std::sqrt(L), std::sqrt(Dot(g, g)), fwd, bwd, _newton, sims);
    fflush(stdout);
    if (it == maxIters || std::sqrt(L) < Env("TOL", 1e-4)) break;
    // Two-loop recursion.
    V3 q = g;
    std::vector<double> alpha(hist.size());
    for (int i = int(hist.size()) - 1; i >= 0; --i) {
      auto const& [s, y] = hist[i];
      alpha[i] = Dot(s, q) / Dot(y, s);
      for (int k = 0; k < 3; ++k) q[k] -= alpha[i] * y[k];
    }
    double gamma = hist.empty() ? Env("STEP0", 0.1) / std::max(std::sqrt(Dot(g, g)), 1e-30)
                                : Dot(hist.back().first, hist.back().second) / Dot(hist.back().second, hist.back().second);
    for (auto& x : q) x *= gamma;
    for (size_t i = 0; i < hist.size(); ++i) {
      auto const& [s, y] = hist[i];
      double const beta = Dot(y, q) / Dot(y, s);
      for (int k = 0; k < 3; ++k) q[k] += s[k] * (alpha[i] - beta);
    }
    V3 d{-q[0], -q[1], -q[2]};
    if (Dot(d, g) >= 0) {
      hist.clear();
      double const s0 = Env("STEP0", 0.1) / std::max(std::sqrt(Dot(g, g)), 1e-30);
      d = V3{-s0 * g[0], -s0 * g[1], -s0 * g[2]};
    }
    {
      double const cap = Env("MAXSTEP", 1e30), dn = std::sqrt(Dot(d, d));
      if (dn > cap) for (auto& x : d) x *= cap / dn;
    }
    double t = 1;
    bool accepted = false;
    for (int tries = 0; tries < 10; ++tries) {
      V3 vn{v[0] + t * d[0], v[1] + t * d[1], v[2] + t * d[2]};
      double Ln, fw, bw;
      V3 gn;
      V3 cn = evalAll(vn, it + 1, true, Ln, gn, fw, bw);
      totalFwd += fw;
      totalBwd += bw;
      printf("  try t %.3g step %.5f %.5f %.5f loss %.6e (fwd %.1fs bwd %.1fs)\n", t, t * d[0], t * d[1], t * d[2], Ln, fw, bw);
      fflush(stdout);
      if (Ln <= L + 1e-4 * t * Dot(g, d)) {
        V3 s{vn[0] - v[0], vn[1] - v[1], vn[2] - v[2]}, y{gn[0] - g[0], gn[1] - g[1], gn[2] - g[2]};
        if (Dot(s, y) > 1e-12) {
          hist.emplace_back(s, y);
          if (int(hist.size()) > m) hist.pop_front();
        }
        v = vn;
        c = cn;
        L = Ln;
        g = gn;
        fwd = fw;
        bwd = bw;
        accepted = true;
        break;
      }
      t *= 0.5;
    }
    if (!accepted) {
      printf("STALL\n");
      break;
    }
  }
  printf("SUMMARY sims %d newton %d totalFwd %.1fs totalBwd %.1fs wall %.1fs\n", sims, _newton, totalFwd, totalBwd, Sec(tStart));
}

// Levenberg-Marquardt with gain-ratio damping, Jacobian from three backward passes.
TEST_F(BunnyPool, RunLM) {
  Build();
  std::string const dir = std::getenv("REC_DIR") ? std::getenv("REC_DIR") : ".";
  V3 truth{0, 0, 0}, v{0, 0, 0};
  std::sscanf(std::getenv("TRUTH") ? std::getenv("TRUTH") : "1.8 0 -0.2", "%lf %lf %lf", &truth[0], &truth[1], &truth[2]);
  std::sscanf(std::getenv("V0") ? std::getenv("V0") : "1.0 0 0.2", "%lf %lf %lf", &v[0], &v[1], &v[2]);
  V3 const target = Simulate(truth, nullptr, nullptr, (dir + "/truth.txt").c_str());
  printf("TARGET %.6f %.6f %.6f\n", target[0], target[1], target[2]);
  _newton = 0;
  int sims = 0;
  int const maxIters = int(Env("ITERS", 15));
  double mu = -1, nu = 2, totalFwd = 0, totalBwd = 0;
  auto tStart = std::chrono::steady_clock::now();
  for (int it = 0;; ++it) {
    std::vector<StateHandle> pre, post;
    char path[512];
    std::snprintf(path, sizeof path, "%s/iter%02d.txt", dir.c_str(), it);
    auto ta = std::chrono::steady_clock::now();
    V3 const c = Simulate(v, &pre, &post, path);
    ++sims;
    double const fwd = Sec(ta);
    auto tb = std::chrono::steady_clock::now();
    std::array<V3, 3> J{};
    for (int k = 0; k < 3; ++k) {
      V3 e{};
      e[k] = 1;
      J[k] = Vjp(pre, post, e);
      if (std::getenv("FIXVY")) J[k][1] = 0;
    }
    double const bwd = Sec(tb);
    totalFwd += fwd;
    totalBwd += bwd;
    for (auto s : pre) _scene->ReleaseState(s);
    for (auto s : post) _scene->ReleaseState(s);
    V3 r{c[0] - target[0], c[1] - target[1], c[2] - target[2]};
    double const L = Dot(r, r);
    V3 g{};
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) g[j] += J[k][j] * r[k];
    printf("ITER %d v %.17g %.17g %.17g c %.6f %.6f %.6f loss %.6e dist %.3e m grad %.4e fwd %.1fs bwd %.1fs newton %d sims %d\n",
           it, v[0], v[1], v[2], c[0], c[1], c[2], L, std::sqrt(L), 2 * std::sqrt(Dot(g, g)), fwd, bwd, _newton, sims);
    fflush(stdout);
    if (it == maxIters || std::sqrt(L) < Env("TOL", 1e-4)) break;
    double A0[3][3];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        double s = 0;
        for (int k = 0; k < 3; ++k) s += J[k][a] * J[k][b];
        A0[a][b] = s;
      }
    if (mu < 0) mu = 1e-3 * std::max({A0[0][0], A0[1][1], A0[2][2]});
    auto solve = [&](double m) {
      double A[3][4];
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) A[a][b] = A0[a][b] + (a == b ? m : 0.0);
        A[a][3] = -g[a];
      }
      for (int p = 0; p < 3; ++p)
        for (int q = p + 1; q < 3; ++q) {
          double f = A[q][p] / A[p][p];
          for (int x = p; x < 4; ++x) A[q][x] -= f * A[p][x];
        }
      V3 d{};
      for (int p = 2; p >= 0; --p) {
        double s = A[p][3];
        for (int x = p + 1; x < 3; ++x) s -= A[p][x] * d[x];
        d[p] = s / A[p][p];
      }
      double const cap = Env("TRUST", 0.5), dn = std::sqrt(Dot(d, d));
      if (dn > cap) for (auto& x : d) x *= cap / dn;
      return d;
    };
    V3 d = solve(mu);
    for (int tries = 0;; ++tries) {
      V3 vn{v[0] + d[0], v[1] + d[1], v[2] + d[2]};
      auto t2 = std::chrono::steady_clock::now();
      V3 const cn = Simulate(vn, nullptr, nullptr, nullptr);
      ++sims;
      totalFwd += Sec(t2);
      double const Ln = Loss(cn, target);
      double pred = 0;
      for (int a = 0; a < 3; ++a) {
        pred -= 2 * g[a] * d[a];
        for (int b = 0; b < 3; ++b) pred -= d[a] * A0[a][b] * d[b];
      }
      double const rho = (L - Ln) / std::max(pred, 1e-30);
      printf("  try step %.5f %.5f %.5f loss %.6e rho %.2f mu %.2e (%.1fs)\n", d[0], d[1], d[2], Ln, rho, mu, Sec(t2));
      fflush(stdout);
      if (Ln < L) {
        v = vn;
        mu *= std::max(1.0 / 3.0, 1.0 - std::pow(2 * rho - 1, 3));
        nu = 2;
        break;
      }
      mu *= nu;
      nu *= 2;
      d = solve(mu);
      if (tries > 8) {
        printf("STALL\n");
        return;
      }
    }
  }
  printf("SUMMARY sims %d newton %d totalFwd %.1fs totalBwd %.1fs wall %.1fs\n", sims, _newton, totalFwd, totalBwd, Sec(tStart));
}

// Forward run at V0, recorded, with step stats.
TEST_F(BunnyPool, Forward) {
  Build();
  V3 v{};
  std::sscanf(std::getenv("V0") ? std::getenv("V0") : "1.5 0 0.3", "%lf %lf %lf", &v[0], &v[1], &v[2]);
  auto t0 = std::chrono::steady_clock::now();
  _newton = 0;
  std::string const path = std::string(std::getenv("REC_DIR") ? std::getenv("REC_DIR") : ".") + "/forward.txt";
  V3 const c = Simulate(v, nullptr, nullptr, path.c_str());
  printf("FORWARD c %.9f %.9f %.9f %.1fs newton %d maxIters %d notConverged %d maxRes %.3e\n", c[0], c[1], c[2], Sec(t0), _newton, _maxIters, _notConverged, _maxRes);
}
#endif // MOCHI_USE_DOUBLE_PRECISION
