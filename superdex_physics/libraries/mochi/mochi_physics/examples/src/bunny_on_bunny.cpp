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

// Bunny on bunny: without gravity, soft bunny A is launched at soft bunny B, 1 cm away, and A's launch
// velocity is optimized so that, after the hit through IMLS frictional contact, B's centroid ends at
// a target: where it ends for the hidden launch (0.8, 0.12, -0.08) m/s. The optimizer starts at V0
// (default (0.35, -0.10, 0.10) m/s). The bunny tet mesh is read from BUNNY_TET (made by
// examples/bunny_mesh/prepare_bunny.sh). Parameters are environment variables, listed in
// examples/README.md.
//
//   BunnyOnBunny.Run    Gauss-Newton with step halving, or Levenberg-Marquardt with gain-ratio
//                       damping (LM=1), with an optional regularizer toward the launch (0.6, 0, 0)
//                       m/s of weight REG falling by REGDECAY per iteration. FD=1 checks the 3x3
//                       Jacobian against central differences (step 1e-4 m/s) at the first and last
//                       iterate.
//   BunnyOnBunny.Probe  Forward runs around V0: with SCAN_ONLY=1, 17 runs with A's v_y offset by
//                       multiples of SCANSTEP (SCANSTEP=0 repeats V0); otherwise also reproducibility
//                       and finite differences at several steps.

#include "mochi_differentiable_deformable_test_utils.h"

#include <mochi_physics/mochi_physics_experimental.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
class BunnyOnBunny : public test::DeformableGradientTest {
 public:
  // THREADS worker threads; 0 (the default) lets the library choose.
  BunnyOnBunny() { _numWorkerThreads = std::getenv("THREADS") ? std::atoi(std::getenv("THREADS")) : 0; }
  real kStep = std::getenv("DT") ? real(std::atof(std::getenv("DT"))) : 0.005_r;
  int kSteps = int(std::lround(0.2 / double(std::getenv("DT") ? std::atof(std::getenv("DT")) : 0.005)));
  Actor* _a = nullptr;
  Actor* _b = nullptr;
  std::vector<real> _coords;
  std::vector<int> _tets;
  int _nn = 0;
  StateHandle _initial{};
  Real3 _offsetA{};  // extra start offset of bunny A (Forward: back along its launch, so it hits B the same way)

  Actor* CreateBunny(TransformRT const& worldFromLocal, char const* name) {
    SoftActorParams params;
    params.name = name;
    params.shape = _mochiContext->CreateTetMeshShape(Span<real const>(_coords.data(), isize(_coords)),
        Span<int const>(_tets.data(), isize(_tets)), test::ExpectOK{});
    params.material.density = 1000_r;
    params.material.type = SoftMaterialType::NeoHookean;
    params.material.neoHookean.poissonRatio = 0.3_r;
    params.material.neoHookean.youngsModulus = 1e5_r;
    params.contact.penaltyCoefficient = std::getenv("PEN") ? real(std::atof(std::getenv("PEN"))) : 1e9_r;
    params.contact.coulombFrictionCoefficient = std::getenv("MU") ? std::atof(std::getenv("MU")) : 0.5_r;
    params.contact.preferElastoPlasticFriction = std::getenv("EP") != nullptr;
    params.contact.preslidingDisplacement = 1e-3_r;
    params.worldFromLocal = worldFromLocal;
    ExperimentalSoftActorParams ex;
    ex.colliderType = ColliderType::Sdf;
    Actor* actor = CreateSoftActor(_scene, params, ex, test::ExpectOK{});
    EnableImlsCollider(actor, ImlsColliderParams{.radius = std::getenv("IMLSR") ? real(std::atof(std::getenv("IMLSR"))) : 0.0125_r}, test::ExpectOK{});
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
    _scene->SetGravity(Real3{});
    TransformRT wa = TransformRT::Identity();
    wa.SetTranslation(Real3{-maxX - 0.005_r, 0_r, 0_r} + _offsetA);
    TransformRT wb = TransformRT::Identity();
    wb.SetRotation(Quaternion::FromAxisAngle(Real3{0_r, 1_r, 0_r}, kPI));
    wb.SetTranslation(Real3{maxX + 0.005_r, 0_r, 0_r});
    _a = CreateBunny(wa, "BunnyA");
    _b = CreateBunny(wb, "BunnyB");
    MakeDifferentiable();
    auto bp = GetBackPropagationSolverParams(_scene, test::ExpectOK{});
    bp.verbosity = VerbosityLevel::Silent;
    SetBackPropagationSolverParams(_scene, bp, test::ExpectOK{});
    auto sp = _scene->GetSolverParams();
    sp.nonLinearSolver.maxIter = std::getenv("MAXIT") ? std::atoi(std::getenv("MAXIT")) : 400;
    if (std::getenv("ABSTOL")) sp.nonLinearSolver.absTol = real(std::atof(std::getenv("ABSTOL")));
    _scene->SetSolverParams(sp, test::ExpectOK{});
    _initial = _scene->CaptureState(test::ExpectOK{});
  }
  V3 CentroidB() const {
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
  // Runs the forward simulation; optionally keeps states for the backward pass and records frames.
  V3 Simulate(V3 v, std::vector<StateHandle>* pre, std::vector<StateHandle>* post, char const* recPath,
              int* notConverged = nullptr) {
    _scene->RestoreState(_initial, false, test::ExpectOK{});
    std::vector<real> vel(_a->GetNumDofs());
    for (size_t i = 0; i < vel.size(); ++i) vel[i] = real(v[i % 3]);
    _a->SetNodeVelocitiesLocal(vel, test::ExpectOK{});
    std::FILE* f = recPath ? std::fopen(recPath, "w") : nullptr;
    if (f) Record(f);
    for (int s = 0; s < kSteps; ++s) {
      if (pre) pre->push_back(_scene->CaptureState(test::ExpectOK{}));
      _scene->Step(kStep);
      if (notConverged && _scene->GetSolverStats().residualNorm > 1e-6) ++*notConverged;
      if (post) post->push_back(_scene->CaptureState(test::ExpectOK{}));
      if (f) Record(f);
    }
    if (f) std::fclose(f);
    return CentroidB();
  }
  // J[k][j] = d centroidB_world[k] / d vA[j], one backward pass per k.
  std::array<V3, 3> Jacobian(std::vector<StateHandle> const& pre, std::vector<StateHandle> const& post) {
    std::array<V3, 3> J{};
    TransformRT const T = _b->GetRootTransform();
    for (int k = 0; k < 3; ++k) {
      Real3 ek{};
      ek[k] = 1_r;
      Real3 const wl = T.TransformDirectionInverse(ek) / real(_nn);  // seed in B's local frame
      ResetBackPropagation(_scene, test::ExpectOK{});
      for (int i = kSteps - 1; i >= 0; --i) {
        PrepareBackPropagate(_scene, post[i], pre[i], test::ExpectOK{});
        if (i == kSteps - 1) {
          std::vector<real> w(_b->GetNumDofs());
          for (size_t d = 0; d < w.size(); ++d) w[d] = wl[d % 3];
          GetNodePositionsLocalBackward(_b, w, test::ExpectOK{});
        }
        BackPropagate(_scene, test::ExpectOK{});
        if (k == 0 && !GetBackPropagationSceneStats(_scene, test::ExpectOK{}).finiteDiffValid)
          printf("FDINVALID step %d\n", i);
        if (i == 0) {
          std::vector<real> g(_a->GetNumDofs());
          SetNodeVelocitiesLocalBackward(_a, g, test::ExpectOK{});
          for (size_t d = 0; d < g.size(); ++d) J[k][d % 3] += double(g[d]);
        }
      }
    }
    return J;
  }
  static double Loss(V3 c, V3 t) {
    double l = 0;
    for (int k = 0; k < 3; ++k) l += (c[k] - t[k]) * (c[k] - t[k]);
    return l;
  }
};
} // namespace

TEST_F(BunnyOnBunny, Run) {
  Build();
  if (char const* s = std::getenv("STEPS")) kSteps = std::atoi(s);
  std::string const dir = std::getenv("REC_DIR") ? std::getenv("REC_DIR") : ".";
  V3 const truth{0.8, 0.12, -0.08};
  V3 v{0.35, -0.10, 0.10};
  int it0 = 0;
  if (char const* s0 = std::getenv("V0")) {
    std::sscanf(s0, "%lf %lf %lf %d", &v[0], &v[1], &v[2], &it0);
  }
  auto t0 = std::chrono::steady_clock::now();
  V3 const target = Simulate(truth, nullptr, nullptr, (dir + "/truth.txt").c_str());
  printf("TARGET %.6f %.6f %.6f (from hidden v %.3f %.3f %.3f) %.1fs\n", target[0], target[1], target[2],
         truth[0], truth[1], truth[2], Sec(t0));
  fflush(stdout);
  double lambda = 1e-3;
  double lmMu = -1, lmNu = 2;
  int const maxIters = std::getenv("ITERS") ? std::atoi(std::getenv("ITERS")) : 12;
  auto fdCheck = [&](V3 v0, std::array<V3, 3> const& J) {
    double const h = 1e-4;
    for (int j = 0; j < 3; ++j) {
      V3 vp = v0, vm = v0;
      vp[j] += h;
      vm[j] -= h;
      V3 cp = Simulate(vp, nullptr, nullptr, nullptr), cm = Simulate(vm, nullptr, nullptr, nullptr);
      for (int k = 0; k < 3; ++k) {
        double fd = (cp[k] - cm[k]) / (2 * h);
        printf("FD dC%d/dV%d analytic %.6e fd %.6e relErr %.2e\n", k, j, J[k][j], fd,
               std::abs(J[k][j] - fd) / std::max(std::abs(fd), 1e-12));
      }
    }
    fflush(stdout);
  };
  for (int it = it0;; ++it) {
    t0 = std::chrono::steady_clock::now();
    std::vector<StateHandle> pre, post;
    int nc = 0;
    char path[512];
    std::snprintf(path, sizeof path, "%s/iter%02d.txt", dir.c_str(), it);
    V3 const c = Simulate(v, &pre, &post, path, &nc);
    double const fwd = Sec(t0);
    double const L = Loss(c, target);
    auto t1 = std::chrono::steady_clock::now();
    auto const J = Jacobian(pre, post);
    double const bwd = Sec(t1);
    for (auto s : pre) _scene->ReleaseState(s);
    for (auto s : post) _scene->ReleaseState(s);
    V3 r{c[0] - target[0], c[1] - target[1], c[2] - target[2]};
    V3 g{};
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) g[j] += 2 * J[k][j] * r[k];
    double const gn = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
    printf("ITER %d v %.17g %.17g %.17g c %.6f %.6f %.6f loss %.6e dist %.3e m grad %.4e fwd %.1fs bwd %.1fs notConv %d\n",
           it, v[0], v[1], v[2], c[0], c[1], c[2], L, std::sqrt(L), gn, fwd, bwd, nc);
    printf("J %.5e %.5e %.5e | %.5e %.5e %.5e | %.5e %.5e %.5e\n", J[0][0], J[0][1], J[0][2], J[1][0], J[1][1],
           J[1][2], J[2][0], J[2][1], J[2][2]);
    fflush(stdout);
    bool const last = it == maxIters || std::sqrt(L) < 1e-5;
    if (((it == 0 && it0 == 0) || last) && std::getenv("FD")) fdCheck(v, J);
    if (last) break;
    double const cap = std::getenv("TRUST") ? std::atof(std::getenv("TRUST")) : 0.15;
    double const reg = (std::getenv("REG") ? std::atof(std::getenv("REG")) : 0.0) * std::pow(std::getenv("REGDECAY") ? std::atof(std::getenv("REGDECAY")) : 1.0, it - it0);
    V3 const vref{0.6, 0.0, 0.0};  // plausible launch: forward, no sideways component
    double JtJ[3][3];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        double s = 0;
        for (int k = 0; k < 3; ++k) s += J[k][a] * J[k][b];
        JtJ[a][b] = s + (a == b ? reg : 0.0);
      }
    V3 gr = g;  // gradient of loss + reg |v - vref|^2, halved below
    for (int a = 0; a < 3; ++a) gr[a] = g[a] / 2 + reg * (v[a] - vref[a]);
    double const Lreg = L + reg * ((v[0] - vref[0]) * (v[0] - vref[0]) + (v[1] - vref[1]) * (v[1] - vref[1]) + (v[2] - vref[2]) * (v[2] - vref[2]));
    auto solve = [&](double mu) {
      double A[3][4];
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) A[a][b] = JtJ[a][b] + (a == b ? mu : 0.0);
        A[a][3] = -gr[a];
      }
      for (int p = 0; p < 3; ++p)
        for (int q = p + 1; q < 3; ++q) {
          double m = A[q][p] / A[p][p];
          for (int x = p; x < 4; ++x) A[q][x] -= m * A[p][x];
        }
      V3 d{};
      for (int p = 2; p >= 0; --p) {
        double s = A[p][3];
        for (int x = p + 1; x < 3; ++x) s -= A[p][x] * d[x];
        d[p] = s / A[p][p];
      }
      double const dn = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      if (dn > cap) for (auto& x : d) x *= cap / dn;
      return d;
    };
    bool const lm = std::getenv("LM") != nullptr;
    if (lm && lmMu < 0) {
      double mx = 0;
      for (int a = 0; a < 3; ++a) mx = std::max(mx, JtJ[a][a]);
      lmMu = 1e-3 * mx;
    }
    V3 d = solve(lm ? lmMu : lambda * 0);
    for (int tries = 0;; ++tries) {
      V3 vn{v[0] + d[0], v[1] + d[1], v[2] + d[2]};
      auto t2 = std::chrono::steady_clock::now();
      double const Lraw = Loss(Simulate(vn, nullptr, nullptr, nullptr), target);
      double const Ln = Lraw + reg * ((vn[0] - vref[0]) * (vn[0] - vref[0]) + (vn[1] - vref[1]) * (vn[1] - vref[1]) + (vn[2] - vref[2]) * (vn[2] - vref[2]));
      // Predicted decrease of the Gauss-Newton model: -(g.d) - d.JtJ.d / 2, with g the half-gradient.
      double pred = 0;
      for (int a = 0; a < 3; ++a) {
        pred -= 2 * gr[a] * d[a];
        for (int b = 0; b < 3; ++b) pred -= d[a] * JtJ[a][b] * d[b];
      }
      double const rho = (Lreg - Ln) / std::max(pred, 1e-30);
      printf("  try step %.5f %.5f %.5f loss %.6e rho %.2f mu %.2e (%.1fs)\n", d[0], d[1], d[2], Lraw, rho, lmMu, Sec(t2));
      fflush(stdout);
      if (Ln < Lreg) {
        v = vn;
        if (lm) {
          lmMu *= std::max(1.0 / 3.0, 1.0 - std::pow(2 * rho - 1, 3));
          lmNu = 2;
        }
        break;
      }
      if (lm) {
        lmMu *= lmNu;
        lmNu *= 2;
        d = solve(lmMu);
      } else {
        for (auto& x : d) x *= 0.5;
      }
      if (tries > 7) {
        printf("STALL\n");
        return;
      }
    }
  }
}

// One forward run of the hidden launch for rendering. A starts APPROACH seconds (default 0.4) back along
// its launch, so the hit is the same as in Run, and the run continues POST seconds (default 0.5) after
// the original start. Frames of both bunnies' nodes are written to REC_DIR/forward.txt every step.
TEST_F(BunnyOnBunny, Forward) {
  V3 const v{0.8, 0.12, -0.08};
  double const approach = std::getenv("APPROACH") ? std::atof(std::getenv("APPROACH")) : 0.4;
  double const post = std::getenv("POST") ? std::atof(std::getenv("POST")) : 0.5;
  _offsetA = Real3{real(-v[0] * approach), real(-v[1] * approach), real(-v[2] * approach)};
  Build();
  kSteps = int(std::lround((approach + post) / double(kStep)));
  std::string const dir = std::getenv("REC_DIR") ? std::getenv("REC_DIR") : ".";
  auto t0 = std::chrono::steady_clock::now();
  int nc = 0;
  V3 const c = Simulate(v, nullptr, nullptr, (dir + "/forward.txt").c_str(), &nc);
  printf("FORWARD steps %d centroidB %.6f %.6f %.6f notConv %d %.1fs\n", kSteps, c[0], c[1], c[2], nc, Sec(t0));
}

// Probes the forward map around V0: reproducibility, a 1D scan, and FD of the Jacobian at several steps.
TEST_F(BunnyOnBunny, Probe) {
  Build();
  if (char const* st = std::getenv("STEPS")) kSteps = std::atoi(st);
  V3 v{};
  std::sscanf(std::getenv("V0"), "%lf %lf %lf", &v[0], &v[1], &v[2]);
  V3 const target = Simulate(V3{0.8, 0.12, -0.08}, nullptr, nullptr, nullptr);
  auto show = [&](char const* l, V3 c) {
    printf("PROBE %s c %.7f %.7f %.7f dist %.4e\n", l, c[0], c[1], c[2], std::sqrt(Loss(c, target)));
    fflush(stdout);
  };
  if (std::getenv("SCAN_ONLY")) {
    for (int i = -8; i <= 8; ++i) {
      double t = i * (std::getenv("SCANSTEP") ? std::atof(std::getenv("SCANSTEP")) : 2.5e-4);
      V3 c = Simulate(V3{v[0], v[1] + t, v[2]}, nullptr, nullptr, nullptr);
      printf("SCAN dvy %+.5f c %.7f %.7f %.7f dist %.4e\n", t, c[0], c[1], c[2], std::sqrt(Loss(c, target)));
      fflush(stdout);
    }
    return;
  }
  show("plain1", Simulate(v, nullptr, nullptr, nullptr));
  show("plain2", Simulate(v, nullptr, nullptr, nullptr));
  std::vector<StateHandle> pre, post;
  show("captured", Simulate(v, &pre, &post, nullptr));
  auto const J = Jacobian(pre, post);
  for (auto s : pre) _scene->ReleaseState(s);
  for (auto s : post) _scene->ReleaseState(s);
  show("plain3", Simulate(v, nullptr, nullptr, nullptr));
  int const j0 = std::getenv("FDCOL") ? std::atoi(std::getenv("FDCOL")) : 0;
  int const j1 = std::getenv("FDCOL") ? j0 + 1 : 3;
  for (int j = j0; j < j1; ++j) {
    std::vector<double> hs{1e-3, 1e-4, 1e-5, 1e-6};
    if (std::getenv("FDH")) hs = {std::atof(std::getenv("FDH"))};
    for (double h : hs) {
      V3 vp = v, vm = v;
      vp[j] += h;
      vm[j] -= h;
      V3 cp = Simulate(vp, nullptr, nullptr, nullptr), cm = Simulate(vm, nullptr, nullptr, nullptr);
      for (int k = 0; k < 3; ++k)
        printf("FDP dC%d/dV%d h %.0e analytic %.6e fd %.6e relErr %.2e\n", k, j, h, J[k][j],
               (cp[k] - cm[k]) / (2 * h), std::abs(J[k][j] - (cp[k] - cm[k]) / (2 * h)) / std::abs((cp[k] - cm[k]) / (2 * h)));
      fflush(stdout);
    }
  }
  for (int i = -8; i <= 8; ++i) {
    double t = i * (std::getenv("SCANSTEP") ? std::atof(std::getenv("SCANSTEP")) : 2.5e-4);
    int const sd = std::getenv("SCANDIR") ? std::atoi(std::getenv("SCANDIR")) : 1;
    V3 vt = v;
    vt[sd] += t;
    V3 c = Simulate(vt, nullptr, nullptr, nullptr);
    printf("SCAN dvy %+.5f c %.7f %.7f %.7f dist %.4e\n", t, c[0], c[1], c[2], std::sqrt(Loss(c, target)));
    fflush(stdout);
  }
}
#endif // MOCHI_USE_DOUBLE_PRECISION
