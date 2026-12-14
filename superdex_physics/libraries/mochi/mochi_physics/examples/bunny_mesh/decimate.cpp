// Quadric edge-collapse decimation of a closed manifold triangle mesh, keeping it manifold: a
// collapse is rejected if the two endpoints share more than the two opposite vertices (link
// condition), or if it flips or nearly degenerates a remaining face. Usage: decimate in.ply out.ply
// targetVerts. Reads and writes the ASCII PLY of mesh_repair.py.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <vector>
using V3 = std::array<double, 3>;
using Q = std::array<double, 10>;
static V3 sub(V3 a, V3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
static V3 cross(V3 a, V3 b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
static double dot(V3 a, V3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static double norm(V3 a) { return std::sqrt(dot(a, a)); }
static double qerr(Q const& q, V3 v) {
  double x = v[0], y = v[1], z = v[2];
  return q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y +
      2 * q[5] * y * z + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9];
}
int main(int argc, char** argv) {
  std::ifstream in(argv[1]);
  std::string line;
  int nv = 0, nf = 0;
  while (std::getline(in, line) && line != "end_header") {
    std::istringstream s(line);
    std::string a, b;
    s >> a >> b;
    if (a == "element" && b == "vertex") s >> nv;
    if (a == "element" && b == "face") s >> nf;
  }
  std::vector<V3> X(nv);
  for (auto& x : X) in >> x[0] >> x[1] >> x[2];
  std::vector<std::array<int, 3>> F(nf);
  for (auto& f : F) {
    int k;
    in >> k >> f[0] >> f[1] >> f[2];
  }
  int target = atoi(argv[3]);
  std::vector<bool> faceAlive(nf, true), vertAlive(nv, true);
  std::vector<std::set<int>> vf(nv);
  for (int i = 0; i < nf; ++i)
    for (int v : F[i]) vf[v].insert(i);
  std::vector<Q> qs(nv, Q{});
  for (int i = 0; i < nf; ++i) {
    V3 n = cross(sub(X[F[i][1]], X[F[i][0]]), sub(X[F[i][2]], X[F[i][0]]));
    double l = norm(n);
    if (l == 0) continue;
    n = {n[0] / l, n[1] / l, n[2] / l};
    double d = -dot(n, X[F[i][0]]), a = n[0], b = n[1], c = n[2];
    Q q{a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d};
    for (int v : F[i])
      for (int k = 0; k < 10; ++k) qs[v][k] += q[k] * l;  // area-weighted
  }
  auto neighbors = [&](int v) {
    std::set<int> s;
    for (int f : vf[v])
      for (int u : F[f])
        if (u != v) s.insert(u);
    return s;
  };
  struct Item {
    double cost;
    int a, b, va, vb;
    bool operator<(Item const& o) const { return cost > o.cost; }
  };
  std::vector<int> version(nv, 0);
  std::priority_queue<Item> heap;
  auto best = [&](int a, int b, V3& pos) {
    Q q;
    for (int k = 0; k < 10; ++k) q[k] = qs[a][k] + qs[b][k];
    V3 mid{(X[a][0] + X[b][0]) / 2, (X[a][1] + X[b][1]) / 2, (X[a][2] + X[b][2]) / 2};
    V3 cand[3] = {X[a], X[b], mid};
    double bc = 1e300;
    for (auto& c : cand) {
      double e = qerr(q, c);
      if (e < bc) bc = e, pos = c;
    }
    return bc;
  };
  auto push = [&](int a, int b) {
    V3 p;
    double c = best(a, b, p);
    heap.push({c, a, b, version[a], version[b]});
  };
  for (int i = 0; i < nf; ++i)
    for (int k = 0; k < 3; ++k)
      if (F[i][k] < F[i][(k + 1) % 3]) push(F[i][k], F[i][(k + 1) % 3]);
  // Edges with the larger index first appear once from the other face, which pushes them too.
  for (int i = 0; i < nf; ++i)
    for (int k = 0; k < 3; ++k)
      if (F[i][k] > F[i][(k + 1) % 3]) push(F[i][(k + 1) % 3], F[i][k]);
  int alive = nv;
  while (alive > target && !heap.empty()) {
    Item it = heap.top();
    heap.pop();
    int a = it.a, b = it.b;
    if (!vertAlive[a] || !vertAlive[b] || version[a] != it.va || version[b] != it.vb) continue;
    std::set<int> shared;
    for (int f : vf[a])
      if (vf[b].count(f)) shared.insert(f);
    if (shared.size() != 2) continue;  // not an edge anymore, or non-manifold
    auto na = neighbors(a), nb = neighbors(b);
    int common = 0;
    for (int u : na)
      if (nb.count(u)) ++common;
    if (common != 2) continue;  // link condition
    if (na.size() <= 3 || nb.size() <= 3) continue;  // avoid tetrahedral pinches
    V3 p;
    best(a, b, p);
    bool ok = true;
    for (int v : {a, b})
      for (int f : vf[v]) {
        if (shared.count(f)) continue;
        std::array<V3, 3> P0, P1;
        for (int k = 0; k < 3; ++k) {
          P0[k] = X[F[f][k]];
          P1[k] = (F[f][k] == a || F[f][k] == b) ? p : X[F[f][k]];
        }
        V3 n0 = cross(sub(P0[1], P0[0]), sub(P0[2], P0[0]));
        V3 n1 = cross(sub(P1[1], P1[0]), sub(P1[2], P1[0]));
        double l0 = norm(n0), l1 = norm(n1);
        if (l1 < 1e-12 || dot(n0, n1) < 0.3 * l0 * l1) ok = false;
        // Reject slivers: area over longest edge squared.
        double e2 = 0;
        for (int k = 0; k < 3; ++k) e2 = std::max(e2, dot(sub(P1[k], P1[(k + 1) % 3]), sub(P1[k], P1[(k + 1) % 3])));
        if (l1 / e2 < 0.05) ok = false;
      }
    if (!ok) continue;
    // Collapse b into a.
    X[a] = p;
    for (int k = 0; k < 10; ++k) qs[a][k] += qs[b][k];
    for (int f : shared) {
      faceAlive[f] = false;
      for (int v : F[f]) vf[v].erase(f);
    }
    for (int f : vf[b]) {
      for (auto& v : F[f])
        if (v == b) v = a;
      vf[a].insert(f);
    }
    vf[b].clear();
    vertAlive[b] = false;
    --alive;
    ++version[a];
    ++version[b];
    for (int u : neighbors(a)) {
      ++version[u];
    }
    for (int u : neighbors(a)) {
      for (int w : neighbors(u)) push(std::min(u, w), std::max(u, w));
    }
  }
  std::vector<int> remap(nv, -1);
  int n = 0;
  for (int v = 0; v < nv; ++v)
    if (vertAlive[v] && !vf[v].empty()) remap[v] = n++;
  int m = 0;
  for (int i = 0; i < nf; ++i) m += faceAlive[i];
  std::ofstream o(argv[2]);
  o << "ply\nformat ascii 1.0\nelement vertex " << n
    << "\nproperty float x\nproperty float y\nproperty float z\nelement face " << m
    << "\nproperty list uchar int vertex_indices\nend_header\n";
  o.precision(8);
  for (int v = 0; v < nv; ++v)
    if (remap[v] >= 0) o << X[v][0] << " " << X[v][1] << " " << X[v][2] << "\n";
  for (int i = 0; i < nf; ++i)
    if (faceAlive[i])
      o << "3 " << remap[F[i][0]] << " " << remap[F[i][1]] << " " << remap[F[i][2]] << "\n";
  std::cerr << n << " verts, " << m << " faces\n";
}
