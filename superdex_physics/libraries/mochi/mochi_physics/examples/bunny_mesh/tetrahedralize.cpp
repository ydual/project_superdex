// Voxel tetrahedralization of a triangle surface (generalized winding number), boundary snapping,
// and barycentric embedding of a render surface. Usage: tetrahedralize in.ply render.ply h out_dir
// Writes out_dir/tet.txt ("numNodes numTets", node coordinates, tets) and out_dir/embed.txt (per
// render vertex: its tet and barycentric weights, then the render triangles).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <queue>
#include <sstream>
#include <string>
#include <vector>
using V = std::array<double, 3>;
static V operator-(V a, V b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
static V operator+(V a, V b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
static V operator*(V a, double s) { return {a[0]*s, a[1]*s, a[2]*s}; }
static double dot(V a, V b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
static V cross(V a, V b) { return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]}; }
static double norm(V a) { return std::sqrt(dot(a, a)); }
struct Mesh { std::vector<V> v; std::vector<std::array<int,3>> f; };
static Mesh ReadPly(const char* path) {
  std::ifstream in(path); std::string line; int nv = 0, nf = 0, nprop = 0; bool inVertex = false;
  while (std::getline(in, line)) {
    std::istringstream ss(line); std::string w; ss >> w;
    if (w == "element") { std::string t; int n; ss >> t >> n; if (t == "vertex") { nv = n; inVertex = true; } else { nf = n; inVertex = false; } }
    else if (w == "property" && inVertex) nprop++;
    else if (w == "end_header") break;
  }
  Mesh m;
  for (int i = 0; i < nv; i++) { std::getline(in, line); std::istringstream ss(line); V p; ss >> p[0] >> p[1] >> p[2]; m.v.push_back(p); }
  for (int i = 0; i < nf; i++) { std::getline(in, line); std::istringstream ss(line); int c, a, b, d; ss >> c >> a >> b >> d; m.f.push_back({a, b, d}); }
  return m;
}
static double Winding(const Mesh& m, V x) {
  double w = 0;
  for (auto& f : m.f) {
    V a = m.v[f[0]] - x, b = m.v[f[1]] - x, c = m.v[f[2]] - x;
    double la = norm(a), lb = norm(b), lc = norm(c);
    double num = dot(a, cross(b, c));
    double den = la*lb*lc + dot(a,b)*lc + dot(b,c)*la + dot(c,a)*lb;
    w += 2 * std::atan2(num, den);
  }
  return w / (4 * M_PI);
}
static V ClosestOnTri(V p, V a, V b, V c) {
  V ab = b-a, ac = c-a, ap = p-a; double d1 = dot(ab,ap), d2 = dot(ac,ap);
  if (d1 <= 0 && d2 <= 0) return a;
  V bp = p-b; double d3 = dot(ab,bp), d4 = dot(ac,bp); if (d3 >= 0 && d4 <= d3) return b;
  double vc = d1*d4 - d3*d2; if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + ab*(d1/(d1-d3));
  V cp = p-c; double d5 = dot(ab,cp), d6 = dot(ac,cp); if (d6 >= 0 && d5 <= d6) return c;
  double vb = d5*d2 - d1*d6; if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + ac*(d2/(d2-d6));
  double va = d3*d6 - d5*d4; if (va <= 0 && (d4-d3) >= 0 && (d5-d6) >= 0) return b + (c-b)*((d4-d3)/((d4-d3)+(d5-d6)));
  double den = 1/(va+vb+vc); return a + ab*(vb*den) + ac*(vc*den);
}
static double Vol(V a, V b, V c, V d) { return dot(cross(b-a, c-a), d-a) / 6; }
int main(int argc, char** argv) {
  Mesh s = ReadPly(argv[1]), r = ReadPly(argv[2]); double h = atof(argv[3]); std::string out = argv[4];
  // Frame: y up, feet at y = 0, centered in x and z (bounding box of the surface).
  V lo = s.v[0], hi = s.v[0];
  for (auto& p : s.v) for (int k = 0; k < 3; k++) { lo[k] = std::min(lo[k], p[k]); hi[k] = std::max(hi[k], p[k]); }
  V shift = {-(lo[0]+hi[0])/2, -lo[1], -(lo[2]+hi[2])/2};
  for (auto& p : s.v) p = p + shift; for (auto& p : r.v) p = p + shift;
  lo = lo + shift; hi = hi + shift;
  V g0 = lo - V{h, h, h}; int n[3]; for (int k = 0; k < 3; k++) n[k] = (int)std::ceil((hi[k]-lo[k])/h) + 2;
  auto cid = [&](int i, int j, int k) { return i + n[0]*(j + n[1]*k); };
  std::vector<char> in(n[0]*n[1]*n[2], 0);
  for (int k = 0; k < n[2]; k++) for (int j = 0; j < n[1]; j++) for (int i = 0; i < n[0]; i++)
  {
    // Conservative occupancy, so that thin parts (the ears) keep a layer of cells: any of the
    // center and 8 inner subsamples inside.
    bool inside = Winding(s, g0 + V{i+0.5, j+0.5, k+0.5}*h) > 0.5;
    for (int q = 0; q < 8 && !inside; q++)
      inside = Winding(s, g0 + V{i+0.5+((q&1)?0.3:-0.3), j+0.5+((q&2)?0.3:-0.3), k+0.5+((q&4)?0.3:-0.3)}*h) > 0.5;
    in[cid(i,j,k)] = inside;
  }
  // Largest face-connected component.
  std::vector<int> comp(in.size(), -1); int best = -1, bestSize = 0, nc = 0;
  for (size_t c0 = 0; c0 < in.size(); c0++) if (in[c0] && comp[c0] < 0) {
    int size = 0; std::queue<int> q; q.push(c0); comp[c0] = nc;
    while (!q.empty()) { int c = q.front(); q.pop(); size++; int i = c % n[0], j = (c / n[0]) % n[1], k = c / (n[0]*n[1]);
      int nb[6][3] = {{i-1,j,k},{i+1,j,k},{i,j-1,k},{i,j+1,k},{i,j,k-1},{i,j,k+1}};
      for (auto& b : nb) { if (b[0]<0||b[1]<0||b[2]<0||b[0]>=n[0]||b[1]>=n[1]||b[2]>=n[2]) continue; int d = cid(b[0],b[1],b[2]); if (in[d] && comp[d] < 0) { comp[d] = nc; q.push(d); } } }
    if (size > bestSize) { bestSize = size; best = nc; } nc++;
  }
  std::vector<int> node((n[0]+1)*(n[1]+1)*(n[2]+1), -1); std::vector<V> X; std::vector<std::array<int,4>> T; std::vector<int> tetCell;
  auto gid = [&](int i, int j, int k) { return i + (n[0]+1)*(j + (n[1]+1)*k); };
  const int orders[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
  for (int k = 0; k < n[2]; k++) for (int j = 0; j < n[1]; j++) for (int i = 0; i < n[0]; i++) {
    int c = cid(i,j,k); if (!in[c] || comp[c] != best) continue;
    for (auto& o : orders) { int cc[3] = {i,j,k}; std::array<int,4> t;
      for (int s2 = 0; s2 < 4; s2++) { if (s2) cc[o[s2-1]]++; int& nd = node[gid(cc[0],cc[1],cc[2])]; if (nd < 0) { nd = X.size(); X.push_back(g0 + V{(double)cc[0],(double)cc[1],(double)cc[2]}*h); } t[s2] = nd; }
      if (Vol(X[t[0]],X[t[1]],X[t[2]],X[t[3]]) < 0) std::swap(t[2], t[3]);
      T.push_back(t); tetCell.push_back(c); }
  }
  // Boundary faces -> boundary nodes.
  std::map<std::array<int,3>, int> faceCount;
  for (auto& t : T) { int fs[4][3] = {{t[0],t[1],t[2]},{t[0],t[1],t[3]},{t[0],t[2],t[3]},{t[1],t[2],t[3]}};
    for (auto& f : fs) { std::array<int,3> key = {f[0],f[1],f[2]}; std::sort(key.begin(), key.end()); faceCount[key]++; } }
  std::vector<char> bnd(X.size(), 0); for (auto& [key, cnt] : faceCount) if (cnt == 1) for (int q : key) bnd[q] = 1;
  std::vector<double> vol0(T.size()); for (size_t t = 0; t < T.size(); t++) vol0[t] = Vol(X[T[t][0]],X[T[t][1]],X[T[t][2]],X[T[t][3]]);
  // Snap boundary nodes onto the surface, then undo snaps that flatten or invert tetrahedra.
  std::vector<V> X0 = X; int snapped = 0;
  for (size_t q = 0; q < X.size(); q++) if (bnd[q]) {
    V best2 = X[q]; double bd = 1e9;
    for (auto& f : s.f) { V cp = ClosestOnTri(X[q], s.v[f[0]], s.v[f[1]], s.v[f[2]]); double d = norm(cp - X[q]); if (d < bd) { bd = d; best2 = cp; } }
    if (bd < 0.75*h) { X[q] = best2; snapped++; }
  }
  for (int it = 0; it < 20; it++) { int bad = 0;
    for (size_t t = 0; t < T.size(); t++) { double v = Vol(X[T[t][0]],X[T[t][1]],X[T[t][2]],X[T[t][3]]);
      if (v < 0.2*vol0[t]) { bad++; for (int q : T[t]) if (X[q] != X0[q]) { X[q] = X0[q]; snapped--; } } }
    if (!bad) break; }
  double minRatio = 1e9; for (size_t t = 0; t < T.size(); t++) minRatio = std::min(minRatio, Vol(X[T[t][0]],X[T[t][1]],X[T[t][2]],X[T[t][3]])/vol0[t]);
  // Embed the render surface: per vertex, the tet with the largest minimal barycentric coordinate among the cells around it.
  std::vector<std::vector<int>> cellTets(in.size()); for (size_t t = 0; t < T.size(); t++) cellTets[tetCell[t]].push_back(t);
  std::ofstream em(out + "/embed.txt"); em << r.v.size() << " " << r.f.size() << "\n";
  double worst = 0, maxShift = 0, sumShift = 0; int clamped = 0;
  for (auto& p : r.v) { int ci = (int)((p[0]-g0[0])/h), cj = (int)((p[1]-g0[1])/h), ck = (int)((p[2]-g0[2])/h);
    int bt = -1; double bm = -1e9; std::array<double,4> bw{};
    for (int rad = 1; rad <= 3 && bm < -0.5; rad++)
    for (int dk = -rad; dk <= rad; dk++) for (int dj = -rad; dj <= rad; dj++) for (int di = -rad; di <= rad; di++) {
      int i = ci+di, j = cj+dj, k = ck+dk; if (i<0||j<0||k<0||i>=n[0]||j>=n[1]||k>=n[2]) continue;
      for (int t : cellTets[cid(i,j,k)]) { auto& tt = T[t]; double V0 = Vol(X[tt[0]],X[tt[1]],X[tt[2]],X[tt[3]]);
        std::array<double,4> w = {Vol(p,X[tt[1]],X[tt[2]],X[tt[3]])/V0, Vol(X[tt[0]],p,X[tt[2]],X[tt[3]])/V0, Vol(X[tt[0]],X[tt[1]],p,X[tt[3]])/V0, Vol(X[tt[0]],X[tt[1]],X[tt[2]],p)/V0};
        double mn = std::min(std::min(w[0],w[1]),std::min(w[2],w[3])); if (mn > bm) { bm = mn; bt = t; bw = w; } } }
    worst = std::min(worst, bm);
    // Clamp into the tet, so no vertex is extrapolated, and record how far that moves it.
    if (bm < 0) { double sum = 0; for (double& w : bw) { w = std::max(w, 0.0); sum += w; } for (double& w : bw) w /= sum;
      auto& tt = T[bt]; V q = X[tt[0]]*bw[0] + X[tt[1]]*bw[1] + X[tt[2]]*bw[2] + X[tt[3]]*bw[3];
      clamped++; maxShift = std::max(maxShift, norm(q - p)); sumShift += norm(q - p); }
    em << bt; for (double w : bw) em << " " << w; em << "\n"; }
  printf("clamped %d of %zu render vertices, shift max %.2f mm, mean %.2f mm\n", clamped, r.v.size(), maxShift*1e3, clamped ? sumShift/clamped*1e3 : 0.0);
  for (auto& f : r.f) em << f[0] << " " << f[1] << " " << f[2] << "\n";
  std::ofstream tm(out + "/tet.txt"); tm << X.size() << " " << T.size() << "\n"; tm.precision(9);
  for (auto& p : X) tm << p[0] << " " << p[1] << " " << p[2] << "\n";
  for (auto& t : T) tm << t[0] << " " << t[1] << " " << t[2] << " " << t[3] << "\n";
  int nb = 0; for (char b : bnd) nb += b;
  printf("grid %dx%dx%d cells %d comps %d nodes %zu tets %zu boundaryNodes %d snapped %d minVolRatio %.3f embedWorstBary %.3f bbox %.4f %.4f %.4f\n",
    n[0],n[1],n[2],bestSize,nc,X.size(),T.size(),nb,snapped,minRatio,worst,hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]);
}
