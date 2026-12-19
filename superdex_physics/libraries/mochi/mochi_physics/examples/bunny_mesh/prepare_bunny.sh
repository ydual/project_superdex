#!/bin/sh
# Builds the Stanford bunny tet meshes used by BunnyPool and BunnyOnBunny from the original scan.
#
#   prepare_bunny.sh [out_dir] [bunny.tar.gz]
#
# out_dir defaults to ../data (examples/data, which git ignores). The scan is downloaded from the
# Stanford 3D Scanning Repository unless a local copy of bunny.tar.gz is given. The mesh itself is
# not in the repository: see the repository's terms at https://graphics.stanford.edu/data/3Dscanrep/.
#
# Steps: bun_zipper.ply (35,947 vertices, with 5 scan holes) -> mesh_repair.py (drop degenerate and
# duplicate faces, keep the largest component, fan-fill the holes, orient outward) -> decimate
# (quadric edge collapse to 3,000 vertices) -> tetrahedralize (voxel tets on an h grid, boundary
# nodes snapped onto the surface, plus the 3,000-vertex surface embedded in the tets for drawing).
#
#   out_dir/pool/tet.txt            BunnyPool: closed full-resolution surface, h = 11.5 mm
#                                   (1,095 nodes, 4,146 tets)
#   out_dir/bunny_on_bunny/tet.txt  BunnyOnBunny: 3,000-vertex surface, h = 8 mm
#                                   (2,634 nodes, 11,154 tets)
#
# Needs curl, tar, python3 and a C++17 compiler (c++). The SHA-256 sums the meshes had when the
# experiments were run are checked at the end.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../data}
tarball=${2:-}
url=https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz

mkdir -p "$out/scan" "$out/tools" "$out/pool" "$out/bunny_on_bunny"
out=$(cd "$out" && pwd)

if [ -z "$tarball" ]; then
  tarball=$out/scan/bunny.tar.gz
  [ -f "$tarball" ] || curl -sSfL -o "$tarball" "$url"
fi
tar xzf "$tarball" -C "$out/scan" bunny/reconstruction/bun_zipper.ply
scan=$out/scan/bunny/reconstruction/bun_zipper.ply

c++ -O2 -std=c++17 -o "$out/tools/decimate" "$here/decimate.cpp"
c++ -O2 -std=c++17 -o "$out/tools/tetrahedralize" "$here/tetrahedralize.cpp"

python3 -I "$here/mesh_repair.py" "$scan" "$out/scan/closed.ply"
"$out/tools/decimate" "$out/scan/closed.ply" "$out/scan/dec3k.ply" 3000
"$out/tools/tetrahedralize" "$out/scan/closed.ply" "$out/scan/dec3k.ply" 0.0115 "$out/pool"
"$out/tools/tetrahedralize" "$out/scan/dec3k.ply" "$out/scan/dec3k.ply" 0.008 "$out/bunny_on_bunny"

check() {
  sum=$(shasum -a 256 "$1" | cut -d' ' -f1)
  if [ "$sum" = "$2" ]; then echo "OK        $1"; else echo "DIFFERENT $1 (sha256 $sum)"; fi
}
check "$scan" b1acc63bece78444aa2e15bdcc72371a201279b98c6f5d4b74c993d02f0566fe
check "$out/scan/closed.ply" 85161ad31b0e4852af1ada373a80c4799a6adf64d526b6d126c6de3fa47cb05f
check "$out/scan/dec3k.ply" 9ae421b51187741f14963fc8376ed783701e33cb6ea1649f50a8c9f749ece941
check "$out/pool/tet.txt" 1e2eca923c5488ce6f8b916eca19d9cf3ac5f0fffa4720ba1f4df9d93f157522
check "$out/bunny_on_bunny/tet.txt" 210ac641b35e0eb0475a6fbec66ce637bc549f9b46a9c5c8c4fd693736c2f11b
