#!/bin/sh
# Runs the experiments of examples/README.md, one at a time, with the settings their published
# numbers came from. Each run writes <out>/<name>.log and, where it records frames, <out>/<name>/.
#
#   run_experiments.sh <mochi_physics_examples> [group|name ...]
#
# Groups: scenes (the deformable-contact example scenes, ~10 min in all), pool (Throw Bunny,
# ~2 h), bunny_on_bunny (~1 h), all (the default). A name runs one experiment; --list prints them.
#
# Environment: OUT (default ./runs), DATA (the prepare_bunny.sh output, default ../data next to this
# script), THREADS (worker threads, default 8; the bunny-on-bunny runs use 0, the library's
# default, as when their numbers were measured).
set -eu

[ $# -ge 1 ] || { sed -n '2,12p' "$0"; exit 2; }
bin=$1
shift
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-$PWD/runs}
data=${DATA:-$here/../data}
threads=${THREADS:-8}
pool_tet=$data/pool/tet.txt
bob_tet=$data/bunny_on_bunny/tet.txt

# name|group|gtest filter|environment
experiments() {
  cat <<EOF
trampoline|scenes|DeformableContact.Trampoline|VELFRIC=1 STEPS=300 REC_EVERY=2 EXACTFRIC=1
stack_hold|scenes|DeformableContact.Stack|NBLOCKS=2 SLOPE=0.15 MU=0.5 STEPS=200 REC_EVERY=1 EXACTFRIC=1
stack_slide|scenes|DeformableContact.Stack|NBLOCKS=2 SLOPE=0.15 MU=0.1 STEPS=200 REC_EVERY=1 EXACTFRIC=1 NLMAXIT=150
cup|scenes|DeformableContact.Cup|PEN=1e7 STEPS=300 REC_EVERY=2 EXACTFRIC=1
drape|scenes|DeformableContact.Drape|NOSELF=1 ST=3e-3 SE=1e5 DT=0.002 STEPS=750 REC_EVERY=5 EXACTFRIC=1
drape_pc|scenes|DeformableContact.Drape|NC=60 NOSELF=1 PCSELF=1 SHELLR=0.7 ST=3e-3 SE=1e5 DT=0.002 STEPS=750 REC_EVERY=5 GAPCHECK=1 GAPREST=0.13 GAPLOW=0.002 EXACTFRIC=1
softc|scenes|DeformableContact.SoftC|PEN=1e10 STEPS=300 REC_EVERY=2 GAPCHECK=1 EXACTFRIC=1
ribbon|scenes|DeformableContact.Ribbon|NOSELF=1 NOCLOTHIMLS=1 PCSELF=1 SHELLR=0.7 RNL=160 RNW=8 STEPS=600 REC_EVERY=4 GAPCHECK=1 GAPLOW=0.002 EXACTFRIC=1
pool_stiff_fd|pool|BunnyPool.Run|DIRECT=1 FD=1 FD_ONLY=1 TRUTH=1.8,0,-0.2 V0=1.0,0,0.2
pool_stiff_lbfgs|pool|BunnyPool.Run|DIRECT=1 ITERS=15 TRUTH=1.8,0,-0.2 V0=1.0,0,0.2
pool_stiff_lm|pool|BunnyPool.RunLM|DIRECT=1 ITERS=15 TRUTH=1.8,0,-0.2 V0=1.0,0,0.2
pool_stiff_anchor_fd|pool|BunnyPool.Run|EP=1 DIRECT=1 FD=1 FD_ONLY=1 TRUTH=1.8,0,-0.2 V0=1.0,0,0.2
pool_stiff_anchor_lbfgs|pool|BunnyPool.Run|EP=1 DIRECT=1 ITERS=15 TRUTH=1.8,0,-0.2 V0=1.0,0,0.2
pool_soft_fd|pool|BunnyPool.Run|E=2e4 DIRECT=1 FD=1 FD_ONLY=1 TRUTH=1.8,0,-0.2 V0=1.0,0,0.2
pool_soft_lm|pool|BunnyPool.RunLM|E=2e4 FIXVY=1 DIRECT=1 ITERS=15 TRUTH=1.8,0,-0.2 V0=1.0,0,0.2
pool_soft_lbfgs|pool|BunnyPool.Run|E=2e4 FIXVY=1 MAXSTEP=0.5 DIRECT=1 ITERS=15 TRUTH=1.8,0,-0.2 V0=1.0,0,0.2
pool_soft_lbfgs_imls75|pool|BunnyPool.Run|E=2e4 IMLSR=0.075 FIXVY=1 MAXSTEP=0.5 DIRECT=1 ITERS=15 TRUTH=1.8,0,-0.2 V0=1.0,0,0.2
pool_soft_anchor_fd|pool|BunnyPool.Run|EP=1 E=2e4 DIRECT=1 FD=1 FD_ONLY=1 TRUTH=1.8,0,-0.2 V0=1.0,0,0.2
pool_soft_anchor_lm|pool|BunnyPool.RunLM|EP=1 E=2e4 FIXVY=1 TRUST=0.3 DIRECT=1 ITERS=15 TRUTH=1.8,0,-0.2 V0=1.4,0,-0.4
pool_teaser_lm|pool|BunnyPool.RunLM|SAME_FACING=1 EP=1 E=2e4 FIXVY=1 TRUST=0.3 DIRECT=1 ITERS=15 TRUTH=1.8,0,-0.2 V0=1.4,0,-0.4
pool_teaser|pool|BunnyPool.Forward|SAME_FACING=1 EP=1 E=2e4 REC_EVERY=1 V0=1.8,0,-0.2
bob_velocity_r25_lm|bunny_on_bunny|BunnyOnBunny.Run|THREADS=0 LM=1 IMLSR=0.025 FD=1
bob_anchor_r40_lm|bunny_on_bunny|BunnyOnBunny.Run|THREADS=0 EP=1 LM=1 IMLSR=0.04 REG=3e-4 REGDECAY=0.4 ITERS=15 FD=1
bob_forward|bunny_on_bunny|BunnyOnBunny.Forward|THREADS=0 IMLSR=0.025
EOF
}

if [ "${1:-}" = --list ]; then experiments | cut -d'|' -f1,2 | tr '|' ' '; exit 0; fi
[ $# -ge 1 ] || set -- all

run() {
  name=$1 group=$2 filter=$3 vars=$4
  case $group in
    pool) tet=$pool_tet ;;
    bunny_on_bunny) tet=$bob_tet ;;
    *) tet= ;;
  esac
  if [ -n "$tet" ] && [ ! -f "$tet" ]; then
    echo "$name: missing $tet (run bunny_mesh/prepare_bunny.sh first)" >&2
    return 1
  fi
  mkdir -p "$out/$name"
  echo "$name: $filter $vars"
  (
    export THREADS="$threads" REC_DIR="$out/$name" NAME="$name" BUNNY_TET="$tet"
    # Velocities are written with commas above; the drivers read them space-separated.
    for kv in $vars; do
      export "${kv%%=*}=$(echo "${kv#*=}" | tr ',' ' ')"
    done
    exec "$bin" --gtest_filter="$filter"
  ) > "$out/$name.log" 2>&1 || true
  grep -E '^(SUMMARY|SELFSUMMARY|TARGET|FORWARD|STALL)' "$out/$name.log" || true
  grep -E '^ITER' "$out/$name.log" | tail -1 || true
}

experiments | while IFS='|' read -r name group filter vars; do
  for want in "$@"; do
    if [ "$want" = all ] || [ "$want" = "$group" ] || [ "$want" = "$name" ]; then
      run "$name" "$group" "$filter" "$vars"
      break
    fi
  done
done
