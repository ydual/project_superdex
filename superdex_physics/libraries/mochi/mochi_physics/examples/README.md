# Deformable-contact examples and differentiable bunny experiments

This folder reproduces the experiments run while developing deformable-deformable contact on IMLS
surfaces. It has three parts:

- **Contact scenes.** Cloth draped over a soft ball, without and with point-based cloth
  self-contact; a ball on a trampoline; soft balls in a soft box; soft blocks stacked on a slope; a
  soft C closing on itself; a ribbon piling into folds.
- **Bunny pool.** The "Throw Bunny" example of DiffIPC, Huang et al., *Differentiable solver for
  time-dependent deformation problems with contact*, ACM TOG 2024, Figure 1. The launch velocity of
  a soft bunny is optimized so that the bunny it hits on a frictional table stops at a target.
- **Bunny on bunny.** The same kind of launch optimization without gravity or a table.

Everything is built into one executable, `mochi_physics_examples`. Each experiment is a gtest
case, selected with `--gtest_filter`, and its parameters are environment variables.

| Path | Contents |
| --- | --- |
| `src/deformable_contact_examples.cpp` | `DeformableContact.{Drape,Trampoline,Cup,Stack,SoftC,Ribbon}` |
| `src/bunny_pool.cpp` | `BunnyPool.{Run,RunLM,Forward}`: L-BFGS, Levenberg-Marquardt, one forward run |
| `src/bunny_on_bunny.cpp` | `BunnyOnBunny.{Run,Probe,Forward}` |
| `src/replay_recorder.h` | frame recorder of the contact scenes (`REC_DIR`) |
| `bunny_mesh/` | `prepare_bunny.sh`: builds the two bunny tet meshes from the Stanford scan |
| `scripts/run_experiments.sh` | runs every experiment below with its published settings |

The Stanford bunny is not in the repository. Neither is any mesh made from it: `prepare_bunny.sh`
downloads the scan and rebuilds the meshes into `examples/data/`, which git ignores, like
`examples/runs/`.

## Build

The experiments need double precision and the test fixtures. The option `MOCHI_BUILD_EXAMPLES` is
off by default, and the executable is not registered with CTest, so ordinary builds and CI are
unaffected.

These commands were used on macOS (Apple silicon, Apple clang 21, CMake 4.4, Ninja). They are run
from `superdex_physics/libraries/mochi`; the two `..` paths point at the sibling libraries of this
repository.

```bash
cmake -S . -B build-examples -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMOCHI_USE_DOUBLE_PRECISION=ON -DMOCHI_BUILD_TESTS=ON -DMOCHI_BUILD_EXAMPLES=ON \
  -DMOCHI_BUILD_DEBUGGER=OFF -DMOCHI_USE_PYBIND=OFF \
  -DMOCHI_SIMPLE_REFLECTION_SOURCE_DIR=$PWD/../simple_reflection \
  -DMOCHI_IMGUIOS_SOURCE_DIR=$PWD/../imguios
ninja -C build-examples -j8 mochi_physics_examples
```

The bunny meshes need curl, tar, python3 and a C++17 compiler. Building them takes about 20 s:

```bash
sh mochi_physics/examples/bunny_mesh/prepare_bunny.sh
```

The script downloads `bunny.tar.gz` from the
[Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/). A second argument
can name a copy already downloaded. It then runs these steps on `bunny/reconstruction/bun_zipper.ply`
(35,947 vertices, 5 scan holes):

1. `mesh_repair.py` drops degenerate and duplicate faces, keeps the largest component, fills the
   holes with fans and orients the surface outward.
2. `decimate` collapses edges by quadric error down to 3,000 vertices, keeping the surface
   manifold.
3. `tetrahedralize` builds voxel tets inside the surface (generalized winding number), snaps
   boundary nodes onto it, and embeds the 3,000-vertex surface in the tets for drawing.

| Output | Used by | Built from | Voxel size | Nodes | Tets |
| --- | --- | --- | --- | --- | --- |
| `data/pool/tet.txt` | BunnyPool | closed full scan | 11.5 mm | 1,095 | 4,146 |
| `data/bunny_on_bunny/tet.txt` | BunnyOnBunny | 3,000-vertex surface | 8 mm | 2,634 | 11,154 |

The bunny is 15.5 cm long and 15.4 cm high, with its feet at y = 0. At the end the script compares
the SHA-256 of every intermediate file with the one the experiments used. On the machine above it
reproduces all of them exactly.

## Run

```bash
cd mochi_physics/examples
sh scripts/run_experiments.sh ../../build-examples/bin/mochi_physics_examples scenes
sh scripts/run_experiments.sh ../../build-examples/bin/mochi_physics_examples pool
sh scripts/run_experiments.sh ../../build-examples/bin/mochi_physics_examples bunny_on_bunny
sh scripts/run_experiments.sh ../../build-examples/bin/mochi_physics_examples drape_pc
sh scripts/run_experiments.sh ../../build-examples/bin/mochi_physics_examples --list
```

Each experiment writes `runs/<name>.log` and records frames to `runs/<name>/`. The script prints
the log's summary lines. One experiment can also be run by hand, for example:

```bash
EP=1 E=2e4 FIXVY=1 TRUST=0.3 DIRECT=1 ITERS=15 TRUTH="1.8 0 -0.2" V0="1.4 0 -0.4" THREADS=8 \
  BUNNY_TET=data/pool/tet.txt REC_DIR=runs/pool_soft_anchor_lm \
  ../../build-examples/bin/mochi_physics_examples --gtest_filter=BunnyPool.RunLM
```

`THREADS` is the number of worker threads. It is 8 everywhere except bunny on bunny, which used 0
(the library's default). A warning or error logged by the library does not stop a run. It is
printed as a `MOCHI WARNING` or `MOCHI ERROR` line, and counting those lines is how the "warnings"
below were counted. The bunny runs always print two warnings, one per bunny, because the voxel tet
mesh's boundary is not a closed surface. Nothing else warns.

## Contact scenes

All scenes use:

- **Time stepping:** backward Euler, Newton capped at 100 iterations (`NLMAXIT`; 150 in
  `stack_slide`), absolute tolerance `ABSTOL` = 1e-6, gravity 9.81 m/s².
- **Soft bodies:** Neo-Hookean, ν = 0.3, 1000 kg/m³. Each has an IMLS collider of radius 2.5 cells
  of its grid, with the library's default penalty unless `PEN` is set.
- **Cloth:** shells made with `ShellMaterialParamsFrom3dIsotropic` (ν = 0.3) and penalty 1e7
  (`SHELLPEN`). Each has an IMLS collider of radius 2.5 edges (`CLOTHH`); `NOCLOTHIMLS` turns it
  off. It also has point-cloud contact of radius `SHELLR` × edge (default 0.3).
  - `PCSELF` turns on point-based self-contact. Its exclusion ratio is `PCEXCL` (default 1.5).
  - `NOSELF` turns off IMLS self-contact.
- **Friction:** elasto-plastic anchor friction, unless `VELFRIC` asks for velocity-regularized
  friction. Between two bodies the coefficient is the geometric mean of their μ; the ground has
  μ = 0.5.
- **Friction Hessian:** `EXACTFRIC=1`, set for every scene by `run_experiments.sh`, gives Newton the
  exact Hessian of the friction saturation, still projected to PSD. Without it the library's default
  applies, the Hessian of a fitted quadratic, which needs more iterations here (see the results).
  The bunny runs always use the exact one.

Every run prints:

- `STEP` lines every 20 steps (`PRINT_EVERY`);
- `INVERTED` for any tet whose deformation gradient has a non-positive determinant;
- `SUMMARY`: nodes, elements, Newton iterations (total, mean, max), steps at the Newton cap,
  contacts, smallest det F, and time per step;
- `SELFSUMMARY` with `GAPCHECK=1`: the most self-contacts at once, and the smallest gap between
  cloth layers that were more than `GAPREST` apart at rest.

| Name | Scene and settings (beyond the defaults above) |
| --- | --- |
| `trampoline` | Ball (r 6 cm, 6³ cells, E 50 kPa), its centre 20 cm above the cloth, dropped onto a 0.6 m cloth (24×24, E 100 kPa, 2 mm thick, 500 kg/m³) pinned along its edges, 0.3 m above the ground. μ 0.3. Velocity friction. dt 5 ms, 300 steps. |
| `stack_hold`, `stack_slide` | Two 8 cm soft blocks (4³ cells, E 100 and 30 kPa), 6 mm apart, on a pinned soft slab (0.5×0.05×0.3 m, 20×2×12 cells, E 100 kPa). Gravity tilted by atan(0.15) = 8.5°. μ 0.5 (blocks hold) or 0.1 (they slide). dt 10 ms, 200 steps. `stack_slide` caps Newton at 150 iterations. |
| `cup` | Four balls (r 5 cm, 6³ cells, E 30, 100, 40, 50 kPa) dropped into an open box (18×9×18 cells of 1.5 cm, walls 2 cells, E 100 kPa). μ 0.3. Penalty 1e7. dt 5 ms, 300 steps. |
| `drape` | 0.5 m cloth (30×30, E 100 kPa, 3 mm thick, 300 kg/m³) dropped onto a soft ball (r 9 cm, 8³ cells, E 30 kPa) on the ground. μ 0.4. No self-contact. dt 2 ms, 750 steps. |
| `drape_pc` | The drape with a 60×60 cloth and point-based self-contact. Point radius 0.7 edge, which is 5.8 mm and also the cloth's contact thickness against the ball. Layer gaps checked for nodes more than 13 cm apart at rest. |
| `softc` | Soft C (20×8×3 cells of 2 cm, arms 2 cells thick, gap 4 cells, E 10 kPa) lying open toward +x. Its upper arm sags onto the lower one. IMLS radius 2 cells, IMLS self-contact with exclusion radius 3 cells. μ 0.4. Penalty 1e10. dt 5 ms, 300 steps. |
| `ribbon` | 1.2 m × 6 cm ribbon (160×8 cells of 7.5 mm, E 100 kPa, 3 mm thick, 300 kg/m³), held vertical and tilted by 0.25 rad, dropped so that it piles into folds. Point-based self-contact, radius 0.7 edge. No IMLS on the ribbon. μ 0.4. dt 2 ms, 600 steps. |

Results on commit 367efbbb with the `EXACTFRIC` switch added, 8 threads on an Apple M5 Max:

| Name | Nodes | Newton mean, max (steps at the cap) | Most contacts | Self-contact: most at once, smallest layer gap | Smallest det F | Time per step | Fitted friction Hessian: Newton mean, max (steps at the cap), time per step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `trampoline` | 968 | 8.1, 13 (0 of 300) | 164 | — | 0.778 | 17 ms | 29.1, 100 (15), 65 ms |
| `stack_hold` | 1,069 | 5.3, 8 (0 of 200) | 212 | — | 0.959 | 9 ms | 11.3, 37 (0), 18 ms |
| `stack_slide` | 1,069 | 10.2, 73 (0 of 200) | 220 | — | 0.798 | 13 ms | 11.0, 68 (0), 14 ms |
| `cup` | 3,799 | 13.4, 77 (0 of 300) | 3,162 | — | 0.230 | 255 ms | 20.7, 79 (0), 371 ms |
| `drape` | 1,690 | 16.6, 100 (2 of 750) | 1,050 | — | 0.698 | 124 ms | 21.6, 100 (2), 162 ms |
| `drape_pc` | 4,450 | 15.6, 100 (5 of 750) | 4,408 | 47, 3.08 mm | 0.698 | 466 ms | 18.7, 100 (5), 563 ms |
| `softc` | 540 | 8.2, 59 (0 of 300) | 395 | 395, −0.28 mm (3 frames below 0) | 0.643 | 17 ms | 27.8, 90 (0), 54 ms |
| `ribbon` | 1,449 | 13.1, 100 (8 of 600) | 2,554 | 2,554, 0.95 mm (1 frame below 2 mm) | — (no tets) | 15 ms | 21.4, 100 (13), 25 ms |

No run inverted a tet or logged a warning. The two friction Hessians give the same motion: every
recorded node coordinate agrees to the 0.01 mm of the recording, except in `drape` (0.07 mm at
most), `ribbon` (0.9 mm) and `drape_pc` (1.1 mm), which have steps at the Newton cap. For `softc`
the gap is the arm gap: the smallest height of the upper arm's lower face above the lower arm's
upper face, measured at the nodes. It dips to −0.28 mm in 3 frames.

## Bunny pool (DiffIPC "Throw Bunny")

Two bunnies (`data/pool/tet.txt`) sit 1 cm apart on a table. B is turned by 180°, so the bunnies
sit back to back, unless `SAME_FACING=1` leaves it unturned as in the DiffIPC teaser (both face −x,
so A's tail hits B's face). Shared settings:

- **Material:** Neo-Hookean, E 100 kPa (stiff) or 20 kPa (soft, `E=2e4`), ν 0.3, 1000 kg/m³.
- **Contact:** IMLS colliders of radius 50 mm (`IMLSR`), penalty 1e9.
- **Friction:** μ 0.2 against each other and the table. Velocity-regularized by default;
  elasto-plastic anchors with `EP=1`, presliding 1 mm.
- **Solver:** recentering off, Newton capped at 400 iterations. The bunnies settle for 30 steps
  first.
- **Time:** dt 15 ms, 100 steps (1.5 s).
- **Target:** where B's center of mass ends when A is launched at the hidden velocity `TRUTH`
  = (1.8, 0, −0.2) m/s. The optimizer starts at `V0` = (1.0, 0, 0.2) m/s and minimizes the squared
  distance from that target.
- **Back-propagation:** the direct inner solver (`DIRECT=1`).

Optimizer settings:

- **L-BFGS (`BunnyPool.Run`):** 5 curvature pairs, Armijo backtracking. The first step is
  0.1 / |g| (`STEP0`); `MAXSTEP` caps the step length.
- **Levenberg-Marquardt (`BunnyPool.RunLM`):** gain-ratio damping, starting at 1e-3 of the largest
  diagonal of JᵀJ. Steps are capped at `TRUST` (default 0.5 m/s).
- **Both:** `FIXVY=1` holds the throw horizontal. They stop after `ITERS` iterations or at 0.1 mm
  (`TOL`).

| Name | Settings | Result | Measured on |
| --- | --- | --- | --- |
| `pool_stiff_fd` | Jacobian vs central differences at V0 | within 0.13% (step 1e-4 m/s) and 0.14% (1e-5) in the entries that matter; the vertical ones are ~1e-8 | 118bbd1b |
| `pool_stiff_lbfgs` | L-BFGS, 15 iterations | 2.49 mm after 9, **0.62 mm** after 15; 19 simulations, 20,247 Newton iterations, 216 s | 170c70f9 |
| `pool_stiff_lm` | LM | **0.087 mm** after 9; 23 simulations, 278 s | 170c70f9 |
| `pool_stiff_anchor_fd` | anchor friction, FD check | within 0.23% (1e-4) and 0.9% (1e-5) | 24bbe383 |
| `pool_stiff_anchor_lbfgs` | anchor friction, L-BFGS | 4.06 mm after 9, **0.63 mm** after 15; 18 simulations, 15,865 Newton iterations, 219 s | 24bbe383 |
| `pool_soft_fd` | soft, FD check | within 0.25% in the entries that matter (one vertical entry, ~1e-5, is 2% off) | 170c70f9 |
| `pool_soft_lm` | soft, horizontal throw, LM | **0.085 mm** after 8, at (1.77, 0, −0.22) m/s; 19 simulations, 333 s | 170c70f9 |
| `pool_soft_lbfgs` | soft, horizontal, L-BFGS, steps ≤ 0.5 m/s | stalls at **30 mm** from iteration 7 | 170c70f9 |
| `pool_soft_lbfgs_imls75` | the same at IMLS radius 75 mm | stalls at **15.2 mm** from iteration 11; 39 simulations, 41 min | 170c70f9 |
| `pool_soft_anchor_fd` | soft, anchor friction, FD check | within 0.35% (1e-4) and 0.28% (1e-5) | 24bbe383 |
| `pool_soft_anchor_lm` | soft, anchor friction, horizontal, LM, steps ≤ 0.3 m/s, start (1.4, 0, −0.4) | **0.023 mm** after 8, at (1.800, 0, −0.200) m/s; 21 simulations | 24bbe383 |
| `pool_teaser_lm` | the soft anchor-friction LM run with `SAME_FACING=1` (the teaser's layout) | **0.0001 mm** after 5, at (1.8000003, 0, −0.1999999) m/s; B moves 30 cm (10 cm at the start) | 5a2ebcc0 with `SAME_FACING` |

Timings are 8 worker threads on an Apple M5 Max. The DiffIPC paper reports 9 L-BFGS iterations and
602 s in all for this example.

Re-run on 24bbe383 (same machine, 8 threads):

- `pool_stiff_fd` is now within 0.15% (1e-4) and 0.12% (1e-5). The published check ran on
  118bbd1b without the direct inner solver.
- `pool_stiff_anchor_fd` gives the same digits as published.
- `pool_soft_anchor_lm` gives the same iterates: 0.023 mm after 8 iterations, 21 simulations,
  385 s.

The other pool rows were not re-run for this folder.

`pool_teaser` records the forward run of the teaser layout at the hidden throw (`BunnyPool.Forward`,
`SAME_FACING=1`, every step). B's center ends at (0.373849, 0.054899, 0.028127) m, which is
`pool_teaser_lm`'s target. Its forward run takes about 16 s with 8 threads on a 48-core Linux
workstation (Threadripper 7960X), and `pool_teaser_lm` 5.5 min (11 simulations).

## Bunny on bunny

There is no gravity. Bunny A (`data/bunny_on_bunny/tet.txt`) is launched at bunny B, which is at
rest 1 cm away and turned to face it. Shared settings:

- **Material:** Neo-Hookean, E 100 kPa, ν 0.3, 1000 kg/m³.
- **Contact:** IMLS colliders (`IMLSR`), penalty 1e9.
- **Friction:** μ 0.5 (`MU`), velocity-regularized; with `EP=1`, elasto-plastic anchors with
  presliding 1 mm.
- **Solver:** recentering off, Newton capped at 400 iterations.
- **Time:** dt 5 ms, 40 steps (0.2 s).
- **Target:** where B's centroid ends for the hidden launch (0.8, 0.12, −0.08) m/s. The optimizer
  starts at (0.35, −0.10, 0.10) m/s.
- **Optimizer:** steps capped at 0.15 m/s (`TRUST`); `LM=1` selects Levenberg-Marquardt. `REG`
  adds a regularizer toward (0.6, 0, 0) m/s that falls by `REGDECAY` per iteration. `FD=1` checks
  the Jacobian with central differences (step 1e-4 m/s) at the first and last iterate.

| Name | Settings | Result | Measured on |
| --- | --- | --- | --- |
| `bob_velocity_r25_lm` | velocity friction, IMLS 25 mm, LM, 12 iterations at most | **0.006 mm** after 9, recovering (0.79997, 0.12002, −0.0805) m/s; final Jacobian within 0.12% of central differences | c5d53939 |
| `bob_anchor_r40_lm` | anchor friction, IMLS 40 mm, LM, REG 3e-4 × 0.4ⁱ, 15 iterations | **0.0025 mm** after 15, at (0.900, −0.388, −1.180) m/s; final Jacobian within 0.004% | a9594e8a |
| `bob_anchor_r40_lm` again | the same, re-run | **0.029 mm** after 15, at (0.900, −0.388, −1.180) m/s; final Jacobian within 0.002% | 24bbe383 |

On 24bbe383, re-simulating the a9594e8a final launch lands at exactly the old 0.0025 mm. The
anchor run's throws match the earlier run's to 1e-6 m/s through iteration 9, then drift to the
second result. In both anchor runs, at the initial guess, the Jacobian's v_x and v_y columns are 80–160% off central
differences; its v_z column matches within 0.003%. The velocity-friction run matches at its
initial guess too (within 0.015%).

`BunnyOnBunny.Forward` (`bob_forward`) is one recorded forward run of the hidden launch, for
rendering. A starts `APPROACH` seconds (default 0.4) back along its launch, about 33 cm, so it hits B
exactly as in `Run`, and the run lasts `APPROACH` + `POST` (default 0.5) seconds. With IMLS 25 mm it
takes 22 s, every step converges, and from the original start on both bunnies match a run with
`APPROACH=0` to the 0.01 mm of the recording.

The launch found at 40 mm is not the hidden one. Both put B's centroid on the target, so the
problem has more than one exact solution.

## Known limits

- **IMLS self-contact in tight folds.** A cloth ribbon piling into fast, tight folds blows up
  the solver with IMLS self-contact. The geodesic exclusion leaves the other layer of the fold with
  a hole, and contacts at its rim are badly conditioned. Point-based self-contact
  (`PCSELF=1`, radius at least 0.7 edge) handles these folds: `ribbon`, `drape_pc`.
  - Its contacts keep no friction anchors, so friction between the cloth's own layers is
    velocity-regularized.
  - It is not supported in differentiable scenes.
- **L-BFGS on the soft pool shot stalls.** With a free 3D throw it drifts to throws that tip B
  over. Held horizontal, it stops at 30 mm (15 mm at IMLS radius 75 mm). Levenberg-Marquardt
  converges.
- **The soft pool shot with anchor friction needs a smaller step and another start.**
  - From (1.0, 0, 0.2) m/s with steps ≤ 0.5 m/s, LM lands on a throw where B tips 51° onto its side,
    and stops at 14.7 mm.
  - With steps ≤ 0.3 m/s from the same start, it stops at 1.54 mm, where the distance has
    millimetre-scale bumps along the line to the hidden throw.
  - From (1.4, 0, −0.4) m/s it converges (`pool_soft_anchor_lm`).
- **The soft pool shot with anchor friction jumps under tiny changes of the throw.** Near
  (1.781137, 0, −0.228390) m/s, changing the throw by 0.5 µm/s moves where B stops by 0.33 mm
  (1.863 mm or 1.535 mm from the target). Re-simulating a throw from a log therefore needs all its
  digits; the `ITER` lines print them (`%.17g`). Simulations do not depend on what ran before them
  in the same process: running a throw fresh, after another throw, or after a backward pass gives
  bit-identical states at every step, with or without anchor friction.
- **Bunny-on-bunny gradients at the initial guess** do not match central differences in two of
  three columns at 40 mm with anchor friction (see above). They match at the end of the run.
- **Timings** depend on the machine and on the thread count, and so do the last digits of an
  optimization path. Every published number above came from the commit in its row.
