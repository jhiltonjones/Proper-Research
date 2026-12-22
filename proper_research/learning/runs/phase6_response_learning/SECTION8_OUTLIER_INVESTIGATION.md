# Section 8 — investigation of the 52mm displacement outlier

Per direct correction, this was the first thing checked: a bounded investigation of the
largest few paired displacements in `section3_pairs.json`, not an assumption that they are
either errors or genuine.

## The outlier pair

Base configuration 37, perturbation direction 1, sign +1: joint perturbation of only 0.008 rad
per component (magnitude ‖Δq‖≈0.008 rad), yet a **51.97mm** tip displacement — roughly 40x
larger than the dataset's median (1.06mm) and the next-largest case in the entire 480-pair
set (10.63mm — itself from the *same* base configuration, *same* direction, opposite sign).

## What was checked

**1. Independent re-initialization of both endpoints.** Every solve in this dataset already
cold-starts independently (`NonlinearFreeSpacePlant`'s solve cache was confirmed empty —
`cache.u_flat_opt is None` — immediately after construction, and every generation call used
`commit=False`, so `select_warm_start` returns `None` and every solve starts from the solver's
own default initial guess, never warm-started from a neighboring sample). Re-solving both the
base and perturbed endpoints reproduced the original results exactly — not an artifact of a
specific warm-start chain in the generation script.

**2. Intermediate configurations along the perturbation path**, solved independently
(cold-started) at `t = 0, 0.1, ..., 1.0` between the base and perturbed joint configuration:

| t | tip (mm) | max bend (°) | energy W |
|---|---|---|---|
| 0.0 | [−22.10, 2.79, −30.29] | 76.36 | 9.079e-5 |
| 0.1 | [−21.61, −0.08, −30.49] | 77.35 | 9.128e-5 |
| 0.15 | [−21.11, −2.60, −30.45] | 78.38 | 9.149e-5 |
| **0.175** | **[−9.66, −30.22, 3.97]** | **~105** | **8.684e-5** |
| 0.2 | [−9.67, −30.20, 4.17] | 105.40 | 8.660e-5 |
| 1.0 | [−10.20, −29.53, 8.63] | 104.63 | 7.898e-5 |

A sharp, discontinuous transition occurs between t=0.15 and t=0.175 — everywhere else, the
response is smooth and continuous. All solves report `success=True`, `optimizer_success=True`,
`accepted_stationary_failure=False`, and the identical convergence message
(`CONVERGENCE: RELATIVE REDUCTION OF F...`) on both sides of the jump — this is not a silently
accepted non-convergence.

**3. Forward and reverse warm-started continuation** (each step now warm-started from the
previous step's converged solution, the proper way to test for path-dependence/hysteresis):

- **Forward** (t: 0→1): stays on the low-bend branch (tip ≈ [−21…−22, 0…3, −30]mm) through
  t=0.15, jumps to the high-bend branch at t=0.20, stays there through t=1.0.
- **Reverse** (t: 1→0): stays on the high-bend branch the entire way, **including all the way
  back to t=0.00** — landing at tip=[−9.67, −30.35, 2.34]mm, a full **≈24mm away** from the
  forward sweep's own t=0.00 result of [−22.10, 2.79, −30.29]mm, at the exact same physical
  input.

**This is definitive evidence of genuine hysteresis**: the same magnet/joint configuration has
(at least) two distinct, independently-converged, stable equilibria, and which one is realized
depends on the solution history, not the instantaneous configuration alone.

**4. A second large pair from the same base config** (direction 1, sign −1, 10.63mm
displacement) was checked the same way and found to vary **smoothly** the whole way — no jump.
Base configuration 37 (max bend 76.4° at baseline — already in a highly-bent regime) sits very
close to a genuine bifurcation boundary; one perturbation direction crosses it, the opposite
direction does not. This localizes the issue physically (large-deflection elastica
bistability, a known phenomenon for slender beams under transverse magnetic torque near ~90°+
bending) rather than leaving it unexplained.

## Conclusion

**Genuine equilibrium bifurcation, not a solver-branch artifact of this generation pipeline
and not an implementation bug.** It is confirmed independent of warm-start history in the
sense that mattered for data generation (cold starts throughout), and confirmed *not*
independent of history in the sense that matters physically (hysteresis under continuation).

This has a direct, important consequence for how Phase 6's results should be read: **the
underlying magnet-to-beam response is not smoothly-varying everywhere in this workspace.**
Near this kind of boundary, no single continuous regression function — however much data it is
given — can correctly predict both branches from the instantaneous configuration alone; the
correct answer there is genuinely path-dependent. Scattering more configurations across the
workspace, as Section 7's original root-cause analysis proposed, would not by itself resolve
this specific failure mode, only the (distinct) coverage-sparsity failure mode. This pair (and
its sign-flipped sibling) is left in the dataset — it is a real label, not a corrupted one —
but it is flagged here rather than silently treated as ordinary training signal, and the
practical implication (whether such boundaries are common enough in the 180–280mm/47.5mm
regime to materially affect a response model, and whether they should be filtered, flagged, or
explicitly modeled in future work) is noted as an open question for the next round of
response-learning work, not resolved here.

## Figures

`figures/section8_bifurcation.png` (script: `phase6_response_learning/scripts/section8_plot_bifurcation.py`)
plots the forward and reverse warm-started continuation sweeps side by side: tip displacement
from the t=0 forward-sweep result (left) and max bend angle (right), both vs. the perturbation
fraction t. The forward sweep (blue) stays on the low-bend branch until a sharp jump at
t∈[0.15,0.20]; the reverse sweep (red) stays on the high-bend branch the entire way back to
t=0, visibly failing to rejoin the forward curve at either end — the hysteresis gap is the
figure's main point, not the jump location itself.

`figures/section8_beam_shapes.png` (script: `phase6_response_learning/scripts/section8_plot_beam_shapes.py`)
plots the actual beam centerline shape (`node_positions_base_m`, 10 nodes) and the magnet pose
for both branches, solved at the exact same t=0 input: branch 1 via a plain cold solve, branch 2
via the reverse-continuation chain so it is warm-started down to t=0 without ever revisiting
branch 1. Both the full 3D view (left, magnet position and dipole direction included) and a
zoomed top-down view (right, beam only, magnet position annotated off-screen since it sits
~218mm away) show the same thing a displacement number alone does not: these are two
genuinely different beam *shapes* at an identical magnet pose, not a small perturbation of one
shape — branch 2's beam visibly curves the opposite lateral direction from branch 1's.

## Explicit dataset-retention decision (per direct instruction)

`section3_base_configs.json`, `section3_pairs.json`, and `section3_diagnostics.json` are
**retained exactly as generated, with no changes.** They are, and remain labeled as, a
**cold-start equilibrium dataset**: every solve in them was independently initialized (the
plant's solve cache was never committed between them — confirmed earlier in this section), so
each record is one equilibrium reached fresh, not one step of a path-connected trajectory. They
are **not** relabeled as physical transition or dynamic data, and the bifurcating pair (base
config 37, direction 1, sign +1, 51.97mm) was **not discarded** — it was identified, is flagged
in this document, and is left in the dataset and its splits exactly where it already was. The
genuinely path-dependent, continuation-based data needed to study the transition itself is a
different, separate dataset, built fresh in `SECTION12_BRANCH_AWARE_CONTINUATION.md` — it
supplements this one rather than replacing or editing it.

## Task status

Done (#219), dataset-retention decision made explicit (#223). See
`SECTION12_BRANCH_AWARE_CONTINUATION.md` for the follow-on continuation-sequence study.
