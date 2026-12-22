# Section 3 — paired base+perturbation response dataset

Scripts: `phase6_response_learning/scripts/section3_generate_paired_dataset.py`,
`section3b_build_splits.py`. Data: `runs/phase6_response_learning/section3_base_configs.json`,
`section3_pairs.json`, `section3_diagnostics.json`, `section3_splits.json`,
`section3_manifest.json`.

## Budget

**591 of 600 allowed new nonlinear solves used for generation; 89.5 of the allowed 5400 seconds
(90 min) wall time used.** Not silently expanded. A cheap, purely-analytical FK pre-filter (the
robot-joint forward kinematics only, no nonlinear beam solve) screened 3,045 candidate joint
configurations in 0.34s to find 180 already-in-standoff-band candidates, so the vast majority of
the solve budget went directly to usable configurations rather than being spent on rejections.

**Correction to this accounting**: Section 2's characterization pilot (150 solves, used to
confirm meaningful bending is achievable in the 180–280mm band before committing to this
regime) was originally tracked separately from this 591. Counted together, as it should be, the
total nonlinear-solve cost of Phase 6 to this point is **741 solves**. Future budgets in this
project should report a single combined count rather than splitting pilot/characterization
solves out from generation solves.

## What was generated

- **60 base configurations**, standoff 187.1–280.0mm (within the required 180–280mm band),
  fixed insertion 47.5mm, found by perturbing the Phase 5D verified case's own joint posture
  `q0`. 0 solver failures across all 591 solves — this regime is robustly solvable.
- **480 paired perturbations** (60 base configs × 4 canonical joint-space directions × ±1
  sign), each a small joint step (|Δq| = 0.008 rad per component). **Correction**: this step
  satisfies the actuator's 0.10 rad/s velocity limit over one 0.1s control period (0.08 rad/s
  average), but is *not*, as originally described, "single-tick feasible" from rest — the
  project's own acceleration limit (0.40 rad/s², `ActuatorLimits.joint_acceleration_limit_rad_s2`)
  bounds the velocity change achievable in one tick starting from zero velocity to 0.04 rad/s,
  half of what an instantaneous 0.008 rad/0.1s step implies. The equilibrium labels themselves
  are unaffected (they are still valid, physically meaningful joint configurations and a valid
  "nearby configuration pair" per Section 4 of the directive) — only the "single-tick feasible"
  characterization was wrong. It is feasible as a step within an already-moving trajectory, or
  as the result of a two-tick acceleration-limited ramp from rest; it should not be read as a
  literal single open-loop command issued from a standing stop. Displacement magnitudes:
  0.16–52.0mm (mean 1.34mm, median 1.06mm) — every single one is non-zero. **One pair (base
  config 37, direction 1, sign +1, the 52.0mm case) was separately investigated and found to
  cross a genuine equilibrium bifurcation, not a data or solver error — see
  `SECTION8_OUTLIER_INVESTIGATION.md`.**
- **36 isolated Cartesian diagnostics** (3 representative base configs × (3 translation axes
  + 3 rotation axes) × ±1 sign), explicitly labeled `is_executable_robot_motion: false` in the
  data — these perturb the magnet's base-frame position or orientation directly, bypassing
  robot-joint FK entirely, to isolate pure-translation vs. pure-rotation physical effects.
  Rotation diagnostics compose a valid small rotation onto the existing orientation via
  `scipy.spatial.transform.Rotation` (never touching unit-vector components directly), so the
  fixed 500 A·m² dipole magnitude is preserved by construction. Displacement magnitudes:
  translation 0.22–0.61mm, rotation 0.16–3.48mm at this perturbation scale (3mm / 8°) — both
  physically distinguishable from zero and from each other.

## Repeatability check

15 of the 60 base configs were re-solved from scratch (`reuse_cache=False`, no warm start).
**Maximum difference: 0.0mm, exactly.** This establishes that the tested solver calls are
reproducible — given the same input, the solver deterministically returns the same converged
local solution. **This does not establish that every equilibrium or displacement label is
physically or numerically correct**: a solver can reproducibly converge to the same local
solution whether or not that solution is the intended or expected one (see
`SECTION8_OUTLIER_INVESTIGATION.md` for a confirmed case of a reproducible solve landing on a
different equilibrium branch than its neighbor). What this check does support: the smallest
real paired-perturbation displacement (0.16mm) is far above the solver's reproducibility noise
floor, so displacement signals of that size and larger are not solver-noise artifacts.

## Grouped splits

Base configs split 70/15/15 by **configuration id** (42 train / 9 val / 9 test) — every
perturbation from one base configuration stays together, no neighbor leakage. **One of the 4
perturbation directions (direction id 3) is additionally held out of training entirely**,
across every base config including train-split ones, so generalization to an unseen base
configuration and generalization to an unseen movement direction can be measured separately:

| Split | Pairs |
|---|---|
| Train (3 of 4 directions, train configs only) | 252 |
| Val (all 4 directions, val configs) | 72 |
| Test (all 4 directions, test configs) | 72 |
| Held-out-direction eval, from train-split configs (unseen direction, seen config) | 84 |

## Task status

Done (#213). Proceeding to #214: train model A (absolute-only) vs. model B
(absolute + paired-displacement loss) on `section3_splits.json`'s train/val sets.
