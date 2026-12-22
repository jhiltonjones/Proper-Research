# Section 2 — existing-dataset audit and regime selection

## Datasets audited

| Dataset | Date | contact_mode | Compatible? |
|---|---|---|---|
| `runs/dataset_xy_v1/dataset.npz` | 2026-12-19 (after the 2026-12-14 Phase3E/F plant fix) | `disabled` (all 2144 samples) | **Yes** — same `NonlinearFreeSpacePlant`-era convention, fixed moment magnitude 500 A·m² confirmed, same beam-base frame and field layout this phase needs (`magnet_position_base_m`, `magnet_orientation_base_quat_wxyz`, `insertion_m`, `tip_position_base_m`, `magnet_to_base_origin_vector_base_m`) |
| `runs/geom_full_v1/**/dataset.npz` | — | `free` (not `disabled`) | **Excluded.** Different, unconfirmed provenance (older campaign, naming convention suggests a contact/vessel-geometry sweep). Reusing it without confirming it used the same corrected plant/solver would risk silently mixing an incompatible physics configuration into a phase whose scope is explicitly no-contact. Not pursued further — consistent with "do not restart a broad framework audit." |
| `runs/contact_*`, `runs/mpc_envelope_*` | — | contact-related by name | **Excluded**, same reason — out of this phase's no-contact scope. |

## What the audit of `dataset_xy_v1` found

980 of its 2144 samples (45.7%) already fall within the magnet-to-beam-base standoff band the
user specified (180–280mm; this dataset's own sampling floor was 210mm, so the usable overlap
is 210–280mm). Insertion coverage within that band spans 25–80mm, with no single exact
insertion value repeated (continuous sampling) but a reasonably dense spread (54–155 samples
per 5mm bin).

**However**, lateral tip deflection in this entire dataset — at every standoff from 210mm to
its max of 350mm — is uniformly tiny (max 0.14mm anywhere in the dataset). Its `sampling_
config.json` (`near_xy_step_m`, `cluster_walk_steps`, `n_near_clusters`) shows it was built for
*local Jacobian estimation* around a small number of reference points, not a deflection survey
— it does not itself demonstrate "meaningful bending" and cannot be used alone to justify or
populate this phase's workspace.

## Direct characterization (pilot probe, 150 solves — separate from, and not counted
against, the 600-solve generation budget in Section 4)

To find where meaningful bending actually occurs within the user's 180–280mm band, feasible
joint-space perturbations were probed directly against the corrected plant, starting from the
one configuration this project has already most thoroughly verified — the Phase 5D fixed-
target case's own joint posture `q0` (`SECTION11_REPEATABLE_SNAPSHOT_AND_UNIFORM_CONSTRAINTS.md`),
at its own insertion length, 47.5mm.

150 random joint perturbations `q = q0 + dq`, `dq ~ Uniform(-0.6, 0.6) rad` per joint, all
solved successfully (no solver failures) at this insertion. **13/150 (8.7%) landed within the
180–280mm standoff band**, with lateral tip deflection in that subset ranging **5.1–33.4mm**
(mean 23.1mm) — meaningful bending, comparable in order of magnitude to this project's other
large-deflection campaigns, genuinely achievable inside the required standoff band.

## Regime selected

- **Fixed insertion: L = 47.5mm.** Chosen specifically because it is the exact value of the
  Phase 5D fixed-target case — already the single most extensively audited, bit-for-bit
  reproducible configuration in this project (Sections 11–16) — rather than an arbitrary new
  number. This directly satisfies "select one insertion length already well represented by
  trustworthy data."
- **Magnet workspace: standoff (distance from the beam-base origin) constrained to
  180–280mm**, per direct user instruction. Reached via joint-space perturbation `q = q0 + dq`,
  `dq ~ Uniform(-0.6, 0.6) rad` per joint, rejecting any sample whose standoff falls outside
  the band or whose solve fails — the same perturbation range just empirically confirmed to
  produce meaningful (5–33mm) bending within this exact band. This selection is justified from
  the characterization above, decided *before* any model is trained — not tuned post-hoc
  against model performance.

## Task status

Done (#212). Proceeding to Section 3/#213: generate the paired base+perturbation dataset in
this regime, with a repeatability check, within the 600-solve / 90-minute budget.
