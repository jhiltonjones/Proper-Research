# Dataset and feature inventory -- beam-shape study (2026-12-13)

## Datasets used (all pre-existing; zero new nonlinear solves this phase)

| Source | Samples | Geometries | Duplicates | FD chain-rule err (p95/max) |
|---|---|---|---|---|
| `geom_full_v1/full_campaign/pooled.npz` | 728 | 26 (original 28 configs each) | 0 | 0.048 / 0.061 |
| `geom_full_v1/config_coverage_v1/pooled_existing_geoms_new_configs.npz` | 1872 | 26 (72 new configs each) | 0 | 0.016 / 0.023 |
| `geom_full_v1/config_coverage_v1/pooled_fresh_geoms.npz` | 200 | 2 brand-new (100 configs each) | 0 | 0.040 / 0.040 |
| **Total used** | **2800** | **28** | **0** | |

Merging the first two gives 2600 samples across the 26 "existing" geometries at
100 distinct (q, L) configs each (28 original + 72 from the 2026-12-07
configuration-coverage study); the third gives 200 samples on 2 geometries
never touched by any training/selection/exploratory analysis before this
phase. All three were already audited for the Jacobian-learning line of work
(`PROVENANCE_MANIFEST.md` SS12) and are reused unmodified.

**Legacy single-vessel datasets found but NOT used here** (same 224-dim
feature layout, confirmed by inspection): `contact_envelope_v1/{train,test}_contact`
(345/150 rows, but only 142/57 DISTINCT `trajectory_id`s -- these are
multiple time-steps of a smaller set of trajectories, not independent
configurations, and their FD chain-rule-relative-error is far worse,
p95 0.30-0.48 vs. 0.016-0.048 for `geom_full_v1` -- consistent with
predating later solver-tolerance fixes). `contact_envelope_v1_CORRUPTED_
ftol_bug/` is explicitly labeled corrupted and is never read. Not needed:
`geom_full_v1` alone gives 2800 zero-duplicate, low-FD-error samples
across 28 geometries, ample for this bounded phase.

## Configuration-coverage reconciliation (`config_pools.json`)

`new_config_seed=100` (the ACTUAL `np.random.default_rng` seed is
`cfg.seed + seed_offset = 100+100 = 200`, per
`PROVENANCE_MANIFEST.md` SS12.12's correction -- re-confirmed here, not
re-litigated). 80 draws requested -> 74 accepted, 6 rejected (magnet-
exclusion). Split by draw order: 24 `HELDOUT` (frozen, never trained on),
24 `STAGE1`, 24 `STAGE2` (2 leftover draws unused: 74-72=2). Original
28-config pool independently regenerated at seed 0 (28 accepted, matches
`full_campaign/` exactly). `26 x 72 = 1872` and `2 x (28+72) = 200`: both
confirmed exactly against the pooled `.npz` shapes above.

## Confirmed feature layout (`layout_names`/`layout_start`/`layout_end`, identical across all 3 npz files -- asserted, not assumed)

| Feature | Dim | Tier | Used by |
|---|---|---|---|
| `q_joint_rad` | 6 | A | F1/F2/F3/F4 (via `X_blind`) |
| `insertion_m` | 1 | A | all |
| `magnet_position_base_m` | 3 | A | all |
| `magnet_orientation_base_quat_wxyz` | 4 | A | all |
| `robot_jacobian_flat/_manipulability/_cond` | 36+1+1 | A | all |
| `gravity_in_beam_frame` | 3 | A | all (zero every sample; gravity disabled) |
| `magnet_to_base_origin_vector_base_m` | 3 | A | all |
| `magnet_moment_body_A_m2` | 3 | A | all; also F4's dipole field calc |
| `geom_nominal_clearance_m`/`geom_local_radius_m` (A2, built on demand, not in raw X) | 2 | A2 | F3 (via full centerline encoder), F4 (per-node, new) |
| `tip_position_base_m` | 3 | B | **not used as input** (post-solve) |
| **`beam_node_positions_base_m`** | **30** | **B** | **THE TARGET** (`P_beam`, 10 nodes x 3, extracted not re-solved) |
| `segment_strain_u_seg` | 27 | B | not used as input; informs physical-consistency metric only |
| `field_at_tip/nodes_base_T`, `force_at_nodes_base_N` | 3/30/30 | B | **not used as input** (post-solve; F4 computes its OWN NOMINAL field instead, see below) |
| `contact_gap/weight/indicator_nodes`, `contact_gap_min_m` | 10/10/10/1 | B | `contact_indicator_nodes` used only as the ground-truth label for contact-location accuracy, never as a model input |
| `energy_terms` | 6 | B | not used |

**F4's new solve-free "physics" feature block** (`beam_shape_features.py`,
all computed from Tier-A columns + a geometry query, zero beam solves,
checked by `assert_zero_solve_inputs`): nominal straight-beam node
positions (30), magnet-to-nominal-node vectors (30), nominal dipole
field at the nominal nodes (30) + an adjacent-node field-difference proxy
for its gradient (30), nominal per-node wall clearance and local radius
(10+10) -- 140 extra dims on top of `X_blind`.

## Forward-model chain (confirmed from code, not assumed)

```
(q1..q6, insertion_m)                                  [Tier A, exact robot FK]
  -> magnet pose in beam-base frame (position + orientation quaternion)
  -> MagneticBeamForwardModel.solve(p7)                 [ONE nonlinear equilibrium solve]
       energy = elastic(Cosserat bending+twist, strain u_seg vs u_star=0)
              + magnetic (point-dipole field/force/torque from the magnet)
              + contact (smoothed log-barrier vs. the vessel centreline/radius)
              [+ gravity, disabled in this experiment config]
       minimized over u_seg (curvature/twist per segment)
       -> p (centerline, integrated via quaternion frame propagation,
             kinematics.integrate_pq_from_u)
  -> beam_node_positions_base_m                         [Tier B, THE TARGET]
```
10 nodes, uniformly spaced in arc length over the inserted length (node 0 =
beam-base origin exactly, node 9 = tip exactly; confirmed numerically in
the prior Jacobian-learning phase, re-used here unchanged). Frame: beam-base
(`BeamBaseFrame`, a fixed rigid transform off the robot-base "R" frame,
documented in `feature_schema.py`'s module docstring). Dipole convention:
point-dipole field/force (`magnetism.dipole_field_from_source`,
`MU0_OVER_4PI = 1e-7`), magnet moment `model.m_body` rotated into the
magnet's commanded orientation. Contact: `contact.py`'s nearest-centreline-
point/radius query plus a smoothed barrier energy, same primitive both the
dataset's labels and this phase's solve-free geometry features use.
