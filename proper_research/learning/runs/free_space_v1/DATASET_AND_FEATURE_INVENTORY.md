# Dataset and feature inventory -- free-space equilibrium study (2026-12-13, Phase 2)

## Scope

Learns ``(r_src_base, m_src_base, insertion) -> P_beam`` with contact
GENUINELY disabled throughout (``ContactConfig.disabled()`` -- the
structurally contact-blind plant/Jacobian variant built by
``build_planning_context(plant_contact=False)``; confirmed per-sample via
``diag_contact_mode``/``contact_mode == "disabled"`` for every single row
used below, not assumed from the generation flag alone).

## Datasets used

| Source | Samples | Kind | Solver success | Notes |
|---|---|---|---|---|
| `mpc_envelope_v1/{train,test}.npz` | 988+353=1341 | robot-reachable | 100% | real-MPC-trajectory anchors + expanded envelope, robot calibration "v1" |
| `mpc_envelope_NEW4_v1/{train,test}.npz` | 753+335=1088 | robot-reachable | 100% | same physical model, different logged anchor trajectories ("NEW4" rig session) |
| `dataset_xy_v1/dataset.npz` | 2144 | robot-reachable | 100% | earlier, narrower-envelope (insertion 25-80mm, magnet distance 0.21-0.35m) free-space campaign |
| **Robot-reachable total** | **4573** | | | |
| `free_space_direct_v1/main` (NEW, this phase) | 1194/1200 | direct magnet-pose | 100% | deliberate octant-stratified lateral/axial + orientation + attractive/repulsive coverage |
| `free_space_direct_v1/extrap_close` (NEW) | 176/200 | direct, held out | 100% | magnet 90-120mm from beam (closer than any training sample) |
| `free_space_direct_v1/extrap_far` (NEW) | 200/200 | direct, held out | 100% | magnet 550-850mm from beam (farther than any training sample) |
| `free_space_direct_v1/extrap_insertion` (NEW) | 192/200 | direct, held out | 100% | insertion 130-190mm (deeper than any training sample's 0-130mm) |
| **Direct total** | **1762** | | | |
| **GRAND TOTAL** | **6335** | | | |

All four `free_space_direct_v1` batches were generated this phase after a
20/30/40-sample pilot profiled per-sample cost (~0.2-0.3s typical at
main-pool distances, rising to ~0.8-1.0s mean near the 90-120mm close
band and occasionally 5-7s for the hardest individual solves) -- a
genuinely bounded campaign (total wall time ~11 minutes for all 1762
direct samples), not an open-ended one. Rejections (6/176/0/8, by batch)
are exclusively the newly-armed physical source-magnet-clearance guard
(``_validate_source_magnet_clearance``, previously a silent no-op for
every existing dataset -- see `generate_free_space_direct_dataset.py`)
catching a direct-sampled pose where the undeformed beam would intersect
the finite 100mm-diameter/100mm-length magnet body; none are solver
non-convergence.

## Why a new direct-sampled campaign was needed (step 4's "pilot before campaign")

The existing robot-reachable pool samples joint space and projects
through forward kinematics (`sampling_mpc.sample_expanded_envelope`),
which gives INCIDENTAL, not deliberate, coverage of the magnetic
configuration space. Audited before generating anything new: magnet
lateral position (y, z) sign split is reasonably even (y: 857/484,
z: 834/507 across the pooled mpc_envelope data) but the AXIAL (x)
direction is heavily skewed (1235 negative vs. 106 positive) --
reflecting the robot's own reachable workspace, not a deliberate design
choice -- and no existing sample was checked for attractive/repulsive
MAGNETIC regime at all. The new direct sampler draws magnet position
uniformly over 8 beam-base-frame octants and a FULL random SO(3)
orientation (`scipy.spatial.transform.Rotation.random`), giving explicit
lateral +/- and full orientation coverage, and classifies each solved
sample's regime from the solver's own `W_m` energy term (see "attractive
vs. repulsive" below).

## Attractive vs. repulsive magnetic loading (verified through the implemented energy model, not assumed)

Classification: `magnetic_regime = "attractive" if W_m < 0 else "repulsive"`,
where `W_m = -integral(m.B) ds` is the solver's own magnetic energy term
(negative = the beam's fixed-direction magnetisation ends up net ALIGNED
with the external field at equilibrium). An initial attempt used the
contact-force array (`parts["F_nodes"]`) as a proxy and found 100%
"repulsive" on every pilot sample -- caught and fixed before generating
the full campaign: `F_nodes` is CONTACT force (`contact_energy_from_
centerline`'s own key, by design, meaningful for Phase 1's contact-mode
data), always exactly zero here since contact is disabled, so the
original proxy was silently degenerate. The magnetic force/torque
density (`f_mid`/`tau_mid`) is not retained in the solver's final
committed `info["parts"]` (stripped for performance once converged), so
`W_m`'s sign is the available, already-correct, zero-extra-compute
classifier.

| Batch | attractive | repulsive |
|---|---|---|
| main | 910 | 284 |
| extrap_close (90-120mm) | 174 | 2 |
| extrap_far (550-850mm) | 104 | 96 |
| extrap_insertion | 162 | 30 |

A genuine physical finding, not a sampling artifact: the repulsive
fraction shrinks sharply as the magnet approaches (close: 1%, main: 24%,
far: 48%, near the far-field's expected roughly-even split) -- at short
range the beam's flexibility lets it reorient toward the lower-(magnetic)
-energy attractive-aligned configuration; at long range the coupling is
too weak to pull the equilibrium out of whichever regime the fixed
beam-axial magnetisation and the random external orientation happen to
imply.

## Minimal physical input (step 2) -- established, not assumed

`X_minimal` = `[r_src_base_mm(3), m_src_base_Am2(3), insertion_mm(1)]`,
7-dim. NOT a quaternion/rotvec-based 11-dim representation: confirmed
directly from the solver's own code (`sensitivity_optimized._problem_at_
theta`: `problem.q_src` is read only to recompute `m_src` when the pose
changes -- it is NEVER used directly in the energy/force/torque
computation) and confirmed empirically (rotating the external magnet 75
degrees about its OWN dipole axis, holding `m_src` direction fixed by
construction, changed the solved beam shape by 4.5e-5 mm -- optimizer
noise, not a real effect, against the baseline tip excursion of tens of
mm). The physics depends on orientation ONLY through the resulting
world/base-frame dipole-moment VECTOR (2 true angular DOF), not the full
3-DOF rotation. `m_src_base`'s magnitude is a fixed material constant
(~500 A m^2) across every sample in this package; kept as a full 3-vector
(not reduced to a 2-DOF unit direction) for simplicity -- the network
trivially learns the constant magnitude.

Comparison input: `X_robot_cheap`, the existing 61-dim geometry-blind
Tier-A `CHEAP_INPUT_FEATURE_NAMES` (`q_joint_rad`, `insertion_m`, full
robot Jacobian, etc.) -- only defined for the robot-reachable subset
(there is no single robot joint config "responsible" for an arbitrary
direct-sampled magnet pose).

## Physics-derived feature ablation (step 6), M2 only, +76 dims

`relative_magnet_distance_mm`(1), `magnet_moment_direction`(3, unit
vector), `nominal_field_at_nodes_T`(30, dipole field evaluated at the
UNDEFORMED straight-beam nodes), `nominal_field_gradient_proxy_T`(30,
adjacent-node field difference), `nominal_torque_magnitude_proxy`(10,
`|axial_dir x B_nominal|` per node -- direction-only, since the exact
moment-per-length material constant is not needed for this proxy's
signal), `wire_len_mm`/`tip_len_mm`(2, from `effective_lengths
(insertion_m)` -- the bimaterial wire/tip stiffness split is a pure
function of insertion). Every one of these is derivable from
`X_minimal`'s own 7 columns plus the fixed calibration axis -- zero
nonlinear solves, and never reads an equilibrium-derived quantity
(structurally impossible here: there is no vessel in free space, so
there is no `LumenGeometryCache` query to accidentally leak a solved
quantity through, unlike Phase 1's F4).

## Material/physical model (confirmed from code, shared across every dataset here)

Beam: 2mm-diameter silicone/NdFeB-particle composite rod (80% particle
mass fraction, particle density 7450 kg/m^3, specific moment 80.6
A m^2/kg, silicone 1070 kg/m^3, Poisson 0.49), bimaterial wire/tip
stiffness profile (wire r=200um/E=50MPa, tip r=1mm/E=1MPa, legacy
profile -- `use_physical_stiffness=False` is the live default). External
source: N52 cylinder, 100mm diameter x 100mm length, remanence
B_r=0.80T (hardware-recalibrated from the 1.44T nameplate value),
fixed dipole moment magnitude ~500 A m^2 (`model.m_body`, bit-identical
across every dataset checked). Rest curvature `u_star = 0` (straight
undeformed rest shape). Gravity disabled. 10 beam nodes, uniform in arc
length; node 0 = beam-base origin, node 9 = tip. Solver: L-BFGS-B,
`ftol=1e-8`/`gtol=1e-5`, accepts a genuinely-stationary result even on a
nominal iteration/line-search "failure" (documented, pre-existing
behaviour) -- 100% `diag_success`/`diag_optimizer_success` observed
across every dataset audited for this phase, mean 7-12 iterations.
