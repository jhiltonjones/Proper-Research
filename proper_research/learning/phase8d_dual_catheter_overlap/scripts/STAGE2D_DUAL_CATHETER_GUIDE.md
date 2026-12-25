# Phase 8D: homocentric dual-catheter model, mechanically coupled pair

A smaller **inner** tube (the paper's Tube #1) advanced through the lumen
of a larger **outer** tube (Tube #2) placed over it, both entering the
vasculature from the same point, both steered by the **same** external
magnet (one robot, one source), with their internal tip magnets (ITMs)
facing **opposite** axial directions. Wherever the two tubes overlap they
are modelled as **rigidly bonded, no-slip** -- a mechanically coupled
pair, not two independently-solved beams, and friction is explicitly not
modelled (per the task's own instruction).

## 0. Where this lives, and why it imports from another checkout

Same reason as the Stage 2C SVD/eigenvalue analysis tool
(`phase8c_tipmagnet_catheter/scripts/equilibrium_svd_eigen_analysis.py`,
see its own guide): this was written in an isolated git worktree so it
can never collide with another concurrent session's live, uncommitted
edits in the main checkout. `dual_catheter_model.py` and
`instrument_spec_dual.py` both insert the main checkout's path onto
`sys.path` to import that session's physics code (`reconstruct.py`'s
quaternion recurrence primitives, `reference_model.py`'s field-source
helper, `common.py`, `ik_convertor.py`) **unchanged**. Because
`proper_research` is a regular (non-namespace) Python package, it can
only ever resolve against ONE of the two checkouts at a time -- so
`instrument_spec_dual` is imported by `dual_catheter_model.py` as a bare
module name (its own directory added to `sys.path`) rather than through
the full `proper_research.learning.phase8d_...` dotted path, which would
otherwise silently resolve against whichever checkout's `proper_research`
package sys.path found first. If this is ever moved into the main
checkout, delete both `sys.path` blocks and switch that import back to
the full dotted path.

**Nothing in the single-catheter Stage 2C/2B code is edited.** This is
new, additive code that reuses it by import.

## 1. The real paper, now actually read (this supersedes an earlier version)

An earlier pass at this model (before the user uploaded the PDF) used
numbers borrowed from three *adjacent* papers as stand-ins, because the
target paper's own table could not be fetched from IEEE Xplore. **The
user has since uploaded the actual paper**, and every physical constant
below is now read directly from it, not inferred:

> Li, Li, Wu, Chen, Yeerbulati & Xu, "Design and Hierarchical Control of
> a Homocentric Variable-Stiffness Magnetic Catheter for Multiarm
> Robotic Ultrasound-Assisted Coronary Intervention," *IEEE Trans.
> Robotics* 40:2306-2326, 2024, doi:10.1109/TRO.2024.3378442 ("HVS-MRC").

The real device has **three** homocentric tubes (Table I, p.2309): Tube
#1 and Tube #2 are PDMS tubes with embedded tip magnets (what this task
calls the two "magnetic catheters"); Tube #3 is a solid 0.8mm OD
**nitinol guidewire (NG)**, not a magnetic tube, that the paper threads
through the channel for additional stiffening. **Tube #3/NG is out of
this task's explicit two-catheter scope and is not modelled here** --
flagging it rather than silently ignoring it, since it is a real,
non-trivial part of the actual device (its own high stiffness,
E=25GPa vs. the PDMS tubes' 2.4MPa, is literally how the real HVS-MRC
achieves its named "variable stiffness").

### Parameters now used (Table I / II / III of the paper)

| Quantity | Value | Where |
|---|---|---|
| Tube #1 (-> inner) OD / ID | 1.8mm / 1.2mm | Table I |
| Tube #2 (-> outer) OD / ID | 3.5mm / 2.5mm | Table I |
| Young's modulus (both, PDMS) | 2.4e-3 GPa = 2.4 MPa | Table I |
| ITM (both tubes, same spec) | ring magnet, OD 2.0mm / ID 1.2mm | Table II |
| ITM / EPM remanence | 1.45 T | Table II |
| EPM (external magnet) | OD 30mm, length 30mm, cylinder | Table II |
| EPM effective range | 20-100mm | Table III |

**The outer tube no longer carries this ring.** Its 1.2mm bore does not let the
inner tube (OD 1.8mm) through. The outer tube now has a ring as wide as itself,
OD 3.5mm / ID 2.5mm, 1.0mm long (assumed), of the same material, with 1.17 times
the moment. Results with it go to `runs/phase8d_dual_catheter_overlap_wide_ring`.
The numbers further down in this guide are for the paper's ring on both tubes;
`DUAL_CATHETER_RING=paper` brings it back.

**Cross-check performed, not just copied:** Table I also states each
tube's second moment of area I directly (0.41mm^4 for Tube #1, 5.45mm^4
for Tube #2). Recomputing I = pi/64*(OD^4-ID^4) independently from the
OD/ID above gives 0.4134mm^4 and 5.449mm^4 -- matches to 3 significant
figures, confirming plain hollow-circular-tube cross-sections and that
`ShaftSpec.I_m4` (inherited unchanged from Stage 2C) is the right formula.

**Two values are explicitly ASSUMED, not from the paper** (both flagged
in `instrument_spec_dual.py`'s own docstring):
- **ITM length**: the paper gives the ITM's OD/ID (Table II) but never
  its length. Assumed 2.0mm (= its own OD).
- **Shaft Poisson's ratio**: not stated for the PDMS tubes. Assumed 0.48
  (generic near-incompressible silicone elastomer).

This REPLACES the old `instrument_spec_dual.py` entirely (previous
INNER_SHAFT/OUTER_SHAFT/*_MAGNET values, and the 180-250mm domain
borrowed from the unrelated existing-project external-magnet convention,
are gone). The ITM is now modelled as a `RingMagnetSpec` (an annular
magnet, since it has a bore -- the paper's own geometry) rather than the
solid-cylinder `TipMagnetSpec` the single-catheter Stage 2C model uses,
because a solid-cylinder spec cannot represent a bore. The EPM is a new
`CylinderMagnetSpec` local to this module (paper's own 30mm/30mm/1.45T),
**not** the unrelated existing project's 100mm/100mm/0.80T external
magnet (`plant.m_body`) used elsewhere in this repository -- these are
two different pieces of hardware for two different setups, and mixing
their conventions would be wrong, not just inconsistent.

## 2. The mechanically coupled pair: physical picture and why

The task's explicit instruction was: *"model as a mechanically coupled
pair, no need to model friction."* The earlier version of this file
solved the inner and outer catheters as **two fully independent Cosserat
beam equilibria** under the same field -- stated at the time as an
explicit, known simplification, not a contact-constrained pair. This is
now replaced.

**Physical picture:** Tube #1 (inner) is longer (it is advanced further,
`L_inner`); Tube #2 (outer) is shorter and placed over it (`L_outer <
L_inner`). Over `[0, L_outer]` both tubes are present and bonded (no
slip) -- one combined cross-section, bending/torsional stiffness
`EI_1+EI_2`, `GJ_1+GJ_2` (the standard, textbook no-slip composite-beam
superposition for two concentric tubes sharing a neutral axis -- this
*is* the "no friction, rigidly coupled" idealisation: perfect bonding,
not contact/slip). Over `(L_outer, L_inner]` only Tube #1 remains
(`EI_1`, `GJ_1` alone) -- its own free extension beyond Tube #2's end.

This is **one continuous Cosserat chain** with a position-dependent
(two-zone) stiffness, not two separate chains solved independently --
conceptually the same idea as Stage 2B's bimaterial wire/composite-tip
beam elsewhere in this project (precedent reused in spirit, not by
import, since that code is hard-wired to its own specific instrument).
`dual_catheter_model.py`'s `segment_plan()` builds this: 14 segments over
`[0, L_outer]` with the combined stiffness, 10 more over `(L_outer,
L_inner]` with Tube #1's stiffness alone (`N_SEG_OVERLAP`/
`N_SEG_INNER_ONLY`), and `integrate_combined()` runs the SAME quaternion
recurrence as Stage 2C's beam integration (reusing
`_quat_to_R_t`/`_quat_mul_t`/`_quat_exp_body_t` from `reconstruct.py`
directly, unchanged) over this one two-zone chain, written fresh here
because `reference_model.py`'s own integration routine hard-codes
*uniform* `ds` for one instrument, not a two-zone combined chain.

Each tube's own ITM sits at **that tube's own terminal node** along the
one shared chain: Tube #2's ITM at the interior node reached after
`L_outer` (`p_boundary`/`R_boundary` in the code), Tube #1's ITM at the
final tip after `L_inner`. Each is rigidly extended from its own node by
the SAME `tip_magnet_pose`-style offset Stage 2C already uses (the
magnet's own span treated as a rigid, non-bending offset, not an extra
flexible segment) -- applied here at an interior node as well as the
final one. The total energy minimised is the chain's own elastic energy
plus BOTH tubes' magnetic interaction energy with the one shared field,
evaluated at their own two different points along the chain.

**What this intentionally still does NOT model:** friction (per the
task's instruction -- perfect bonding assumed instead) and the paper's
own specific fitted variable-bending-stiffness matrix `K_v` (its Eq. 7-8,
which combines multiple tube segments' force/torque contributions with
coefficients tied to its own FEM-fitted cross-section combinations A-A/
B-B/C-C). The composite-beam stiffness superposition used here is the
general, well-justified physics for a bonded, no-slip pair and is
consistent with the paper's own intent and Euler-Bernoulli treatment,
but it is not a literal reproduction of that paper's own equation 8.

## 3. The physics chain, end to end

For **one** shared actuation input `(p_forward, p_lateral, alpha)` plus
the two lengths:

1. `a_to_rsrc_msrc_torch` (reused, unchanged, from `reference_model.py`)
   gives the shared EPM's position and dipole moment `r_src, m_src` --
   but with `m0_fixed` now scaled to THIS module's own EPM (Table II:
   30mm/30mm/1.45T, via `epm_m0_fixed()`), not `plant.m_body`.
2. `solve_coupled_equilibrium` builds the two-zone segment plan, runs the
   same torch-LBFGS solve and nondimensionalisation (`u_scale=30`,
   `energy_scale=1e-8`) as Stage 2C's `solve_equilibrium`, for the same
   reason documented there (the raw problem is badly conditioned for a
   generic optimiser), and returns BOTH tubes' tip/magnet poses plus the
   full combined centreline (for plotting).
3. Separately, the SAME shared EPM target pose is converted to UR
   **robot joint states** via `find_initial_joint_state`
   (`ik_convertor.py`, reused unchanged) -- this answers the task's
   earlier "joint states of the robot carrying the external magnet is
   modelled" requirement, run with a multi-seed retry loop since the
   damped-least-squares IK solver is seed-sensitive.

`DualConfig` bundles the 3 shared field parameters + 2 lengths; `solve_dual`
runs the full chain above and returns a `DualSolveResult`.

## 4. A known solver limitation: very close range can diverge

At `r < ~35mm` (near the bottom of the EPM's own 20-100mm effective
range) the LBFGS equilibrium solve can diverge outright (energy runs to
`-1e19` and beyond, gradient norm exploding) for some length/alpha
combinations -- a genuine snap-through-type instability under an
extremely strong close-range field with this generic unconstrained
optimiser, not a sign bug (confirmed: the same configuration converges
cleanly at `r=35mm` and `r=40mm`). The demo sweep's `near_r` config uses
`r=35mm` rather than `r=25mm` for this reason, with a code comment
explaining why. Treat any `near_r`-scale (<35mm) result as needing this
check before trusting it.

## 5. EPM clearance, and the two "alternative pose" demo configs

`min_clearance_mm()` computes the exact true-scale distance (mm) from the
EPM's own rectangular footprint (30mm x 30mm, oriented along its dipole
axis) to the nearest point on the catheter centreline -- not a plot-
zoom illusion, an actual number. Several of the original demo configs
turn out to run the EPM genuinely close to the catheter: `inner_far_past`
(1.3mm), `near_r` (0.4mm), `both_long` (3.5mm). Two more configs were
added to show it does not have to be that close:

- `pulled_back`: same shape as `far_r`/`near_r` (`alpha=45deg`, same
  lengths), just `p_forward` pushed to 100mm -- the very top of the
  paper's own stated 20-100mm EPM effective range (Table III). Clearance
  50.2mm.
- `lateral_offset`: a genuinely DIFFERENT pose, not just "further back"
  -- `p_forward=70mm` with a nonzero `p_lateral=30mm`, moving the EPM
  off to the side rather than straight along the insertion axis.
  Clearance 36.5mm, achieved without using the full 100mm range.

Printed in `main()`'s console output and saved per-config as
`epm_catheter_clearance_mm` in `dual_catheter_sweep.json`.

## 6. Running it

```bash
cd /Users/jackhilton-jones/Proper-Research   # or this worktree -- sys.path handles it either way
python3 proper_research/learning/phase8d_dual_catheter_overlap/scripts/demo_dual_catheter_sweep.py
```

Outputs land in `proper_research/learning/runs/phase8d_dual_catheter_overlap/`:
- `dual_catheter_overlap.png` -- the combined centreline per configuration,
  with the bonded/overlap zone drawn as a thick translucent orange band
  (Tube #1+Tube #2) under the thin blue combined centreline, the
  inner-only extension as thin blue alone, and both tubes' own ITM tips
  marked. Zoomed to the catheter region -- the EPM is 20-100mm away, far
  outside the catheter's own few-mm-to-few-cm deflection scale, so it is
  shown as a direction arrow + labelled distance rather than plotted at
  true scale on the same equal-aspect axis (an earlier version of this
  plot tried true scale and the catheter shapes became an unreadable
  sliver as a result).
- `dual_catheter_sweep.json` -- both tubes' tip positions/energy, plus the
  robot's own joint-state solution (degrees) and IK convergence
  diagnostics, per configuration.

To investigate your own configuration, construct a `DualConfig(p_forward,
p_lateral, alpha_rad, L_inner, L_outer)` with `0 < L_outer < L_inner`, and
call `solve_dual(cfg, frame=..., p0=..., q0=..., m0_fixed=...)` directly
(see `run_sweep()` in the demo script for how `frame`/`p0`/`q0`/`m0_fixed`
are built once and reused, and how `q_seed` is warm-started from one
configuration's IK solution to the next for a smoother sweep).
