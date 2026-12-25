# Attracting, repelling and torque poses for two catheters

Many external-magnet poses hold the inner tip at the same point. This guide compares how stable they
are, and shows what the MPC does when its objective prefers one kind over another. The beam model and
its Jacobian are derived in `DUAL_CATHETER_JACOBIAN_DERIVATION.md`.

| File | What it does |
|---|---|
| `dual_catheter_configurations.py` | finds the poses that hold one tip position and compares their stability (20 s) |
| `dual_catheter_mpc_modes.py` | runs the MPC with a preference term, in the plane and in 3D (15 s) |
| `plot_dual_catheter_modes.py` | draws the figures from the saved results |

Run them in that order. Results go to `runs/phase8d_dual_catheter_overlap/configurations` and
`.../mpc_modes`. No existing file or result was changed.

**Which outer ring.** The numbers in this guide are for the ring magnet of the paper on both catheters. That ring
does not fit over the inner catheter, so the scripts now use a wider one (3.5/2.5 mm, 1 mm long; see
`instrument_spec_dual.py`) and write to `runs/phase8d_dual_catheter_overlap_wide_ring`. Section 8 has the numbers
with it, and the conclusions are the same. `DUAL_CATHETER_RING=paper` repeats the old ones.

## 1. How a pose is described

**Alignment.** With $\mathbf M$ the moment of the inner tip magnet and $\mathbf B$ the external field there,

```math
a=\hat{\mathbf M}\cdot\hat{\mathbf B},\qquad F_{\text{towards the source}}=\frac{3\,\mathbf M\cdot\mathbf B}{\text{distance}} .
```

So $a>0$ means the external magnet attracts the tip and $a<0$ means it repels it. The poses are grouped
as attract ($a>0.5$), torque ($|a|\le 0.5$) and repel ($a<-0.5$). The outer tip magnet faces the other
way, so it is usually repelled when the inner one is attracted.

**Tip stiffness.** With the inputs frozen, a force $\mathbf f$ on the inner tip moves it by
$\mathbf C\,\mathbf f$, where $\mathbf S=\partial\,\text{tip}/\partial\mathbf u$ and $\mathbf H$ is the energy Hessian:

```math
\mathbf C=\mathbf S\,\mathbf H^{-1}\mathbf S^\top,\qquad k=\frac{1}{\lambda_{\max}(\mathbf C)} .
```

$k$ (N/m) is the stiffness in the tip's weakest direction. It is zero at a snap.

**Stiffness ratio.** The smallest eigenvalue of $\mathbf H$ relative to the beam's own stiffness: 1 with
no magnets, 0 at a snap.

Stability is always computed in 3D, even when the beam lies in the plane. That matters (section 2).

## 2. The poses

The tip is held where the existing MPC starts (98.8 mm forward, −17.4 mm lateral) with 75 mm of outer
catheter. Of 578 magnet positions outside the 150 mm keep-out, 84 configurations hold it: 46 attract,
31 torque and 7 repel. The table has the stiffest of each kind, next to the pose the MPC starts from.

| | current start | attract | torque | repel |
|---|---|---|---|---|
| magnet (forward, lateral), mm | (200, 0) | (150, −30) | (180, −10) | (150, 60) |
| dipole angle from forward | 160° | 8° | 106° | −53° |
| alignment, inner / outer | −0.42 / +0.92 | +1.00 / −0.96 | +0.42 / +0.47 | −0.86 / +0.90 |
| **tip stiffness, N/m** | **0.008** | **0.355** | **0.040** | **0.014** |
| stiffness ratio, in / out of the plane | 0.94 / 0.16 | 0.98 / 0.94 | 1.00 / 0.60 | 0.82 / 0.28 |
| dipole turn before it snaps | 21° | 141° | 58° | 13° |
| another stable shape for the same inputs | none | none | none | yes, 21 µJ lower, 3 µJ barrier |
| magnetic energy, inner / outer, µJ | 8 / −10 | −138 / 44 | −9 / −5 | 14 / −10 |

- **The attracting pose is the most stable** by every measure. The magnet sits on the side the tip bends
  towards, as close as the keep-out allows.
- **The current start is a repelled pose, and the softest of the four.** It is stiff in the plane but can
  easily swing out of it. At a dipole angle of 180° the set-up is symmetric about the forward axis and
  nothing holds the tip on one side: 1° later it swings round to the other side. At that point the
  in-plane ratio is still 0.86, so a planar model gives no warning.
- **Alignment is not enough.** Every configuration above 0.05 N/m has an alignment of at least 0.6, but
  one with alignment 0.6 has only 0.001 N/m.
- **The inner magnet decides stability.** It removes 0.89 of the ratio at the current start; the outer
  one changes it by at most 0.05 in these four poses.
- **The poses are connected.** The magnet can go from the current start to the attracting pose with the
  tip held still, inside the joint limits, and never softer than at the start. With the rig's calibrated tool
  this takes about 130 MPC steps at the present joint speed limit.

## 3. The preference term

One term is added to the existing objective, over the horizon $j=1..N$. For a quantity $x$ with target $x^*$:

```math
\sum_{j=1}^{N} w\Bigl(x+\mathbf J_x\sum_{i\le j}\mathbf v_i-x^*\Bigr)^2 .
```

| Preference | $x$ | $x^*$ | $w$ |
|---|---|---|---|
| attract | $a$ | $+1$ | 0.05 |
| repel | $a$ | $-1$ | 0.05 |
| stable | $\ln k$ | $0$ (1 N/m, out of reach) | 0.002 |

Both derivatives include the beam's response $\mathrm d\mathbf u=-\mathbf H^{-1}\mathbf G_\theta\,\mathrm d\theta$.
With $\boldsymbol\phi$ the rotation of the tip magnet and $\mathbf e$ the weakest direction,

```math
\mathrm d a=(\hat{\mathbf M}\times\hat{\mathbf B})\cdot\boldsymbol\phi+\frac{(\hat{\mathbf M}-a\hat{\mathbf B})\cdot\mathrm d\mathbf B}{|\mathbf B|},
\qquad
\mathrm d\ln k=-\frac{\mathbf e^\top\mathrm d\mathbf C\,\mathbf e}{\mathbf e^\top\mathbf C\,\mathbf e} .
```

The first is in closed form. The second is a central difference of the closed-form $\mathbf C$ along
$\mathrm d\mathbf u$, so no shape is solved again.

Why the stable preference uses tip stiffness and not the stiffness ratio: the MPC raised the ratio from
0.16 to 0.72 by pulling the outer catheter back to its 30 mm limit. That left a softer beam and a tip no
steadier than before (0.010 N/m).

## 4. The MPC runs

A 12 mm square in 48 steps, then 12 steps holding still. Limits, tracking weight, keep-out and trust
region are those of `dual_catheter_mpc_sim.py`.

**These runs also use the tool of that file, a placeholder that puts the magnet 44 mm behind the flange. On the
rig it hangs 430 mm in front of it.** The poses in section 2 do not depend on the tool, but the joint motions do.
The last column has the same runs with the rig's tool from `proper_research/rig_calibration.py`.

| Start | Prefers | Tip error mean / max, mm | Tip stiffness start → end (lowest), N/m | With the rig's tool: error; stiffness |
|---|---|---|---|---|
| current | nothing | 0.02 / 0.17 | 0.008 → 0.011 (0.008) | **snaps at step 29** |
| current | attraction | 0.06 / 0.59 | 0.008 → 0.109 (0.008) | 0.06 / 0.29; 0.008 → 0.107 (0.008) |
| current | repulsion | snaps at step 26 | 0.008 → 0.0001 | loses the path at step 30 |
| current | stability | 0.07 / 0.44 | 0.008 → 0.184 (0.008) | **loses the path at step 30** |
| attract | attraction | 0.01 / 0.10 | 0.355 → 0.129 (0.055) | 0.01 / 0.09; 0.355 → 0.282 (0.072) |
| attract | stability | 0.01 / 0.15 | 0.355 → 0.536 (0.263) | 0.01 / 0.15; 0.355 → 0.535 (0.264) |
| repel | repulsion | snaps at step 49, once the lap is over | 0.014 → 0.0001 | snaps at step 47 |
| attract | stability, 3D loop | 0.01 / 0.15 | 0.355 → 0.537 (0.316) | 0.01 / 0.15; 0.355 → 0.536 (0.316) |

- From the current start, the MPC can move from the repelled to the attracted side while it tracks. With the
  rig's tool only the preference for attraction does this. The other three runs from there fail.
- Preferring attraction gives a softer tip than preferring stability, because alignment says nothing
  about how strong the field is.
- Repulsion fails from both starts.
- The 3D loop follows six edges of an 8 mm cube, so the tip moves 8 mm out of the plane.

## 5. What this means for SQP and multi-branch MPC

`dual_catheter_multibranch_mpc.py` now does this, around a patient's head: see `DUAL_CATHETER_MULTIBRANCH_GUIDE.md`.

1. Compare branches by tip stiffness, computed in 3D. As a limit against snapping it is not enough: with the
   two tips 2 to 3 mm apart, the tube between them can fold over while the tip stiffness hardly changes. The
   stiffness ratio shows that, so it is the one to limit.
2. Seed the branches with poses from `dual_catheter_configurations.py`. The best pose is about 130 steps away and
   the horizon is 6 steps, so the MPC cannot see it. With the rig's tool, the run that prefers stability loses the
   path on the way there; a run that starts there stays above 0.26 N/m.
3. Useful branches are attract first and torque as the fallback when the attracting side is blocked.
   Repulsion should need a stiffness limit before it is used at all. (Around the head, torque turned out not to be a
   solution of its own, and repulsion with that limit is the fallback.)
4. One linearisation per step limits how hard the stability term can pull. From a weight of about 0.005
   the magnet starts to zigzag, and at one setting (0.05) the tip fell 2.8 mm behind. The multi-branch MPC
   linearises again after every step and only accepts a step if the real cost falls.

## 6. Speed

One thread on this computer, medians over the plain run:

| | ms |
|---|---|
| beam shape, starting from the previous one | 2.7 |
| shape and tip Jacobian | 4.1 |
| the same with the tip stiffness gradient | 12.1 |
| whole MPC step: no preference / attract / stable | 8.6 / 12.7 / 22.0 |

## 7. Checks and limits

Checks: both gradients match re-solved differences to 2e-7. The tip stiffness equals that from a real
0.1 µN push. Slopes of the energy maps equal the holding force to 1e-6. "None" for other shapes means
100 random 3D starts all returned to the same shape. With four times as many segments the stiffnesses
change by at most 8% and their order stays the same.

Limits:

- The simulated catheter is the MPC's own model, so the tracking errors contain no model error. The
  24-segment beam alone is up to 0.8 mm off at the tip against 96 segments.
- Point dipoles: about 2% error in the field of the 30 mm magnet at these distances. No gravity, no
  contact with a vessel, and no friction between the catheters.
- The poses were searched in the bending plane only, on a 10 mm grid, for one tip position and one outer
  length. Other tip positions have other poses, and not every kind exists everywhere.
- The attracting pose has the magnet 53 mm from the tip. The MPC has the 150 mm keep-out from the
  insertion point but no limit on the distance to the tip.

## 8. With the outer ring that fits

**Preliminary.** These numbers are from before the last correction of the QP solver. The runs are to be repeated.

81 configurations hold the tip instead of 84. The stiffest of each kind, and the current start:

| | current start | attract | torque | repel |
|---|---|---|---|---|
| magnet (forward, lateral), mm | (200, 0) | (150, −30) | (170, 0) | (150, 60) |
| dipole angle from forward | 160° | 7° | 121° | −50° |
| alignment, inner / outer | −0.43 / +0.92 | +1.00 / −0.96 | +0.49 / +0.62 | −0.91 / +0.85 |
| **tip stiffness, N/m** | **0.008** | **0.342** | **0.042** | **0.014** |
| stiffness ratio, in / out of the plane | 0.93 / 0.16 | 0.98 / 0.93 | 0.99 / 0.50 | 0.77 / 0.29 |
| dipole turn before it snaps | 21° | 142° | 59° | 11° |
| another stable shape for the same inputs | none | none | none | yes |

The MPC runs of section 4, with the tool of the MPC script:

| Start | Prefers | Tip error mean / max, mm | Tip stiffness start → end (lowest), N/m |
|---|---|---|---|
| current | nothing | 0.02 / 0.16 | 0.008 → 0.009 (0.008) |
| current | attraction | 0.07 / 0.65 | 0.008 → 0.109 (0.008) |
| current | repulsion | fails | 0.008 → below 0.0001 |
| current | stability | 0.07 / 0.45 | 0.008 → 0.186 (0.008) |
| attract | attraction | 0.01 / 0.08 | 0.342 → 0.138 (0.057) |
| attract | stability | 0.01 / 0.18 | 0.342 → 0.538 (0.262) |
| repel | repulsion | 0.10 / 0.77 | 0.014 → 0.0002, about to snap |
| attract | stability, 3D loop | 0.01 / 0.18 | 0.342 → 0.537 (0.316) |
