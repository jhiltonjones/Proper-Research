# Multi-branch MPC around a patient's head

The external magnet may not enter the patient's head, and the catheter tip has to move away from the
magnet. There are two ways to do that:

- **repel** the tip from the side the magnet is already on;
- carry the magnet **over the head** and **attract** the tip from the other side.

This MPC plans both, compares them with one objective, and uses the better one. The catheter model is
derived in `DUAL_CATHETER_JACOBIAN_DERIVATION.md`, and the kinds of pose are explained in
`DUAL_CATHETER_CONFIGURATIONS_GUIDE.md`.

| File | What it does | Time on 12 cores |
|---|---|---|
| `dual_catheter_head_map.py` | the head, the map of magnet poses that hold the tip, and the best route through it | 1.5 min |
| `dual_catheter_multibranch_mpc.py` | the MPC, and the runs with and without the head | 5 min |
| `plot_dual_catheter_multibranch.py` | the figures | under 1 min |

Run them in that order. Results and figures go to `runs/phase8d_dual_catheter_overlap/multibranch/`. No
existing script or result was changed.

**Which outer ring.** The numbers in this guide are for the ring magnet of the paper on both catheters. That ring
does not fit over the inner catheter, so the scripts now use a wider one (3.5/2.5 mm, 1 mm long; see
`instrument_spec_dual.py`) and write to `runs/phase8d_dual_catheter_overlap_wide_ring`. Section 8 has the numbers
with it. `DUAL_CATHETER_RING=paper` repeats the old ones.

## 1. Results

| Tip stiffness at the end (lowest on the way), N/m | repel, same side | attract, other side |
|---|---|---|
| with the head | 0.019 (0.019) | **0.052** (0.038) |
| without a head | 0.028 (0.028) | **0.515** (0.036) |

- **The MPC finds both solutions and chooses attraction**, with and without the head.
- **The head costs attraction most.** The magnet ends 100 mm from the tip instead of 51 mm, and the tip is
  10 times softer. Repulsion loses a third.
- **The choice depends on the time there is.** If the tip has to arrive in 48 steps (4.8 s), the magnet
  cannot get over the head in time and the MPC repels. From 64 steps (6.4 s) attraction is better.
- **A normal MPC does not find the other side.** With the same objective and the usual 6 steps ahead, it
  stays on its own side and ends in the repelling pose.
- All runs hold the inner tip within 0.02 mm of its path at every step.

`trajectories_3d.png` and `views.png` show the paths of the magnet.

A flat height limit weakens the poses in the same way. With the tip where the earlier guide holds it, the best
tip stiffness is 0.36 N/m with the magnet in the catheter plane, 0.080 at 40 mm above it, 0.033 at 60 mm and
0.008 at 100 mm, always attracting. The best repelling pose has 0.005 at 40 mm, and from 60 mm up there is
none. (A separate calculation, not in these scripts.)

## 2. The set-up

- **Head:** an ellipsoid of 220 × 152 × 194 mm around the catheters, centred 100 mm in front of the
  insertion point. The centre of the magnet stays 22 mm from the skin, just over half the magnet's diagonal.
  The tool above it must clear the skin too, and the magnet may not go below the catheters (the table).
- **Unchanged:** the 150 mm keep-out around the insertion point, one reference (for the inner tip),
  trapezoidal timing, and no limit on the distance between the two tips.
- **Speed limits per step of 0.1 s:** the rig's own for the magnet (5 mm and 0.03 rad along each axis), and
  0.02 rad per joint and 3 mm per catheter as before.
- **Task:** the magnet starts beside the head, repelling. The tip starts straight ahead, moves 12 mm away
  from the magnet in 192 steps, and is held for 48.
- **Tool:** the rig's calibrated one, 0.43 m long.

## 3. How the MPC works

Every branch has the same cost, with the weights of the earlier MPC:

```math
J=\sum_j \Delta_j\Bigl(4\cdot10^{6}\,\lVert\mathbf p_j-\mathbf p_j^*\rVert^2+0.002\,(\ln k_j)^2+\lVert\mathbf v_j\rVert^2\Bigr)
+4\sum_j\lVert\mathbf v_j-\mathbf v_{j-1}\rVert^2
```

$\mathbf p$ is the inner tip and $\mathbf p^*$ its target, $k$ the tip stiffness in N/m, $\mathbf v$ the change of the
8 inputs per step, and $\Delta_j$ the number of steps that stage $j$ stands for. In the first two terms the last stage
counts 24 steps more, for the time after the plan. The branches differ only in how they must end, with $a$ the
alignment of the inner tip magnet with the field: repel $a\le-0.5$, attract $a\ge0.5$.

1. **Map.** All magnet poses that hold the tip, for several tip positions and outer lengths, on the
   surface that the magnet may touch: 11,771 with the head and 9,200 without.
2. **Route.** Dynamic programming over the map and over time gives the cheapest route to each kind of end pose.
   This is the step that can see that going over the head pays off. A local step cannot: at first, the
   tip only gets softer on the way.
3. **SQP.** Each route becomes joint and catheter motions over the whole remaining path. Each round
   linearises every stage with the closed-form Jacobian, solves one QP, and accepts the step only if the real cost falls.
4. **Receding horizon.** The first step of the cheapest branch is applied, the plan is improved, and so on.
   Every 16 steps the map is searched again from the current pose, in case another branch has become
   better. In these runs that never happened.

Poses in between (torque, $|a|<0.5$) are not a third solution here. Planned as a branch of its own, torque
always ends on the border to one of the other two. In 192 steps it also goes over the head and stops at
$a=0.50$, with 0.031 N/m and a cost of 5.51 (attract 4.92, repel 6.88). In 48 steps it stops at $a=-0.50$, with
the cost and stiffness of repulsion to within 1%.

## 4. How the actuation changes

See `actuation.png`. At the end of the path:

| | repel, no head | repel, head | attract, no head | attract, head |
|---|---|---|---|---|
| magnet (forward, lateral), mm | (136, 64) | (118, 97) | (149, −20) | (167, −85) |
| dipole angle from forward | −46° | −30° | −2° | −75° |
| magnet to the inner tip, mm | 84 | 111 | 51 | 100 |
| outer catheter length, mm | 85 | 63 | 47 | 65 |
| highest magnet position on the way, mm | 1 | 1 | 77 | 108 |
| magnet travel, mm / dipole turn | 169 / 17° | 138 / 15° | 364 / 142° | 431 / 227° |

- **Repelling:** the head keeps the magnet further away. The MPC makes up for the weaker field by pulling
  the outer catheter back by 22 mm more, which leaves a longer, softer tip to bend.
- **Attracting:** the magnet crosses early, in steps 2 to 59, while the tip is still almost straight and
  needs little field. It passes over the middle at step 32, when the tip has moved 0.9 mm. It still repels
  weakly on the way over and attracts from step 51.
- **At first**, both push the outer catheter forward to stiffen the tip while it is still straight.

## 5. Stability and energies

`stability.png` and `energies.png` show every step, and `end_poses.png` the end poses. Energies at the end, in µJ:

| | start | repel, head | attract, head | repel, no head | attract, no head |
|---|---|---|---|---|---|
| bending of the inner catheter | 0.2 | 1.8 | 1.3 | 1.8 | 0.4 |
| bending of the outer catheter | 0.0 | 0.6 | 1.0 | 2.5 | 1.7 |
| inner tip magnet in the field | 5.2 | 6.3 | −20.0 | 18.7 | −164.9 |
| outer tip magnet in the field | −4.2 | −7.3 | 8.8 | −17.7 | 20.8 |
| between the two tip magnets | 13.7 | 0.1 | 0.1 | 2.0 | 0.0 |
| **total** | 14.9 | 1.6 | −8.9 | 7.3 | −141.9 |

The total does not say how stable a pose is: repulsion has a higher total without the head than with it, but
is stiffer. What counts is how fast the energy rises when the tip is pushed. That can be split exactly:

```math
k=\sum_i\mathbf w^\top\mathbf H_i\,\mathbf w,\qquad \mathbf w=k\,\mathbf H^{-1}\mathbf S^\top\mathbf e .
```

$\mathbf H_i$ is the second derivative of energy $i$, $\mathbf H$ their sum, $\mathbf S=\partial\,\text{tip}/\partial\mathbf u$,
and $\mathbf e$ the direction in which the tip is weakest. Shares of the tip stiffness, in mN/m:

| | start | repel, head | attract, head | repel, no head | attract, no head |
|---|---|---|---|---|---|
| bending of the inner catheter | 6.0 | 18.2 | 6.9 | 19.3 | 48.3 |
| bending of the outer catheter | 43.0 | 11.5 | 30.2 | 34.3 | 53.0 |
| inner tip magnet | −19.1 | −11.3 | +17.5 | −38.2 | +423.5 |
| outer tip magnet | +12.0 | +0.7 | −2.6 | +12.5 | −9.5 |
| between the two tip magnets | 0 | 0 | 0 | 0 | 0 |
| **tip stiffness** | 41.8 | 19.1 | 52.0 | 27.8 | 515.3 |
| energy to push the tip 10 mm in its weakest direction, µJ | 2.0 | 1.0 | 2.3 | 1.4 | 23 |
| that direction | sideways | up and down | sideways | up and down | sideways |

- **A repelling magnet takes stiffness away.** Only the bending of the catheters holds the tip. A closer
  magnet takes away more, so removing the head helps little.
- **An attracting magnet adds stiffness**, and much more when it is close. That is why the head costs
  attraction so much: the share of the inner magnet falls from 423.5 to 17.5 mN/m.
- **A repelled tip is weakest up and down**, out of the catheter plane. A planar model does not show this.
- None of the end poses snaps when the tip is pushed up to 25 mm along its weakest direction.

**A snap that the tip stiffness does not show.** Early in the runs the outer tip comes within about 3 mm of
the inner one, which stiffens the tip. But the two tip magnets face each other and push so hard that the short
piece of tube between them almost folds over, while the tip hardly moves. The stiffness ratio does show it, with
$\mathbf K$ the part of $\mathbf H$ from bending alone:

```math
\rho=\min_{\mathbf x}\frac{\mathbf x^\top\mathbf H\,\mathbf x}{\mathbf x^\top\mathbf K\,\mathbf x},\qquad \rho=1\text{ without magnets},\quad \rho=0\text{ at a snap}.
```

The first version of this MPC had no limit on $\rho$, and the run without a head came down to 0.05. Now every plan
keeps $\rho\ge0.3$ (`MIN_RATIO`). No end pose changed, and the runs with the head never come below 0.38.

## 6. When to repel and when to go round

Cost of the best plan with the head, for tip paths of different duration (`choice.png`). Only costs in the
same column can be compared.

| Steps for the tip to arrive | 48 | 64 | 80 | 96 | 112 | 128 | 160 | 192 |
|---|---|---|---|---|---|---|---|---|
| repel | **3.41** | 3.79 | 4.18 | 4.57 | 4.97 | 5.35 | 6.12 | 6.88 |
| attract | not possible | **3.50** | **3.52** | **3.63** | **3.78** | **3.98** | **4.42** | **4.92** |

## 7. Checks and limits

Checks:

- All limits hold in every run, recomputed from the saved joint angles by separate code.
- Following the beam through 20 sub-steps of every step finds no snap. Between steps the tip stays within
  0.03 mm of its path with the head, and within 0.34 mm in the fastest part of the run without it.
- The slopes of the tip, the tip stiffness and every limit match re-solved differences to 0.4%.
- The energies add up to the total and the shares to the tip stiffness, both to rounding. The curvature of the
  energy when the tip is pushed equals the tip stiffness.
- The QP solver gives the same result as OSQP on 200 random problems.

Limits:

- **It is not fast enough for the rig yet.** A step takes 0.2 to 0.3 s on average and up to 1.3 s on one core,
  and the rig has 0.1 s. Each plan also needs about half a minute on 12 cores before the motion starts.
- The simulated catheter is the MPC's own model, so there is no model error and no disturbance.
- Early in the runs the two tips come within 2.6 to 2.8 mm of each other. The magnets are 2 mm long, so in
  reality only 0.6 to 0.8 mm of tube is left to bend, and the model is too simple there. In a separate test with
  at least 4 mm between the tips, the choices and the end stiffness were the same and the costs at most 3% higher.
- The map only has poses on the surface that the magnet may touch, with the dipole tilted up or down by at most
  49°. The SQP may leave that surface, but it does not look for a different route further out.
- One head, one start pose and one tip path were studied.

## 8. With the outer ring that fits

| Tip stiffness at the end (lowest on the way), N/m | repel, same side | attract, other side |
|---|---|---|
| with the head | 0.019 (0.019) | **0.051** (0.029) |
| without a head | 0.028 (0.028) | **0.514** (0.025) |

Cost of the best plan with the head:

| Steps for the tip to arrive | 48 | 64 | 80 | 96 | 112 | 128 | 160 | 192 |
|---|---|---|---|---|---|---|---|---|
| repel | **3.44** | 3.82 | 4.20 | 4.59 | 4.98 | 5.36 | 6.11 | 6.88 |
| attract | not possible | **3.60** | **3.62** | **3.73** | **3.88** | **4.07** | **4.51** | **5.02** |

- **The choice is the same:** attraction with and without the head, and repulsion only if the tip has to arrive in 48 steps. The end
  poses are the same too, to 5 mm in the place of the magnet. This MPC stays within 0.01 mm of the path and keeps all limits.
- **The tube between the tips no longer folds.** The push of a ring this wide straightens it. The lowest stiffness ratio of the MPC's
  run around the head is 0.57 instead of 0.43.
- **The two tips can come closer**, because the inner magnet fits into the ring: down to 0.5 mm for a few steps, in the repelling run without
  the head. The beam stays stable on the way there (`check_tip_magnets.py`).
- **The plain MPC now fails with the head.** It looks only 6 steps ahead, and pushes the outer catheter up to 1.2 mm from the inner tip. There the
  tube can hardly bend, so the tip falls behind its path. The MPC then lets the magnet break the limit, for which this version pays only a
  fixed price. It stops with the magnet 9 mm under the skin of the head and the tip 8.6 mm off its path. The MPC in
  `DUAL_CATHETER_MULTISOLUTION_GUIDE.md` raises that price until the limit is kept.
