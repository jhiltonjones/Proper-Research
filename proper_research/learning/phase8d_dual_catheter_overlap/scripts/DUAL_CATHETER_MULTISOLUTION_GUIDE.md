# An MPC that chooses between several solutions and learns the real beam

The inner tip can be held at one and the same point by many poses of the external magnet, and some of them hold it
ten times more firmly than others. This MPC plans several of these solutions, moves along the best one, and corrects
its model from the measured tip on the way. This guide explains how it works and what the simulations show. The plan
for the paper is in `MULTISOLUTION_PAPER_PLAN.md`.

**Still to be updated.** The numbers below are for the ring magnet of the paper on the outer catheter, which does not fit over the inner one.
The scripts now use a ring that fits (3.5/2.5 mm, 1 mm long), and the studies are being repeated with it. Their results go to
`runs/phase8d_dual_catheter_overlap_wide_ring/multisolution/`; `dual_catheter_multisolution_numbers.py` prints the numbers.

| File | What it does |
|---|---|
| `dual_catheter_fast.c`, `.py` | the beam model, the robot arm, the head and the vessel walls, compiled |
| `dual_catheter_paths.py` | the tip paths, the map of magnet poses that hold the tip, and the routes through it |
| `dual_catheter_multisolution_mpc.py` | the MPC, and four simpler controllers to compare it with |
| `dual_catheter_adaptive.py` | a real beam that differs from the model, and what the MPC learns about it |
| `dual_catheter_multisolution_study.py` | the studies: controllers (16 min on 10 workers), random restarts (11 min), weight of stability (about 6 min), learning (about 35 min) |
| `dual_catheter_equilibria.py` | energies, stable shapes and snaps (2 min) |
| `dual_catheter_lumen_contact.py` | the learning runs again, with the project's own `contact.py` as the real wall (20 min on 8 workers) |
| `check_lumen_contact.py` | tests of `contact.py` (3 min) |
| `plot_dual_catheter_multisolution.py` | the figures (1 min) |

```
python3 dual_catheter_multisolution_study.py compare restarts weights adapt 10
python3 dual_catheter_equilibria.py 6
python3 dual_catheter_lumen_contact.py 8
python3 check_lumen_contact.py 5
python3 plot_dual_catheter_multisolution.py
```

Results and figures go to `runs/phase8d_dual_catheter_overlap/multisolution/`. Of the files that existed before, only
`dual_catheter_multibranch_mpc.py` was changed: its QP solver could stop a run in rare cases. No result here depends on that.

Two measures of stability are used throughout:

- **Tip stiffness** $k$ (mN/m): the force that moves the tip by a small distance, in its weakest direction.
- **Stiffness ratio** $\rho$: 1 without magnets, 0 at the moment the beam snaps to another shape. Every plan keeps
  $\rho\ge0.3$.

## 1. How it finds the way round the head

A controller that uses the slope of the model asks: which small move helps now? On the way round the head, the tip
first gets softer, and only later much firmer. No small move looks good, so such a controller stays where it is. This
MPC finds the other side in four steps.

1. **Map.** Before it moves, it works out which magnet poses hold the tip, for points all along the path and all the way
   round the head: 3,515 to 16,961 poses per path. For each one it stores how firmly the tip is held.
2. **Routes.** A search through the map gives the cheapest way to end in each of six kinds of pose: attracting or
   repelling, each from the + side, from above, or from the − side. The search adds up the cost over the whole path, so
   it accepts a softer tip for a while if that pays off later.
3. **Plans.** Each route becomes joint and catheter motions, improved with the nonlinear model until nothing more is
   gained (SQP). The plan that an ordinary MPC would find from the start pose is always one of the candidates.
4. **Choice.** The robot makes the first move of the cheapest plan, and the plan is updated. Up to four different plans
   are kept alive. It changes to another one if that is at least 2 % cheaper. Every 1.6 s it searches the map again.

The cost of a plan is the same for all of them, and for the one-start MPC below:

```math
J=\sum_j \Delta_j\Bigl(4\cdot10^{6}\,h(\lVert\mathbf p_j-\mathbf p_j^*\rVert)+0.002\,(\ln k_j)^2+\lVert\mathbf v_j\rVert^2\Bigr)
+4\sum_j\lVert\mathbf v_j-\mathbf v_{j-1}\rVert^2
```

$\mathbf p$ is the inner tip and $\mathbf p^*$ its target (the only reference), $k$ the tip stiffness in N/m, $\mathbf v$
the change of the 8 inputs per step, and $\Delta_j$ the number of steps that stage $j$ stands for. In the first two terms
the last stage counts 24 steps more, for the time after the plan. A tip error $e$ counts with its square, $h(e)=e^2$, up to
$e_0=0.5$ mm, and beyond that only in proportion: $h(e)=e_0(2e-e_0)$.

**The limits of the robot come first.** These are the distance to the head for the magnet and its tool, the 150 mm
keep-out around the insertion point, the table, and the speeds. To break one has a price, and this price goes up (1, 10,
100, 1000) until the plan keeps the limit. A real beam can start 5 to 10 mm off its path, and with one fixed low price the
MPC would rather drive into the head than accept such an error. At the end, every command is checked once more. If it
would still break a limit, it is bent along that limit or cut short. This check uses nothing about the beam, and it is
the same for all controllers. The limit $\rho\ge0.3$ on the beam has a fixed price.

## 2. Paths and controllers

There are 20 tip paths. Four are designed (`paths.png` shows each in 3D, from the side and from above): *down* (the tip dips
15 mm towards the table while the magnet starts above the head), *side branch* (46 mm), *S-bend* (63 mm) and *loop* (79 mm). The other
16 are random curves of 44 to 58 mm (`paths_random.png`). All have trapezoidal timing and take 19.2 s, the loop 25.6 s. The tip is
then held for 4.8 s.

| Controller | How it looks ahead |
|---|---|
| Inverse Jacobian | one step, tip error only |
| Linear MPC | 15 steps along the slope of the model, tip error only |
| Linear MPC with stability | the same, with the cost of a soft tip and the limit on $\rho$ |
| Nonlinear MPC, one solution | the whole path with the nonlinear model, from one first guess |
| Nonlinear MPC, several solutions | this MPC |

All have the same robot limits. The model is perfect in this comparison.

## 3. What the controllers do on the same paths

100 runs: every path from its stiffest start pose and from start poses drawn at random (`controllers.png`). All
controllers keep the limits of the robot in all runs. `tracking.png` shows four of the starts in repulsion: the real tip of every
controller on top of its reference path.

| | snapped or lost the tip (> 1 mm) | ended within 10 % of the stiffest pose found |
|---|---|---|
| Inverse Jacobian | 26 | 1 |
| Linear MPC | 24 | 0 |
| Linear MPC with stability | 9 | 60 |
| Nonlinear, one solution | 2 | 89 |
| **Nonlinear, several solutions** | **0** | **97** |

- **The start pose decides.** From the 60 starts in attraction, no controller loses the tip more than 4 times. From the
  40 starts in repulsion, the inverse Jacobian loses it in 24 and the linear MPC in 20.
- **Only this MPC always gets out of repulsion.** It takes the magnet round to attraction in all 40 of these runs, the
  one-solution MPC in 33, the linear MPC in 16 with stability and in 8 without, and the inverse Jacobian in 7.
- **That pays off.** Compared run by run with the one-solution MPC, the tip is held over 10 % more firmly at the end in 9 of
  the 100 runs, and in none over 10 % less.
- **The tip error stays below 0.1 mm** in all 100 runs of this MPC.
- **Random first guesses do almost as well as the map.** With 20 of them instead of the map, the best first plan is over
  10 % more expensive in 5 of the 100 starts, and cheaper (by 3 to 56 %) in 4. In *down*, such a guess takes the magnet
  round the other side of the head, where the tip stays firmer on the way. The guesses take 50 s, the map 39 s (median).
  With neither of them, the plan of an ordinary MPC is over 10 % more expensive in 13 starts.
- **The weight of stability matters little, except in *down*.** The first plans from the 40 starts in repulsion end in
  attraction in 37 cases with the usual weight, in 34 with a quarter of it, and in 37 with four times as much. The end pose is over 10 %
  softer than with the usual weight in 6 and in 3 cases. In *down* a quarter of the weight ends with a turned magnet and 15 instead of 30 mN/m.
- **Where the map has no way out** (12 of the 100 starts, 11 of them in repulsion), only the plan of an ordinary MPC is
  left. Three of these runs end 11 to 21 % softer than the best, and none snaps.

Two examples:

| Final tip stiffness, mN/m | down, magnet starts above (`driven_down_4_0.png`) | side branch, starts on the + side (`driven_side_branch_3_0.png`) |
|---|---|---|
| Inverse Jacobian | 6.4 | 2.8, after a snap of 29 mm |
| Linear MPC | 6.4 | 2.6 |
| Linear MPC with stability | 10 | 3.0 |
| Nonlinear, one solution | 11 | 3.1 |
| **Nonlinear, several solutions** | **30** | **75** |

In *down*, the other controllers keep the magnet above the head. The first two end in full repulsion, the next two turn the
tip. This MPC takes the magnet round to the front of the head and pulls the tip down from there.

## 4. Predictions, energies and snaps

`predictions_down.png` shows the solutions that the MPC can choose from at the start of *down*: the path of the magnet,
the cost, the tip stiffness along the path, and the energy it takes to push the tip aside. `predictions_side_branch.png`
shows the same for *side branch*.

- **An attracting magnet adds stiffness, a repelling one takes it away.** With a magnet three times as strong, the
  attracted tip in *side branch* would be held three times as firmly (212 instead of 75 mN/m), and the repelled one less
  firmly (2.5 instead of 3.1).
- **A snap announces itself** (`snaps.png`, S-bend, inverse Jacobian). A second stable shape appears 0.3 s before the snap.
  The ridge between the two moves towards the beam, and the energy that keeps the beam in its shape falls from 50 to
  0.1 nJ. Then the tip jumps 24 mm. Along the path of this MPC the beam has one stable shape only. All controllers on
  this path are in `driven_S-bend_3_0.png`.

## 5. A beam that is not the one in the model

Only the last 10 cm of the catheters are modelled, and nothing about them is known exactly. In these runs the "real" beam
differs from the model, and the MPC sees only the inner tip, with 0.05 mm of noise:

| Error | Designed paths | Random paths, drawn between |
|---|---|---|
| stiffness, inner and outer catheter | +25 %, −15 % | about −26 and +35 % |
| strength of the external magnet | −10 % | −8 and +8 % |
| direction and place of the start | 3° and −2°, 1 mm and −1 mm | −3 and 3°, −1 and 1 mm |
| slack at the groin, taken up at every reversal | 4 mm | 0 and 5 mm |
| feed that arrives | 85 % | 80 and 100 % |
| vessel, against the image: radius; centre | −0.5 mm; 0.7 and −0.4 mm | −0.7 and 0.7 mm |
| friction coefficient at the walls | 0.2 | 0.05 and 0.3 |

Each path gets a vessel that is 1.5 mm wider than the narrowest one in which a plan exists, because the image can be wrong
by about as much: 6.5 to 23.5 mm in radius. The walls are either in the MPC's model (as the image shows them) or not at all.
The beam can touch them at points less than 2 mm apart. The tip can start several mm off its path, so errors count from 1.6 s on.

**What the MPC learns**, on two levels:

- **Beam parameters**, valid everywhere: stiffness of both catheters, start point and direction, and the two inserted
  lengths. Eight numbers, fitted to the tip positions of the last 10 s. The strength of the external magnet is not among
  them, because a weaker magnet looks almost like stiffer catheters:

```math
\min_{\boldsymbol\theta}\ \sum_{j}\Bigl\lVert\frac{\mathbf p^{\text{meas}}_j-\mathbf p(\mathbf z_j,\boldsymbol\theta)}{\sigma_j}\Bigr\rVert^2
+\lVert\boldsymbol\theta-\boldsymbol\theta_0\rVert^2_{\mathbf P^{-1}} .
```

- **Local corrections**, valid near the present pose, where walls and friction act: an offset $\mathbf d$ for the tip error that is left,
  and a correction $\Delta\mathbf J$ of the Jacobian, learnt from the last moves:

```math
\mathbf p\approx\mathbf p(\mathbf z,\boldsymbol\theta)+\mathbf d+\Delta\mathbf J\,(\mathbf z-\mathbf z_{\text{now}}) .
```

  The second one fades out after a few steps' worth of motion, because it is only measured near the present pose.

**How it stays clear of a snap while it knows little.** The fit also says how uncertain the parameters are. The limit
$\rho\ge0.3$ therefore has to hold for a beam that is one standard deviation worse as well: softer by a factor $s$, and
with the two tips closer together by $\delta$. This matters most for the tube between the two tip magnets, which push
on each other. With the tips 5 mm apart $\rho$ is still 0.9, but at 2.4 mm the tube folds. At 75 poses on three paths this
part of $\rho$ follows one law, $c/d^4$ with $c=29\ \text{mm}^4$ and $d$ the distance between the tips, so the check costs no extra solve:

```math
\rho_{\text{worse}}=1-s\,\Bigl(1-\rho+\frac{c}{(d-\delta)^4}-\frac{c}{d^4}\Bigr)\ \ge\ 0.3 .
```

At the start $s=1.28$ and $\delta=2.8$ mm, which keeps the tips about 6 mm apart. Both shrink as the fit becomes
surer, and the tips may then come closer. There is no fixed minimum distance. The levels that learn without a fit have
the same check, but for them it stays as it is at the start.

**Stability does not count on the wall.** A vessel wall is about a thousand times stiffer than the tip. If its stiffness
counted in $k$ and $\rho$, leaning on the wall would look like a firm hold, and the MPC would do exactly that. So both say what
the tubes and the magnets give on their own, while the wall pushes with its present force.

**A plan follows the beam through its shapes.** In a vessel the beam can have several stable shapes at one and the same magnet pose, and
which one it takes depends on where it comes from. In *S-bend*, for example, two arms of the vessel meet in a sharp edge, and the beam can
catch on it with one point or with another. If each point of a plan is solved on its own, the plan can rely on a shape that the beam never
gets into: the tip was then up to 5.7 mm off, although the model was perfect. So with a vessel in the model, the plan is followed in
small steps from the present shape of the beam. In the same test, the error is now 0.01 mm at most.

**Results** (`adaptation.png`): 60 cases, each run with five levels of learning. 20 cases have no vessel, 20 have one that is not in the
MPC's model, and 20 have one that is. Of the 20 vessels, 16 touch the beam, for about half of the time.

| What the MPC learns | tip lost (> 5 mm), of 60 | tip error, mm: no vessel | vessel not in the model | vessel in the model |
|---|---|---|---|---|
| nothing | 35 | 1.86 | 5.02 | 4.03 |
| offset | 5 | 0.10 | 0.30 | 0.23 |
| offset and Jacobian | 5 | 0.11 | 0.17 | 0.24 |
| **parameters and offset** | **0** | **0.09** | **0.26** | **0.13** |
| all three | 0 | 0.10 | 0.19 | 0.17 |

(Tip error: rms from 1.6 s until the tip arrives, median of 20 runs.)

- **Learn the beam parameters and an offset.** Then no run loses the tip, no beam snaps, and the tip is never more than 2.2 mm off. An
  offset alone loses 5 runs, and in 3 of them the beam snaps. Five against none could just be chance (p = 0.06). But the tip error
  is also smaller with the parameters in 46 of the 60 cases, by 13 % (median), and that is not chance (p < 0.0001).
- **A learnt Jacobian brings nothing on top** (better in 33 of 60 cases with an offset, in 22 of 60 with the parameters), and it makes
  the catheters restless.
- **Only the parameters tell the MPC more about poses where it has never been**, such as the end poses of the plans in reserve:

| Error at these poses (median) | no vessel | vessel not in the model | vessel in the model |
|---|---|---|---|
| tip stiffness: offset → parameters and offset | 12 → 4 % | 15 → 13 % | 13 → 9 % |
| stiffness ratio $\rho$ | 0.019 → 0.003 | 0.032 → 0.015 | 0.024 → 0.008 |
| tip | 1.5 → 0.3 mm | 5.1 → 3.8 mm | 2.0 → 1.0 mm |

  All of these gains hold up in a pairwise test (p < 0.05), except those in stiffness with a vessel (p = 0.5 and 0.3).
- **The vessel belongs in the model.** Without it, the MPC leans on walls that it does not know. In 4 of 20 runs the real beam is then held
  only by the wall for a while ($\rho<0$). With the vessel in the model that never happens (lowest $\rho$: 0.17).
- **The push on the wall** stays below 2.1 mN for 95 % of the time, and the peak is 9 mN.
- **Two weak points are left.** In *S-bend* the tip is still up to 2.2 mm off, because the beam catches on the edge between two arms of the
  vessel. The simulated wall touches the beam only at single points, so a real, rounded edge may well be easier. And in 6 of 20 runs
  with the vessel in the model, the outer catheter does not come to rest: while the tip is held, it travels 22 to 37 mm back and forth in 4.8 s.
  The tip hardly notices (0.2 mm rms at most). A slower offset, a more cautious fit, and a beam without slack or friction did not change that.
  One cause is the cost function: at full speed, feeding a catheter costs 44 times less than turning a joint, so the MPC feeds for the smallest
  gain. In nine test runs with 400 times that price, the travel fell from 25 to 7 mm (median) with the same tip error. It did not stop in all of
  them, and an even higher price did not help further. The results in this guide are without that price.

## 6. Checks

- **Every closed loop was computed again** with the older Python model, which shares no code with the compiled one, at
  every 48th step. For this MPC the tip agrees to 0.0004 mm and the stiffness to 0.004 %.
- **The slopes** of the tip and of its stiffness match finite differences to 0.15 % at 150 poses on six maps.
- **The limits of the robot** were recomputed from the stored joint angles. All five controllers keep them in all 100 runs, and so do
  all 300 runs with learning. Seven of the start poses are themselves 0.6 to 2.3 mm too close to the head, which is a tolerance of the map; this MPC
  corrects that in the first step.
- **Contact.** The compiled beam and the Python one agree in a vessel too: at 88 poses with contact the tip is the same to 0.0015 mm. The beam
  gets at most 0.5 mm into the wall.
- **Point magnets are good enough.** The ring magnets at the tips were compared with the point dipoles of the model. The
  force differs by 14 % at most when the centres are 3 mm apart, by 4 % at 5 mm and by 1 % at 8 mm. The tips are closer than 5 mm in 2 % of
  all steps.
- **Speed.** One solve of the model takes 0.21 ms and all its slopes 0.31 ms. A step of this MPC takes 37 ms (median) and
  86 ms (95 %), against the 100 ms that the rig allows. The search for other solutions has to run beside it, on
  another core. It takes 0.6 s (median), and a plan that it finds is used 1 s later; in 18 % of the cases that would be too
  early. The first plans take 39 s (123 s at most) on one core before the robot moves.

## 7. Limits

- **Simulation only.** The delay of the robot arm is not simulated.
- **The catheter cannot be built as specified**: the inner one does not fit through the ring magnet of the outer one. A wider ring fits, and
  the results hold with it; see the end of this section.
- **The MPC needs the tip in 3D.** The one camera of the rig sees a single plane.
- **It does not limit the force on the vessel wall**, it only reports it. The walls are springs of 60 N/m per point;
  section 8 repeats the runs with another wall.
- **The tip has to stay on the centre line** of the vessel, so tight bends need a wide vessel (up to 23.5 mm in radius, for *random 3*).
- **The beam has 24 straight pieces.** Its tip is 0.6 mm (median, 1.4 at most) from that of a beam with 96. So on the rig its stiffness has to be fitted with the same 24.
  Pieces that bend as arcs would about halve that error, by a first estimate.
- **The map is coarse** and covers only magnet poses close to the head. Where it has no way out, there is only the plan of an
  ordinary MPC. It also gives just one route to each kind of end pose, so it can miss a better one round the other side of the
  head, as in *down* (cost 6.5 instead of 7.4). A few random guesses beside the map would help with both.
- **Speed.** 3 % of the steps take longer than the 100 ms of the rig. With a vessel in the model a step takes 73 ms (median) and 280 ms (95 %),
  so that is not ready for the rig. Two things cost time. The plan is followed from the present shape at every step, which takes 40 to 60 ms on
  the designed paths. And a wall often keeps the tip a little off its path; the MPC then makes up to 18 more attempts to improve the plan.

**The ring magnet of the outer catheter** (`catheters.png`, to scale). The specification has one ring size for both catheters: 2.0 mm outside, with
a hole of 1.2 mm. That suits the inner catheter. But the ring of the outer one has to let the inner one through, and that is 1.8 mm thick, with
a 2.0 mm magnet at its tip. The ring is also smaller than the bore of the outer tube (2.5 mm), so there is nothing to fix it to.

A ring as wide as the outer tube fits: 3.5 mm outside, with a hole of 2.5 mm. That leaves 0.25 mm all round the inner magnet. Its length sets how strong it
is. The comparison was repeated with two lengths, on the four designed paths with 28 starts each. The numbers are for the five controllers
in the order of section 3, with this MPC last:

| Outer ring magnet | strength | tip lost or beam snapped, of 28 runs | from repulsion to attraction |
|---|---|---|---|
| 2.0 × 1.2 mm, 2 mm long (used in this guide) | 1 | 7, 7, 1, 1, **0** | 3, 3, 5, 9, **12** of 12 |
| 3.5 × 2.5 mm, 1 mm long | 1.17 | 8, 8, 1, 2, **0** | 3, 3, 6, 7, **12** of 12 |
| 3.5 × 2.5 mm, 2 mm long | 2.34 | 9, 8, 11, 4, **2** | 4, 6, 8, 9, **11** of 13 |

With the ring of 1 mm the results hold, and the firmest end poses change by 1 % at most. The ring of 2 mm is too strong: this MPC loses the tip in two runs on
the *loop*, both times with the two tips only 1 to 4 mm apart.

The model then needs one change. At close range a wide ring pushes less on the inner magnet than a point magnet of the same strength: 16 % less with
8 mm between the centres, 36 % less with 5 mm. So the present model is on the cautious side there, and the two are that close in only 4 % of the steps.

## 8. Contact with the vessel wall

In section 5 the walls are simple springs. Here the real beam meets the project's own contact model instead,
`simulation/magnetic_beam/contact.py`, without any change to it. It is a smooth penalty along the whole beam, $\tfrac12k\varphi_+^2$ per length, with
$k=10^8$ N/m² and $\varphi_+$ the depth in the wall. The controller stays as it is. If it knows the vessel, it still takes the walls for springs,
where the image shows them.

**The MPC still follows its path, if it learns** (`contact.png`; 20 runs per number, errors as in section 5):

| What the MPC learns | vessel not in the model: tip lost | tip error, mm | vessel in the model: tip lost | tip error, mm |
|---|---|---|---|---|
| nothing | 16 | 5.02 | 12 | 4.02 |
| offset | 1 | 0.28 | 2 | 0.25 |
| offset and Jacobian | 1 | 0.18 | 3 | 0.26 |
| **parameters and offset** | **0** | **0.26** | **0** | **0.14** |

- **The other wall changes little.** Run by run, the tip error differs from the one in section 5 by 0.01 mm (median).
- **The vessel in the model helps where the beam touches it.** With parameters and offset, the tip error during contact is then 0.22 instead
  of 0.57 mm (smaller in 12 of 15 runs, p = 0.02). And the beam is never held by the wall alone; without the vessel that happens in 4 of 20 runs.
- **Two weak points stay.** In *S-bend* the tip is up to 3.1 mm off. In *random 7* the outer catheter feeds on while the tip is held, and
  presses on the wall with up to 21 mN for 6 s. Nothing in the MPC limits that force.

**Contact belongs in the Jacobian.** At 496 poses of these runs that touch the wall, the controller's model was compared with a beam that differs from it
only in the wall. The offset is taken off, as in the controller:

| What the model knows of the vessel | Jacobian off by | predicted tip off after 0.1 s | after 1.6 s |
|---|---|---|---|
| nothing | 105 % | 0.21 mm | 1.5 mm |
| what the image shows (about 0.5 mm wrong) | 9 % | 0.02 mm | 0.10 mm |
| the true vessel | 5 % | 0.01 mm | 0.04 mm |

(Medians.) So an offset hides the missing wall for one step, but not over the horizon. The equations hardly change, and `dual_catheter_fast.c` has them already. With
$\mathbf F_i$ the force of the wall on point $\mathbf x_i$ of the beam, $\mathbf u$ the strains, $\mathbf z$ the inputs, and $\mathbf g_0$, $\mathbf H_0$ the
gradient and the Hessian of the energy without the wall:

```math
\mathbf g=\mathbf g_0-\sum_i\Bigl(\frac{\partial\mathbf x_i}{\partial\mathbf u}\Bigr)^{\!\top}\mathbf F_i,\qquad
\mathbf H=\mathbf H_0-\sum_i\frac{\partial}{\partial\mathbf u}\Bigl[\Bigl(\frac{\partial\mathbf x_i}{\partial\mathbf u}\Bigr)^{\!\top}\mathbf F_i\Bigr],\qquad
\mathbf J=\frac{\partial\mathbf p}{\partial\mathbf z}-\frac{\partial\mathbf p}{\partial\mathbf u}\,\mathbf H^{-1}\frac{\partial\mathbf g}{\partial\mathbf z} .
```

Friction is better left to the offset. With a coefficient of 0.2, the tip is 0.3 mm (median) apart between feeding forward and back. That is half a pixel of the
rig's camera, too little to fit a coefficient to.

**Is `contact.py` right?** (`wall_script.png`)

- **On its own, yes.** It finds the same nearest points as a search over the whole centre line, and its force is the slope of its energy to $10^{-7}$. Only exactly
  at a kink of the centre line of a narrowing vessel is the force 1 % off.
- **The law of the wall hardly matters.** At 40 poses in contact the tip is 0.10 mm (median, 0.20 at most) from where a perfectly rigid wall would hold it. With the
  springs of the MPC it is 0.03 mm.
- **How often the wall is checked does matter.** With a point every 0.8 mm along the beam the tip is 0.10 mm off, with one every 6.5 mm 0.48 mm (7.3 at most).
- **The plans for one catheter check it too rarely**, only at their 10 nodes, which are 3 to 13 mm apart. At 12 poses of the plans of 24 and 25 November the beam goes up to 1.6 mm
  through the wall between two nodes, and the tip is 1.1 mm (median) from that of a beam with 73 nodes. Without the wall it is 3.0 mm. A new fit of the
  stiffness at 25 to 50 mm of insertion does not repair that. With 19 nodes the tip is 0.4 mm off, with 37 nodes 0.1 mm.
- **In a vessel, a solve has to start from the shape before.** From a straight beam, one and the same pose gave tips more than 1 mm apart at 3 of the 12 poses. The
  plans do start from the shape before, and their tips come back within 0.02 mm.
- **The plans do not say where the beam touches.** Their columns `contact_active` and `minimum_clearance_m` are 0 and empty on every row, even where the wall pushes with 14 mN:
  `_contact_diagnostics` in `planning/offline_inverse_configuration.py` looks for names that the model does not use.

**Measuring contact.** The gap to the wall does not tell the force: between a light and a hard push it changes by hundredths of a millimetre only. The shape of the beam does tell it: look for the
pushes, at the points near the wall, that explain best what the camera sees. In simulation, seen from above with 0.25 mm of noise, this finds the total push to 2 % (median)
if beam and magnet are known exactly. With a beam that is 10 % stiffer, a magnet that is 10 % weaker, and friction, it is 19 % off.
