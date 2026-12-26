# An MPC that chooses between several solutions and learns the real beam

The inner tip can be held at one and the same point by many poses of the external magnet, and some of them hold it
ten times more firmly than others. This MPC plans several of these solutions, moves along the best one, and corrects
its model from the measured tip on the way. This guide explains how it works and what the simulations show. The plan
for the paper is in `MULTISOLUTION_PAPER_PLAN.md`.

**To learn how all of this works**, start in the folder `../from_scratch`: `STUDY_GUIDE.md` derives every equation and explains every
controller, with exercises, and `IMPLEMENTATION_GUIDE.md` builds the whole project in 21 small files to code along.

**The outer catheter now carries a ring magnet that fits**, 3.5 mm wide with a hole of 2.5 mm, and 1 mm long. All studies were repeated
with it, and all numbers here are for it. Section 7 compares it with the ring of the paper, which does not fit over the inner catheter.

| File | What it does |
|---|---|
| `dual_catheter_fast.c`, `.py` | the beam model, the robot arm, the head and the vessel walls, compiled |
| `dual_catheter_paths.py` | the tip paths, the map of magnet poses that hold the tip, and the routes through it |
| `dual_catheter_multisolution_mpc.py` | the MPC, and four simpler controllers to compare it with |
| `dual_catheter_adaptive.py` | a real beam that differs from the model, and what the MPC learns about it |
| `dual_catheter_multisolution_study.py` | the studies, on 11 workers: controllers (17 min), random restarts (10 min), weight of stability in the plans (8 min) and for the linear MPC (3 min), learning (26 min) |
| `dual_catheter_equilibria.py` | energies, stable shapes and snaps (4 min) |
| `dual_catheter_lumen_contact.py` | the learning runs again, with the project's own `contact.py` as the real wall (11 min on 11 workers) |
| `check_lumen_contact.py`, `check_tip_magnets.py` | tests of `contact.py` (2 min) and of the push between the two tip magnets (1 min) |
| `dual_catheter_multisolution_numbers.py` | the numbers in this guide, from the stored results (1 min) |
| `plot_dual_catheter_multisolution.py` | the figures (1 min) |
| `dual_catheter_two_sheets.py`, `dual_catheter_route_search.py`, `dual_catheter_snap_margin.py` | how to find the solutions without random guesses, and how far a pose is from a snap: see `ROUTE_FINDING_AND_GAPS.md` |

```
python3 dual_catheter_multisolution_study.py compare restarts weights tuned adapt 10
python3 dual_catheter_equilibria.py 6
python3 dual_catheter_lumen_contact.py 8
python3 check_lumen_contact.py 5
python3 check_tip_magnets.py 5
python3 dual_catheter_multisolution_numbers.py
python3 plot_dual_catheter_multisolution.py
```

Results and figures go to `runs/phase8d_dual_catheter_overlap_wide_ring/multisolution/`. The results with the ring of the paper are still in
`runs/phase8d_dual_catheter_overlap/multisolution/`; `DUAL_CATHETER_RING=paper` in front of a command uses that ring and that folder.
Where this guide says "test runs", the numbers come from separate trials that are not part of these scripts.

Two measures of stability are used throughout:

- **Tip stiffness** $k$ (mN/m): the force that moves the tip by a small distance, in its weakest direction.
- **Stiffness ratio** $\rho$: 1 without magnets, 0 at the moment the beam snaps to another shape. Every plan keeps
  $\rho\ge0.3$.

## 1. How it finds the way round the head

A controller that uses the slope of the model asks: which small move helps now? On the way round the head, the tip
first gets softer, and only later much firmer. No small move looks good, so such a controller stays where it is. This
MPC finds the other side in four steps.

1. **Map.** Before it moves, it works out which magnet poses hold the tip, for points all along the path and all the way
   round the head: 3,444 to 16,528 poses per path. For each one it stores how firmly the tip is held.
2. **Routes.** A search through the map gives the cheapest way to end in each of six kinds of pose: attracting or
   repelling, each from the + side, from above, or from the − side. The search adds up the cost over the whole path, so
   it accepts a softer tip for a while if that pays off later. If the map has no route from the start, 20 random first guesses take
   its place: the magnet goes round the head to a random place and turns to a random direction.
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

| | snapped or lost the tip (> 1 mm) | ended within 10 % of the firmest pose found | the same, of the 41 starts in repulsion |
|---|---|---|---|
| Inverse Jacobian | 30 | 1 | 0 |
| Linear MPC | 27 | 0 | 0 |
| Linear MPC with stability | 7 | 64 | 14 |
| Nonlinear, one solution | 7 | 80 | 28 |
| **Nonlinear, several solutions** | **0** | **98** | **39** |

- **The start pose decides.** From the 59 starts in attraction, no controller loses the tip more than 7 times. From the
  41 starts in repulsion, the inverse Jacobian loses it in 23 and the linear MPC in 20.
- **Only this MPC always gets out of repulsion.** It takes the magnet round to attraction in all 41 of these runs, the
  one-solution MPC in 30, the linear MPC in 22 with stability and in 10 without, and the inverse Jacobian in 13.
- **That pays off.** Compared run by run with the one-solution MPC, the tip is held over 10 % more firmly at the end in 20 of
  the 100 runs, and in none over 10 % less. Most of this gain comes from the 41 starts in repulsion. From the other 59 starts, 59 runs end
  firmly, against 52 with one solution and 50 with the linear MPC with stability.
- **The tip error stays below 0.1 mm** in 99 of the 100 runs of this MPC. The largest is 0.64 mm, in a run whose start has no route on the map.
- **There is a new way to fail with this ring.** Nothing keeps the two tips apart any more, because the inner magnet fits into the ring. In
  6 of its lost runs the inverse Jacobian feeds the outer catheter right up to the inner tip, where the beam can hardly bend, and in 5 of them the tip is
  still off at the end. The same happens to the linear MPC (5 and 4), the one with stability (5 and 4) and the one-solution MPC (5 and 5).
  This MPC sees that far ahead and never loses the tip that way.
- **Random first guesses do almost as well as the map.** With 20 of them instead of the map, the best first plan is over
  10 % more expensive in 7 of the 86 starts from which the map has a route, and cheaper (by 6 to 16 %) in 3. In *down*, such a guess takes the magnet
  round the other side of the head, where the tip stays firmer on the way. The guesses take 52 s, the plans from the map 46 s (median).
  With neither of them, the plan of an ordinary MPC is over 10 % more expensive in 20 starts.
- **The weight of stability matters little.** The first plans from the 41 starts in repulsion end in attraction in 39 cases with the usual
  weight, in 37 with a quarter of it, and in 39 with four times as much. The end pose is over 10 % softer than with the usual weight in 3 cases and in 1.
- **A better tuned competitor does not change the picture.** The linear MPC with stability got the same 100 starts again, with stability counting 3, 10 and 30
  times more for it. It then loses 11, 11 and 14 runs (instead of 7), ends within 10 % of the firmest pose in 63, 66 and 67 (instead of 64), and gets from repulsion
  to attraction in 24, 25 and 26 of 41 (instead of 22). On single starts a higher weight does help. But even if the best of the four weights is chosen for every
  run afterwards, 6 runs are lost, 73 end firm, and 28 get out of repulsion. With this MPC it is 0, 98 and 41.
- **Where the map has no way out** (14 of the 100 starts, 11 of them in repulsion), the random guesses take its place. 12 of these runs end within 10 % of the
  firmest pose. From two of the starts, the plan of an ordinary MPC alone would lose the path.

Two examples:

| Final tip stiffness, mN/m | down, magnet starts above (`driven_down_4_0.png`) | side branch, starts on the + side (`driven_side_branch_3_0.png`) |
|---|---|---|
| Inverse Jacobian | 7.1 | 2.8, after a snap of 27 mm |
| Linear MPC | 7.1 | 2.6 |
| Linear MPC with stability | 10 | 3.0 |
| Nonlinear, one solution | 11 | 3.1 |
| **Nonlinear, several solutions** | **30** | **74** |

In *down*, the other controllers keep the magnet above the tip. The first two end in repulsion, the next two turn the
tip. This MPC takes the magnet round the head to a place beyond the crown and 60 mm below the catheters, and pulls the tip down from there.

## 4. Predictions, energies and snaps

`predictions_down.png` shows the solutions that the MPC can choose from at the start of *down*: the path of the magnet,
the cost, the tip stiffness along the path, and the energy it takes to push the tip aside. `predictions_side_branch.png`
shows the same for *side branch*.

- **An attracting magnet adds stiffness, a repelling one takes it away.** With a magnet three times as strong, the
  attracted tip in *side branch* would be held three times as firmly (211 instead of 74 mN/m), and the repelled one less
  firmly (2.6 instead of 3.1).
- **A snap announces itself** (`snaps.png`, S-bend, inverse Jacobian). A second stable shape appears about 0.5 s before the snap.
  The ridge between the two moves towards the beam, and the energy that keeps the beam in its shape falls from 41 to
  0.06 nJ. Then the tip jumps 26 mm. Along the path of this MPC the beam has one stable shape only. All controllers on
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
by about as much: 6.5 to 19.5 mm in radius. The walls are either in the MPC's model (as the image shows them) or not at all.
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
on each other. The part $p$ of $\rho$ that this push takes away depends only on the distance $d$ between the tips and on the stiffness
of the inner catheter. With the ring used here it is 0.02 at $d=2$ mm, but 0.6 at 0.9 mm. The MPC works out this curve once from the model,
so the check costs no extra solve:

```math
\rho_{\text{worse}}=1-s\,\bigl(1-\rho+p(d-\delta)-p(d)\bigr)\ \ge\ 0.3 .
```

At the start $s=1.28$ and $\delta=2.8$ mm, which keeps the tips about 4 mm apart. Both shrink as the fit becomes
surer, and the tips may then come closer. There is no fixed minimum distance. The levels that learn without a fit have
the same check, but for them it stays as it is at the start.

**Stability does not count on the wall.** A vessel wall is about a thousand times stiffer than the tip. If its stiffness
counted in $k$ and $\rho$, leaning on the wall would look like a firm hold, and the MPC would do exactly that. So both say what
the tubes and the magnets give on their own, while the wall pushes with its present force.

**A plan follows the beam through its shapes.** In a vessel the beam can have several stable shapes at one and the same magnet pose, and
which one it takes depends on where it comes from. In *S-bend*, for example, two arms of the vessel meet in a sharp edge, and the beam can
catch on it with one point or with another. If each point of a plan is solved on its own, the plan can rely on a shape that the beam never
gets into: the tip was then up to 5.7 mm off, although the model was perfect. So with a vessel in the model, the plan is followed in
small steps from the present shape of the beam. In the same test, the error is now 0.08 mm at most.

**Results** (`adaptation.png`): 60 cases, each run with five levels of learning. 20 cases have no vessel, 20 have one that is not in the
MPC's model, and 20 have one that is. In 32 of the 40 cases with a vessel the beam touches its wall, for about half of the time.

| What the MPC learns | tip lost (> 5 mm), of 60 | tip error, mm: no vessel | vessel not in the model | vessel in the model |
|---|---|---|---|---|
| nothing | 36 | 1.90 | 5.01 | 3.89 |
| offset | 6 | 0.10 | 0.31 | 0.29 |
| offset and Jacobian | 3 | 0.11 | 0.18 | 0.26 |
| **parameters and offset** | **0** | **0.09** | **0.29** | **0.15** |
| all three | 0 | 0.10 | 0.19 | 0.20 |

(Tip error: rms from 1.6 s until the tip arrives, median of 20 runs.)

- **Learn the beam parameters and an offset.** Then no run loses the tip, and the tip is never more than 2.9 mm off. An offset alone loses 6 runs (p = 0.03),
  and in 8 the beam snaps. With the parameters the tip error is also smaller in 47 of the 60 cases, by 13 % (median, p < 0.0001). In one of these
  runs the beam still slips twice, by 2 mm (*random 2*, see below).
- **A learnt Jacobian brings nothing certain on top** (better in 35 of 60 cases with an offset, in 19 of 60 with the parameters). It makes the
  catheters restless: while the tip is held, they travel 17 instead of 10 mm (median, p < 0.0001). Only where the vessel is not in the model may it
  help (0.19 instead of 0.29 mm, p = 0.13).
- **Only the parameters tell the MPC more about poses where it has never been**, such as the end poses of the plans in reserve:

| Error at these poses (median) | no vessel | vessel not in the model | vessel in the model |
|---|---|---|---|
| tip stiffness: offset → parameters and offset | 8.6 → 4.5 % | 20 → 14 % | 13 → 6 % |
| stiffness ratio $\rho$ | 0.010 → 0.003 | 0.035 → 0.019 | 0.023 → 0.009 |
| tip | 1.7 → 0.4 mm | 5.2 → 4.2 mm | 3.3 → 1.2 mm |

  Without a vessel all three gains are certain (p < 0.001). In a vessel only the gain in the tip is (p ≤ 0.01), the others could be chance.
- **The vessel belongs in the model.** Without it, the MPC leans on walls that it does not know. In 4 of 20 runs the real beam is then held
  only by the wall for a while ($\rho<0$). With the vessel in the model that never happens, although $\rho$ falls to 0.05 in one run.
- **The push on the wall** stays below 2.1 mN for 95 % of the time, and below 4.8 mN for 99 %. The peak is 44 mN. All pushes over 10 mN come from
  *random 2* and *random 3*, where the beam slides over the edge between two arms of the vessel: one point of it is pushed by one arm, and the next,
  1 mm further, by the other. In 11 of the 16 vessels some bend of the path has a smaller radius than the vessel, and that leaves such an edge on the
  inside of the bend. Real vessels are rounder there. So these peaks say little about a patient, and the vessels need rounded bends before a paper can
  give them.
- **Two weak points are left.** At such edges the tip is up to 2.9 mm off for a moment (*S-bend*, *random 2* and *3*). In *random 7* it is 2.7 mm off
  when the real beam has already left the wall and the model, whose vessel is not quite the real one, still has it there. And in 10 of the 60 runs the
  outer catheter does not come to rest: while the tip is held, it travels 20 to 54 mm back and forth in 4.8 s, and the tip is 0.1 to 1.0 mm off (rms).
  With the ring of the paper, a slower offset, a more cautious fit, and a beam without slack or friction did not change that. One cause is the cost
  function: at full speed, feeding a catheter costs 44 times less than turning a joint, so the MPC feeds for the smallest gain. In test runs of nine
  of these cases with 400 times that price, the travel fell from 26 to 8 mm (median) and the tip error stayed the same on the way. But in
  *side branch* the travel stayed and the error grew, and in one *S-bend* run the tip got stuck 1.4 mm off. So the price is not switched on.

## 6. Checks

- **Every closed loop was computed again** with the older Python model, which shares no code with the compiled one, at
  every 48th step. For this MPC the tip agrees to 0.0004 mm and the stiffness to 0.003 %.
- **The slopes** match finite differences at 150 poses on six maps: those of the tip to 5·10⁻⁸ (relative), those of the tip stiffness and of $\rho$ to 0.1 %.
- **The limits of the robot** were recomputed from the stored joint angles. All five controllers keep them in all 100 runs, and so do
  all 300 runs with learning. Three of the start poses are themselves 0.8 to 3.2 mm too close to the head, which is a tolerance of the map; this MPC
  corrects that in the first step.
- **Contact.** The compiled beam and the Python one agree in a vessel too: at 189 poses with contact the tip is the same to 0.0002 mm (95 %; 0.02 mm
  at most). The beam gets at most 0.6 mm into the wall.
- **The push between the two tip magnets.** The model puts 12 to 40 charges on the end faces of each magnet. Against magnets with 192 and 480
  charges, the tip is off by at most 0.16 mm, and from a distance of 2 mm between the tips on by 0.007 mm (`tip_magnets.png`). Point magnets, which an earlier
  version used, are not good enough for the wide ring: with the tips 2 mm apart they push six times too hard, and below 1.4 mm in the wrong direction.
- **The QP solver.** 811 QPs that an earlier version of it left unsolved were compared with OSQP. All are solved now, and none is worse. Those had made
  the simpler controllers stand still for some steps, so every study was repeated.
- **Speed.** One solve of the model takes 0.16 ms and all its slopes 0.08 ms, in contact with a vessel 0.20 and 0.10 ms. A step of this MPC takes 30 ms
  (median) and 73 ms (95 %), against the 100 ms that the rig allows. The search for other solutions has to run beside it, on
  another core. It takes 0.2 s (median), and a plan that it finds is used 1 s later; in 0.5 % of the cases that would be too
  early. The first plans take 50 s (156 s at most) on one core before the robot moves.

## 7. Limits

- **Simulation only.** The delay of the robot arm is not simulated.
- **The weight of the two tip magnets is missing, and it is not small.** It is 0.25 and 0.30 mN in blood, while the external magnet pulls or pushes the
  inner one with 0.1 to 1.2 mN. In the start pose of *side branch* it lowers the tip by 7 mm. In the small map of `../from_scratch` it leaves 599 of 814
  poses for *down*, but only 85 of 1973, 68 of 1429 and 99 of 1543 for *side branch*, *S-bend* and *loop*, and only 7 of the 1273 poses that
  repel the tip. So most of the 41 starts in repulsion (section 3) would not exist. A bigger ring does not help, because its moment and its weight both grow with its
  volume. A stronger external magnet brings the poses back: with one of 50 × 50 mm instead of 30 × 30 mm, a small map of the same kind has 4511 instead
  of 851. **But choosing between solutions brought nothing in the 30 starts tried with weight**, five on *down* with the present magnet and 25 on all four paths
  with the larger one. The linear MPC with stability and the plan with one solution ended as firmly as the best of several plans (within 3 %). Only the inverse
  Jacobian still ends softly (10 mN/m instead of 67 on *side branch*, after coming close to a snap). In the same test without weight, the linear MPC with stability
  ended over 10 % softer in 5 of 10 strongly repelling starts, and in none of 17 others. With weight, no strongly repelling start has a way to the end of
  its path. **So all studies have to be repeated with the weight before they are published.**
- **The tubes do not stretch in the model.** Real ones of plain PDMS do. In test runs the simulated tubes stretched and the MPC did not know it. With
  10 cm of such tube the tip was at most 0.6 mm off without learning and 0.3 mm with it, and with a whole metre, down to the groin, 2.1 and 1.0 mm. No
  beam snapped, and the tip was held as firmly at the end. But tips that the model has closer together than about 3 mm would not come that close.
- **The MPC needs the tip in 3D.** The one camera of the rig sees a single plane.
- **The push on the vessel wall is not limited** unless a limit is set (section 8). The walls are springs of 60 N/m per point;
  section 8 repeats the runs with another wall.
- **The tip has to stay on the centre line** of the vessel, so tight bends need a wide vessel (up to 19.5 mm in radius, for *loop* and *random 3*).
- **The beam has 24 straight pieces.** Its tip is 0.6 mm (median, 1.4 at most) from that of a beam with 96. So on the rig its stiffness has to be
  fitted with the same 24. Now each piece bends at its end. If it bent in its middle, the error would be 0.14 mm or less in four poses where it now is
  0.07 to 4.9 mm, at no extra cost (`../from_scratch/IMPLEMENTATION_GUIDE.md`, "Changing things").
- **The map is coarse** and covers only magnet poses close to the head. Where it has no way out (14 of 100 starts), 20 random guesses take its place.
  That was added because one run with the new ring lost its path without them. The map also gives just one route to each kind of end pose, so it can
  miss a better one round the other side of the head, as in *down* (6 and 16 % cheaper in two starts). A few random guesses in every run would help
  with that too. Better than guessing where there is no way out: let the tip wait at the start (`ROUTE_FINDING_AND_GAPS.md`).
- **Speed.** 1.3 % of the steps take longer than the 100 ms of the rig. With a vessel in the model a step takes 42 ms (median) and 246 ms (95 %), and
  19 % take longer than 100 ms, so that is not ready for the rig. Two things cost time. The plan is followed from the present shape at every step. And
  a wall often keeps the tip a little off its path; the MPC then makes up to 18 more attempts to improve the plan.

**The ring magnet of the outer catheter** (`catheters.png`, to scale). The paper gives one ring size for both catheters: 2.0 mm outside, with
a hole of 1.2 mm. That suits the inner catheter. But the ring of the outer one has to let the inner one through, and that is 1.8 mm thick, with
a 2.0 mm magnet at its tip. So the outer catheter now has a ring as wide as its own tube: 3.5 mm outside, with a hole of 2.5 mm, which leaves 0.25 mm all
round the inner magnet. With a length of 1 mm it is 1.17 times as strong as the ring of the paper. The numbers are for the five controllers in the order of
section 3, with this MPC last, 100 runs each:

| Outer ring magnet | tip lost or beam snapped | within 10 % of the firmest pose | from repulsion to attraction |
|---|---|---|---|
| 2.0 × 1.2 mm, 2 mm long (the paper's, does not fit) | 26, 24, 9, 2, **0** | 1, 0, 60, 89, **97** | 7, 8, 16, 33, **40** of 40 |
| 3.5 × 2.5 mm, 1 mm long (used here) | 30, 27, 7, 7, **0** | 1, 0, 64, 80, **98** | 13, 10, 22, 30, **41** of 41 |

(The first row is from an earlier version of the scripts, with point magnets and the old QP solver.)

- **The conclusions are the same.** The firmest pose of each path attracts the tip, only this MPC always finds the way out of repulsion, and the
  linearised controllers lose about as many runs.
- **The gap to the one-solution MPC is wider:** 20 instead of 8 runs end over 10 % firmer with this MPC.
- **A ring of 2 mm is worse than one of 1 mm.** Its firmest poses are up to 23 % firmer, but with the tips 1.3 to 2 mm apart hardly any pose is
  stable, and that is in the way. In 28 test runs, this MPC lost the tip in 3 (all on *loop*, with the tips 0.5 mm apart) and ended within 10 % of the
  firmest pose in 8. With the 1 mm ring that is 0 and 27.

**What the two tips do to each other** (`tip_magnets.png`). The magnets face each other, so they push apart: with up to 70 mN, when the lengths of the
two catheters differ by 2 mm. If the inner magnet slides into the ring (below 1.4 mm), it is pulled in instead, with 430 mN at 0.9 mm. In the model
the tubes do not stretch, so this force only bends the beam. No minimum distance was added. The MPC keeps clear of the range where it matters through
its limit on $\rho$ and its cost.

## 8. Contact with the vessel wall

In section 5 the walls are simple springs. Here the real beam meets the project's own contact model instead,
`simulation/magnetic_beam/contact.py`, without any change to it. It is a smooth penalty along the whole beam, $\tfrac12k\varphi_+^2$ per length, with
$k=10^8$ N/m² and $\varphi_+$ the depth in the wall. The controller stays as it is. If it knows the vessel, it still takes the walls for springs,
where the image shows them.

**The MPC still follows its path, if it learns** (`contact.png`; 20 runs per number, errors as in section 5):

| What the MPC learns | vessel not in the model: tip lost | tip error, mm | vessel in the model: tip lost | tip error, mm |
|---|---|---|---|---|
| nothing | 16 | 5.01 | 12 | 3.89 |
| offset | 3 | 0.31 | 5 | 0.23 |
| offset and Jacobian | 2 | 0.18 | 5 | 0.23 |
| **parameters and offset** | **0** | **0.30** | **0** | **0.13** |

(None against 8 lost with an offset alone: p = 0.008.)

- **The other wall changes little.** Run by run, the tip error differs from the one in section 5 by 0.01 mm (median).
- **The vessel in the model helps where the beam touches it.** With parameters and offset, the tip error during contact is then 0.16 instead
  of 0.49 mm (smaller in 14 of 16 runs, p = 0.0006). And the beam is never held by the wall alone; without the vessel that happens in 4 of 20 runs.
- **Two weak points stay.** On *random 2* and *random 3* the beam slips over the edge between two arms of the vessel, as in section 5. The tip then
  jumps by 2 to 4 mm in 4 of the 40 runs. (The largest error, 3.5 mm, is again in *random 7*.) At such an edge the push depends mostly on how the wall
  is modelled: in the worst step it is 823 mN here, and 16 mN with the springs. In the runs on all other paths it stays below 13 mN. The outer
  catheter is as restless as in section 5.

**Contact belongs in the Jacobian.** At 501 poses of these runs that touch the wall, the controller's model was compared with a beam that differs from it
only in the wall. The offset is taken off, as in the controller:

| What the model knows of the vessel | Jacobian off by | predicted tip off after 0.1 s | after 1.6 s |
|---|---|---|---|
| nothing | 104 % | 0.22 mm | 1.6 mm |
| what the image shows (about 0.5 mm wrong) | 9 % | 0.03 mm | 0.10 mm |
| the true vessel | 6 % | 0.01 mm | 0.04 mm |

(Medians.) So an offset hides the missing wall for one step, but not over the horizon.

**The Jacobian has the contact in it, and it is faster than before.** Each push of the wall enters the equations like one more magnet load
(`DUAL_CATHETER_JACOBIAN_DERIVATION.md`, Eq. 14 to 18). That gives the Jacobian of the tip in contact, and also how the push itself changes with every
input, $\partial N/\partial\mathbf z$. Both match finite differences at 517 poses in contact along the closed loops: the tip to 6·10⁻⁷, the push to
5·10⁻⁴ (relative). In contact, a shape with all slopes takes 0.30 ms; before, without the slope of the push, it took 0.77 ms.

**The MPC can limit the push with that slope**, but does not by default. `MOST_PUSH` in `dual_catheter_multisolution_mpc.py` sets the limit, in N. In
test runs of the 20 cases of section 5 with the vessel in the model, a limit of 5 mN lowered the hardest push from 44 to 16 mN, and one of 2 mN to
14 mN. The tip error stayed the same (0.15 to 0.17 mm, median), and at its worst it fell from 2.7 to 2.1 and 1.9 mm. The limit is not kept exactly: it
is a price in the cost, and it holds for the push in the MPC's model, not for the real one.

Friction is better left to the offset. With a coefficient of 0.2, the tip is 0.3 mm (median) apart between feeding forward and back, and 3 mm at one
pose in ten. That is half a pixel of the rig's camera, too little to fit a coefficient to.

**Is `contact.py` right?** (`wall_script.png`)

- **On its own, yes.** It finds the same nearest points as a search over the whole centre line, and its force is the slope of its energy to $10^{-7}$. Only exactly
  at a kink of the centre line of a narrowing vessel is the force 1 % off.
- **The law of the wall hardly matters.** At 42 poses in contact the tip is 0.09 mm (median, 0.27 at most) from where a perfectly rigid wall would hold it. With the
  springs of the MPC it is 0.04 mm.
- **How often the wall is checked does matter.** With a point every 0.8 mm along the beam the tip is 0.09 mm off, with one every 6.5 mm 0.66 mm (8.6 at most).
- **The plans for one catheter check it too rarely**, only at their 10 nodes, which are 3 to 13 mm apart. At 12 poses of the plans of 24 and 25
  November the beam goes up to 1.6 mm through the wall between two nodes, and the tip is 1.1 mm (median) from that of a beam with 73 nodes. Without
  the wall it is 3.0 mm. A new fit of the stiffness at 25 to 50 mm of insertion does not repair that. With 19 nodes the tip is 0.4 mm off, with 37
  nodes 0.1 mm.
- **In a vessel, a solve has to start from the shape before.** From a straight beam, one and the same pose gave tips more than 1 mm apart at 3 of the 12 poses. The
  plans do start from the shape before, and their tips come back within 0.02 mm.
- **The plans do not say where the beam touches.** Their columns `contact_active` and `minimum_clearance_m` are 0 and empty on every row, even where
  the wall pushes with 14 mN: `_contact_diagnostics` in `planning/offline_inverse_configuration.py` looks for names that the model does not use.

**Measuring contact.** The gap to the wall does not tell the force: between a light and a hard push it changes by hundredths of a millimetre only. The
shape of the beam does tell it: look for the pushes, at the points near the wall, that explain best what the camera sees. In simulation, seen from
above with 0.25 mm of noise, this finds the total push to 3 % (median) if beam and magnet are known exactly. With a beam that is 10 % stiffer, a
magnet that is 10 % weaker, and friction, it is 22 % off.
