# An MPC that chooses between several solutions and learns the real beam

The inner tip can be held at one and the same point by many poses of the external magnet, and some of them hold it
ten times more firmly than others. This MPC compares these solutions before it moves, follows the best one, and corrects
its model from the measured tip on the way. This guide says what each script does, how to repeat the studies, and what came out.

- **To learn how it all works**, start in the folder `../from_scratch`. `STUDY_GUIDE.md` derives every equation and explains every
  controller, with exercises. `IMPLEMENTATION_GUIDE.md` builds the whole project in 22 small files to code along.
- **The paper** is `../paper/multisolution_mpc.tex`. What is still missing for it is in `MULTISOLUTION_PAPER_PLAN.md`.
- **How the routes are found**, and which gaps in the literature this fills, is in `ROUTE_FINDING_AND_GAPS.md`.

## What changed on 26 December 2026

Earlier versions of this guide described a first round of studies, without the weight of the two ring magnets. With it, some of those
conclusions do not hold. So the model and the controller changed, and every study was repeated.

| | First round | Now |
|---|---|---|
| Weight of the ring magnets | left out | 0.25 and 0.30 mN in blood |
| Each piece of the beam bends | at its end | in its middle (more accurate, at no cost) |
| External magnet | 30 × 30 mm | 50 × 50 mm or 30 × 30 mm |
| Limit on the stiffness ratio | 0.3 | 0.5, because poses below can be 1.6 mm from a snap |
| First guesses for the map | random | a formula: at each place of the magnet there are two ways at most |
| Plans | up to four, kept alive | one, chosen before the start |
| If no good plan starts from here | random guesses | the tip waits, or the robot lets go of it and takes hold again (*regrasp*) |

`DUAL_CATHETER_SETUP` chooses the setting. Each has its own folder for results, `runs/phase8d_dual_catheter_overlap_wide_ring` and:

| `DUAL_CATHETER_SETUP` | Name in the paper | Folder ends with |
|---|---|---|
| `50mm` (if nothing is said) | strong, with weight | `_weight_50mm` |
| `50mm_weightless` | strong, balanced | `_no_weight_50mm` |
| `30mm` | small, with weight | `_weight_30mm` |
| `30mm_weightless` | small, balanced | `_no_weight_30mm` |
| `first_round` | – | nothing (section 9) |

*Balanced* means that the tips carry themselves, as if they were made to float. Our instrument is not balanced. The two settings show what the
weight changes.

## Files

| File | What it does |
|---|---|
| `dual_catheter_fast.c`, `.py` | the beam model, the robot arm, the head and the vessel walls, compiled |
| `dual_catheter_paths.py` | the tip paths, the map of magnet poses that hold the tip, and the routes through it |
| `dual_catheter_multisolution_mpc.py` | the MPC, and four simpler controllers to compare it with |
| `dual_catheter_adaptive.py` | a real beam that differs from the model, and what the MPC learns about it |
| `dual_catheter_multisolution_study.py` | the studies. On 10 workers: `compare` 13 min, `unseen` 15, `restarts` 10, `weights` 13, `tuned` 3, `adapt` 13 |
| `dual_catheter_lumen_contact.py` | the learning runs again, with the project's own `contact.py` as the real wall (15 min) |
| `dual_catheter_equilibria.py` | energies, stable shapes and snaps (2 min) |
| `dual_catheter_two_sheets.py` | the formula for the two ways; the gate; where the two rings cancel (6 min) |
| `dual_catheter_snap_margin.py` | how far a pose is from a snap, in mm and degrees; how to pull back in an emergency (6 min) |
| `dual_catheter_route_search.py` | several plans, and searching on the way, against one plan |
| `check_lumen_contact.py`, `check_tip_magnets.py` | tests of `contact.py` (5 min) and of the push between the two tip magnets (1 min) |
| `dual_catheter_multisolution_numbers.py` | the numbers in this guide and in the paper, from the stored results (1 min) |
| `plot_dual_catheter_multisolution.py`, `plot_dual_catheter_route_search.py` | the figures (2 min). Those of the paper are drawn by `../paper/make_figures.py` |

```
python3 dual_catheter_multisolution_study.py compare unseen restarts weights tuned adapt 10
python3 dual_catheter_equilibria.py 6
python3 dual_catheter_multisolution_numbers.py
python3 plot_dual_catheter_multisolution.py
```

Put `DUAL_CATHETER_SETUP=30mm` (or another setting) in front of a command to change the setting. Runs that are stored already are not repeated.
Where this guide says "test runs", the numbers come from separate trials that are not part of these scripts.

Two measures of stability are used throughout:

- **Tip stiffness** $k$ (mN/m): the force that moves the tip by a small distance, in its weakest direction.
- **Stiffness ratio** $\rho$: 1 without magnets, 0 at the moment the beam snaps to another shape. Every plan keeps
  $\rho\ge0.5$.

## 1. How it finds the way round the head

A controller that uses the slope of the model asks: which small move helps now? On the way round the head, the tip
can first get softer, and only later much firmer. No small move looks good, so such a controller stays where it is. This
MPC finds the other side as follows.

1. **Map.** Before it moves, it works out which magnet poses hold the tip, for points all along the path and all the way
   round the head: 600 to 15,000 poses per path. At each place of the magnet there are two at most, one that pulls and one that pushes, and a formula
   gives the first guess for both (`DUAL_CATHETER_JACOBIAN_DERIVATION.md`, section 10). With 48 different first guesses at each of 11,920 random places, more than two turned up only twice.
2. **Routes.** A search through the map gives the cheapest way to end in each of six kinds of pose: attracting or
   repelling, each from the + side, from above, or from the − side. The search adds up the cost over the whole path, so
   it accepts a softer tip for a while if that pays off later.
3. **Plan from the map.** The cheapest route becomes joint and catheter motions, improved with the nonlinear model until nothing more is
   gained (SQP). If that gives no good plan, the next route is tried.
4. **Local plan.** The plan that an ordinary nonlinear MPC would find from the start pose is always made as well.
5. **Wait.** If neither keeps the limits and the path, the tip waits at its start, as briefly as possible, so that the magnet can get into place.
6. **Regrasp.** If it has a chance to be cheaper still, the robot lets go of the tip while it waits, and takes hold again in the pose from which the cheapest of all
   routes starts. It can do this right at the head: with the two rings 5.5 mm apart, their opposite moments cancel, and turning the magnet hardly moves the tip.
7. **Choice.** The robot follows the cheapest of these plans, and improves it at every step from where it now is.

The cost of a plan is the same for all of them, and for the one-solution MPC below:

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
100, 1000) until the plan keeps the limit. At the end, every command is checked once more. If it
would still break a limit, it is bent along that limit or cut short. This check uses nothing about the beam, and it is
the same for all controllers. The limit $\rho\ge0.5$ on the beam has a fixed price. There is no minimum distance between the two tips.

## 2. Paths and controllers

There are 20 tip paths. Four are designed (`paths.png` shows each in 3D, from the side and from above): *down* (the tip dips
15 mm towards the table), *side branch* (46 mm), *S-bend* (63 mm) and *loop* (79 mm). The other
16 are random curves of 44 to 58 mm (`paths_random.png`). All have trapezoidal timing and take 19.2 s, the loop 25.6 s. The tip is
then held for 4.8 s.

| Controller | How it looks ahead |
|---|---|
| Inverse Jacobian | one step, tip error only |
| Linear MPC | 15 steps along the slope of the model, tip error only |
| Linear MPC with stability | the same, with the cost of a soft tip and the limit on $\rho$ |
| Nonlinear MPC, one solution | the whole path with the nonlinear model, but only the local plan |
| Nonlinear MPC, several solutions | this MPC |

All have the same robot limits and the same last check. The model is perfect in this comparison.

## 3. What the controllers do on the same paths

In each setting, 100 runs: every path from its stiffest start pose and from four start poses drawn at random. A run is **lost** if the beam snaps or
the tip is more than 1 mm off. It ends **firm** if the last tip stiffness is within 10 % of the best that any controller reached on this path.
(`controllers.png` shows all runs, `tracking.png` the tip of every controller on its reference path.)

| Lost / firm at the end, of 100 | Strong, with weight | Strong, balanced | Small, with weight | Small, balanced |
|---|---|---|---|---|
| Inverse Jacobian | 10 / 2 | 28 / 0 | 77 / 0 | 30 / 0 |
| Linear MPC | 9 / 2 | 24 / 0 | 77 / 0 | 28 / 0 |
| Linear MPC with stability | 0 / 98 | 6 / 78 | 5 / 91 | 11 / 69 |
| Nonlinear, one solution | 0 / 100 | 4 / 92 | 3 / 96 | 5 / 91 |
| **Nonlinear, several solutions** | **0 / 100** | **0 / 100** | **0 / 100** | **0 / 100** |

**New starts.** The wait and the regrasp were added because some of these starts had no good plan. So the finished controller was tested again, from 400 starts
that had no part in its design, on the same paths:

| Lost / firm at the end, of 100 | Strong, with weight | Strong, balanced | Small, with weight | Small, balanced |
|---|---|---|---|---|
| Linear MPC with stability | 2 / 97 | 8 / 67 | 5 / 88 | 9 / 60 |
| Nonlinear, one solution | 0 / 100 | 4 / 90 | 3 / 95 | 4 / 86 |
| **Nonlinear, several solutions** | **0 / 100** | **0 / 100** | **0 / 100** | **0 / 99** |

- **Stability has to be in the problem.** Without it, 9 to 77 of 100 runs are lost, and almost none ends firm. Until the snap, the tip error shows nothing.
- **With the strong magnet and weight, that is enough.** There, choosing between solutions brings nothing on top. Starts that repel the tip are rare (10 of 100), and
  from all of them every controller with stability finds the way to a pull by itself.
- **In the other settings it is not.** In all 800 runs, this MPC loses none, the one with one solution 23, and the linear MPC with stability 46.
- **Starts on the same path are related, so the test counts paths.** On 10 of the 20 paths the one-solution MPC loses the tip or holds it over 10 % softer than this MPC at least once,
  and never the other way round (p = 0.002). With the new starts it is 11 paths (p = 0.001).
- **Which plan is the best?** In the first 400 runs the local one in 252, the one from the map in 125, and a regrasp in 23. A regrasp is only ever the best with balanced tips. With the new starts it is so in
  29, and in 7 of all 52 cases no other plan was good. With weight, the magnet has to carry the tip all the time, and a regrasp never pays.
- **From a push to a pull there are two ways, as the formula says.** In 108 of the first 400 runs of this MPC the magnet changes from one to the other. 43 times it does so with the tips less than 10 mm apart, where the two
  tip magnets nearly cancel (21 of them are planned regrasps, the others came out of the optimiser). In 63 of the other 65 it passes the gate, where the magnet needs its whole dipole (83 to 118 % by the formula).
- **The tip waits** in 30 of the first 400 runs and in 37 of the new ones, for 0.8 to 15 s, never with the strong magnet and weight.
- **The tips can close up.** The outer catheter can be fed right up to the inner tip, where the beam can hardly bend. Of the runs that the one-solution MPC loses with balanced
  tips, 8 of 9 end that way in the first comparison. This MPC sees that far ahead.
- **Random first guesses instead of the map:** from 63 of 400 starts, none of 20 guesses gives a good plan. From 6 starts, all with the strong magnet and balanced tips, the best guess is
  4 to 18 % cheaper than this MPC's plan. So the plan is good, but not always the best there is.
- **The weight of stability matters little.** With a quarter of it or four times as much, 762 of 800 plans end like the usual ones.
- **A better tuned competitor does not change the picture.** The linear MPC with stability got the same starts with stability counting 0.1, 0.3, 3 and 10 times as much. In the three settings in which it loses
  tips, even the best of the five weights for each run, picked afterwards, loses 13 of 300.

## 4. Predictions, energies and snaps

`predictions_down.png` (small, balanced) shows the solutions that the MPC can choose from at the start of *down*: the path of the magnet,
the cost, the tip stiffness along the path, and the energy it takes to push the tip aside. `predictions_side_branch.png`
shows the same for *side branch*. In the settings with weight, the starts that were looked at have one good plan only.

- **An attracting magnet adds stiffness, a repelling one takes it away.** With a magnet three times as strong, the
  attracted tip at the end of *down* would be held twice as firmly (59 instead of 28 mN/m), and the repelled one less
  firmly (7.1 instead of 9.4).
- **A snap announces itself** (`snaps.png`, strong magnet with weight, *random 11*, inverse Jacobian). After 6.1 s a second stable shape appears.
  The ridge between the two moves towards the beam, and the energy that keeps the beam in its shape falls from 66 to
  0.005 nJ within a second. Then the tip jumps by 24 mm. Along the path of this MPC the beam has one stable shape only.
- **In an emergency, take the magnet straight away from the middle of the head.** From none of 10,346 poses along the first 400 runs does the tip then snap (`dual_catheter_snap_margin.py stop`).
  Straight up, it snaps from 7 % of the poses with the small magnet and weight, because the field at the tip turns on this way.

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
by about as much: 6 to 23 mm in radius. The walls are either in the MPC's model (as the image shows them) or not at all.
The tip can start several mm off its path, so errors count from 1.6 s on.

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
$\rho\ge0.5$ therefore has to hold for a beam that is one standard deviation worse as well: softer by a factor $s$, and
with the two tips closer together by $\delta$. The part $p$ of $\rho$ that the push between the two tip magnets takes away depends only on the distance $d$ between
the tips and on the stiffness of the inner catheter. It is 0.01 at $d=2$ mm, but 0.6 at 0.9 mm. The MPC works out this curve once from the model,
so the check costs no extra solve:

```math
\rho_{\text{worse}}=1-s\,\bigl(1-\rho+p(d-\delta)-p(d)\bigr)\ \ge\ 0.5 .
```

At the start $s=1.28$ and $\delta=2.8$ mm, which keeps the tips about 4 mm apart. Both shrink as the fit becomes
surer, and the tips may then come closer. There is no fixed minimum distance.

**Stability does not count on the wall.** A vessel wall is about a thousand times stiffer than the tip. If its stiffness
counted in $k$ and $\rho$, leaning on the wall would look like a firm hold, and the MPC would do exactly that. So both say what
the tubes and the magnets give on their own, while the wall pushes with its present force.

**A plan follows the beam through its shapes.** In a vessel the beam can have several stable shapes at one and the same magnet pose, and
which one it takes depends on where it comes from. So with a vessel in the model, the plan is followed in small steps from the present shape of the beam.

**Results** (`adaptation.png`): 60 cases in each setting, each run with five levels of learning. 20 cases have no vessel, 20 have one that is not in the
MPC's model, and 20 have one that is.

| What the MPC learns | tip lost (> 5 mm), of 60: strong, with weight | strong, balanced | small, with weight | small, balanced | tip error, mm (small, with weight): no vessel | vessel not in the model | vessel in the model |
|---|---|---|---|---|---|---|---|
| nothing | 29 | 29 | 32 | 31 | 1.45 | 5.12 | 4.37 |
| offset | 2 | 0 | 12 | 4 | 0.10 | 0.30 | 0.48 |
| offset and Jacobian | 1 | 0 | 13 | 2 | 0.10 | 0.17 | 0.40 |
| **parameters and offset** | **0** | **0** | **0** | **0** | **0.09** | **0.22** | **0.17** |
| all three | 0 | 0 | 0 | 0 | 0.09 | 0.16 | 0.18 |

(Tip error: rms from 1.6 s until the tip arrives, median of 20 runs.)

- **Learn the beam parameters and an offset.** Then no run loses the tip, and it is never more than 4.2 mm off. An offset alone loses 18 of 240 runs, 12 of them with the
  small magnet and weight (p = 0.0005). With the parameters the tip error is also smaller, in 44 to 48 of 60 cases (p ≤ 2·10⁻⁵).
- **A learnt Jacobian brings nothing certain on top**, neither of an offset (p = 0.07 to 0.8) nor of the parameters.
- **Only the parameters tell the MPC more about poses where it has never been.** For the small magnet with weight:

| Error at these poses (median), offset → parameters and offset | no vessel | vessel not in the model | vessel in the model |
|---|---|---|---|
| tip stiffness | 13 → 3 % | 16 → 18 % | 8 → 12 % |
| stiffness ratio $\rho$ | 0.016 → 0.003 | 0.020 → 0.020 | 0.022 → 0.007 |
| tip | 1.5 → 0.5 mm | 6.4 → 5.0 mm | 3.9 → 1.7 mm |

  Without a vessel all three gains are certain in every setting (p ≤ 0.005). In a vessel the tip is always predicted better (p ≤ 0.004), but not the stiffness.
- **The vessel belongs in the model.** Without it, the MPC leans on walls that it does not know: in 3 or 4 of 20 runs the real beam is then held
  only by the wall for a while ($\rho<0$). With the vessel in the model that never happens.
- **The push on the wall** stays below 1.4 to 3.4 mN for 95 % of the time, depending on the setting. The peaks (18 to 34 mN) come from *random 3*, where the beam slides over the edge
  between two arms of the vessel. Real vessels are rounder there, so these peaks say little about a patient.
- **Two weak points are left.** At such edges the tip is up to 4.2 mm off for a moment. And in 4 to 12 of the 60 runs the
  outer catheter does not come to rest: while the tip is held, it travels 20 to 54 mm back and forth in 4.8 s. One cause is the cost
  function: at full speed, feeding a catheter costs 44 times less than turning a joint. In test runs of the first round, a higher price for feeding calmed it in most runs, but not in *side branch*.

## 6. Checks

- **Every closed loop was computed again** with the Python model, which shares no code with the compiled one, at
  every 48th step. For this MPC the tip agrees to 0.0006 mm and the stiffness to 0.004 % in all 800 runs. For the inverse Jacobian and the linear MPC there are two poses in which the two
  programs find different shapes: there $\rho$ is 0.002 and 0.003, so the beam is about to snap.
- **The slopes** match finite differences: those of the tip to 5·10⁻⁷ (6·10⁻⁷ in a vessel), those of $k$, $\rho$ and the push of the wall to 9·10⁻⁴.
- **The limits of the robot** were recomputed from the stored joint angles, with the beam as modelled and with learning. All controllers keep them in all runs (to 0.001 mm, and to 0.1 % of
  the speed limits).
- **The push between the two tip magnets.** The model puts 12 to 40 charges on the end faces of each magnet. Against magnets with 192 and 480
  charges, the tip is off by 0.02 mm at most from a distance of 2 mm between the tips on (`tip_magnets.png`). Point magnets are not good enough for the wide ring.
- **Speed.** One shape with its Jacobian and all slopes takes 0.23 ms. On an idle computer a step of this MPC takes 24 ms
  (median) and 58 ms (95 %), against the 100 ms that the rig allows. The map takes 45 s and the plans 27 s on one core before the robot moves (medians), and a regrasp 2 to 9 s more.

## 7. Limits

- **Simulation only.** There is no experiment with two catheters yet, and the delay of the robot arm is not simulated.
- **The strong magnet weighs 0.74 kg instead of 0.16 kg.** The present one can carry the rings from few places only: with weight, it is too weak at 79 % of the places, the strong one at 18 %.
- **The starts are new, the paths are not.** Both comparisons use the same 20 paths.
- **The plan is not proven to be the best.** The map keeps the magnet as close to the head as allowed, gives one route to each kind of final pose, and one regrasp is tried.
- **The MPC needs the tip in 3D.** The one camera of the rig sees a single plane.
- **The weight of the tubes is left out.** In blood they float a little, and would lift the tip by about 5 % of what the weight of the magnets lowers it. In air their weight is the largest force of all.
- **The tubes do not stretch in the model.** Real ones of plain PDMS do. In test runs of the first round, the simulated tubes stretched and the MPC did not know it. With
  10 cm of such tube the tip was at most 0.6 mm off without learning and 0.3 mm with it, and with a whole metre, down to the groin, 2.1 and 1.0 mm. No
  beam snapped. But tips that the model has closer together than about 3 mm would not come that close.
- **The push on the vessel wall is not limited** unless a limit is set (section 8).
- **The tip has to stay on the centre line** of the vessel, so tight bends need a wide vessel (up to 23 mm in radius). Only this MPC was tested in vessels.
- **Speed in a vessel.** With a vessel in the model a step takes 50 ms (median) and 323 ms (95 %), and 22 % of the steps take longer than 100 ms. That is not ready for the rig.

**The ring magnet of the outer catheter** (`catheters.png`, to scale). The paper of the instrument gives one ring size for both catheters: 2.0 mm outside, with
a hole of 1.2 mm. But the ring of the outer one has to let the inner one through, and that is 1.8 mm thick, with
a 2.0 mm magnet at its tip. So the outer catheter has a ring as wide as its own tube: 3.5 mm outside, with a hole of 2.5 mm, and 1 mm long. It is 1.17 times as strong. In the first round both rings
gave the same conclusions, and a ring of 2 mm length was worse than one of 1 mm: with the tips close together hardly any pose is stable, and the tip was lost in 3 of 28 test runs.
`DUAL_CATHETER_RING=paper` in front of a command brings back the ring of the paper.

**What the two tips do to each other** (`tip_magnets.png`). The magnets face each other, so they push apart: with up to 70 mN, when the lengths of the
two catheters differ by 2 mm. If the inner magnet slides into the ring (below 1.4 mm), it is pulled in instead, with 430 mN at 0.9 mm. In the model
the tubes do not stretch, so this force only bends the beam. The MPC keeps clear of the range where it matters through its limit on $\rho$ and its cost.

## 8. Contact with the vessel wall

In section 5 the walls are simple springs. Here the real beam meets the project's own contact model instead,
`simulation/magnetic_beam/contact.py`, without any change to it. It is a smooth penalty along the whole beam, $\tfrac12k\varphi_+^2$ per length, with
$k=10^8$ N/m² and $\varphi_+$ the depth in the wall. The controller stays as it is. If it knows the vessel, it still takes the walls for springs,
where the image shows them. This study was made for the small magnet with weight (`DUAL_CATHETER_SETUP=30mm`).

**The MPC still follows its path, if it learns** (`contact.png`; 20 runs per number, errors as in section 5):

| What the MPC learns | vessel not in the model: tip lost | tip error, mm | vessel in the model: tip lost | tip error, mm |
|---|---|---|---|---|
| nothing | 14 | 5.11 | 11 | 4.34 |
| offset | 5 | 0.30 | 6 | 0.45 |
| offset and Jacobian | 5 | 0.17 | 5 | 0.39 |
| **parameters and offset** | **0** | **0.22** | **0** | **0.18** |

(None against 11 lost with an offset alone: p = 0.001.)

- **The other wall changes little.** Run by run, the tip error differs from the one in section 5 by 0.01 mm (median).
- **The vessel in the model** makes the tip error during contact 0.22 instead of 0.35 mm, but in this setting that could be chance (smaller in 10 of 15 runs, p = 0.12). What is certain is that the beam is then never
  held by the wall alone; without the vessel that happens in 3 of 20 runs.
- **One weak point stays.** On *random 3* the beam slips over the edge between two arms of the vessel. At such an edge the push depends mostly on how the wall
  is modelled: in the worst step it is 709 mN here, and 34 mN with the springs. In 95 % of the time it is below 1.4 mN with both.

**Contact belongs in the Jacobian.** At 415 poses of these runs that touch the wall, the controller's model was compared with a beam that differs from it
only in the wall. The offset is taken off, as in the controller:

| What the model knows of the vessel | Jacobian off by | predicted tip off after 0.1 s | after 1.6 s |
|---|---|---|---|
| nothing | 111 % | 0.18 mm | 1.4 mm |
| what the image shows (about 0.5 mm wrong) | 9 % | 0.03 mm | 0.10 mm |
| the true vessel | 5 % | 0.01 mm | 0.05 mm |

(Medians.) So an offset hides the missing wall for one step, but not over the horizon.

**The Jacobian has the contact in it.** Each push of the wall enters the equations like one more magnet load
(`DUAL_CATHETER_JACOBIAN_DERIVATION.md`, Eq. 14 to 18). That gives the Jacobian of the tip in contact, and also how the push itself changes with every
input, $\partial N/\partial\mathbf z$.

**The MPC can limit the push with that slope**, but does not by default. `MOST_PUSH` in `dual_catheter_multisolution_mpc.py` sets the limit, in N. In
test runs of the first round, a limit of 5 mN lowered the hardest push from 44 to 16 mN, and one of 2 mN to
14 mN, with the same tip error. The limit is not kept exactly: it
is a price in the cost, and it holds for the push in the MPC's model, not for the real one.

**Is `contact.py` right?** (`wall_script.png`)

- **On its own, yes.** It finds the same nearest points as a search over the whole centre line, and its force is the slope of its energy to $10^{-7}$. Only exactly
  at a kink of the centre line of a narrowing vessel is the force 1 % off.
- **The law of the wall hardly matters.** At 32 poses in contact the tip is 0.08 mm (median, 0.21 at most) from where a perfectly rigid wall would hold it. With the
  springs of the MPC it is 0.02 mm.
- **How often the wall is checked does matter.** With a point every 0.8 mm along the beam the tip is 0.08 mm off, with one every 6.6 mm 0.6 mm (5.6 at most).
- **The plans for one catheter check it too rarely**, only at their 10 nodes, which are 3 to 13 mm apart. At 12 poses of the plans of 24 and 25
  November the beam goes up to 1.6 mm through the wall between two nodes, and the tip is 1.1 mm (median) from that of a beam with 73 nodes. Without
  the wall it is 3.0 mm. With 19 nodes the tip is 0.4 mm off, with 37 nodes 0.1 mm.
- **In a vessel, a solve has to start from the shape before.** From a straight beam, one and the same pose gave tips more than 1 mm apart at 3 of the 12 poses. The
  plans do start from the shape before, and their tips come back within 0.02 mm.
- **The plans do not say where the beam touches.** Their columns `contact_active` and `minimum_clearance_m` are 0 and empty on every row, even where
  the wall pushes with 14 mN: `_contact_diagnostics` in `planning/offline_inverse_configuration.py` looks for names that the model does not use.

**Measuring contact.** The gap to the wall does not tell the force: between a light and a hard push it changes by hundredths of a millimetre only. The
shape of the beam does tell it: look for the pushes, at the points near the wall, that explain best what the camera sees. In simulation, seen from
above with 0.25 mm of noise, this finds the total push to 3 % (median) if beam and magnet are known exactly. With a beam that is 10 % stiffer, a
magnet that is 10 % weaker, and friction, it is 24 % off.

## 9. The first round

Its results are still in `runs/phase8d_dual_catheter_overlap_wide_ring/multisolution`, and its scripts in commit `e3007fd0`. `DUAL_CATHETER_SETUP=first_round`
brings back the old model, but not the old controller. Of 100 runs, the five controllers of section 3 lost 30, 27, 7, 7 and 0. What it got wrong:

- **"Only the controller with several solutions always finds the way out of repulsion."** That is true for balanced tips. With weight there are few such starts (none with the small magnet), and from
  those the other controllers with stability find the way as well.
- **"Keep several plans alive."** In 300 runs of three settings the controller with several plans never changed its plan on the way, and ended no better than with one.
- **The limit $\rho\ge0.3$ was too low.** With the strong magnet, poses with a ratio of 0.3 to 0.4 can be 1.6 mm or 2.5° from a snap, and none above 0.5 is closer than 7 mm or 7°.
