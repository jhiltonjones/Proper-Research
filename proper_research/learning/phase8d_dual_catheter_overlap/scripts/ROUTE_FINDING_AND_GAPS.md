# Finding the routes without random guesses, and gaps the paper could fill

**In short**

- **Random guesses are not needed.** For a given place of the external magnet and length of the outer catheter, two directions of the dipole at
  most hold the tip (13 exceptions in 211,444 cases): one pulls it, the other pushes it. Both follow from a formula. The map then tells which places to go through.
- **One plan is enough.** If the MPC plans only the cheapest route of the map before it starts, 99 of 100 runs end firm. With all plans
  and the random guesses it is 98. The computing before the start falls from 50 s to 8 s (median). In 60 runs with a wrong model, one plan did as well as several, too.
- **Random configurations during navigation hardly help.** The magnet has to change from pushing to pulling early in the run, so what
  they find comes too late. With the real magnet they could also make the tip snap.
- **Vector quantization finds the same two directions from data**, but the formula is better. It is worth a try where there is no
  formula, for example with several external magnets.
- **Gaps to fill first:** a stability margin in millimetres and degrees of the magnet, the rule of the two directions as the reason
  why a choice is needed at all, and a tip that may wait.

All results are simulations *without the weight of the ring magnets* and with a perfect model, unless the text says otherwise. A run
ends **firm** if the last tip stiffness is within 10 % of that of the firmest pose there, and it is **lost** if the tip is more than 1 mm off its path or
snaps. **Test runs** are separate trials that are not part of the cleaned scripts.

## 1. Why there are two directions at most

Hold the magnet at one place and the outer catheter at one length. Which directions $d$ of the dipole keep the tip on its target? The forces and torques on the ring magnets are
linear in $d$. Close to the shape that the beam would take under a force at its tip alone, the tip stays on the target if

```math
A\,d=b .
```

These are two equations, one for each direction across the end of the beam. The feed of the inner catheter takes care of the third. The
vectors that solve them form a line, and the unit vectors a sphere. A line meets a sphere in two points at most:

```math
d=m_0\pm\sqrt{1-|m_0|^2}\;n,\qquad m_0=A^{+}b .
```

Here $n$ is the direction of the line. The length $|m_0|$ is the part of the dipole that is needed to bend the beam. At $|m_0|=1$ the
two directions become one, and beyond it the magnet is too weak at this place. Newton's method then makes both directions exact.

What follows from this:

- **The poses form two sheets over the head**, one that pulls and one that pushes. In the maps of the 20 paths, 211,431 of 211,444
  combinations of place, target and outer length have one or two solutions, and only 13 have more. Of the pairs, 92 % are a pull and a push.
- **There is one gate between the sheets: $|m_0|=1$.** Of the 41 runs that start in repulsion, 40 go through it, at $|m_0|=0.96$
  (median, 0.86 to 1.58; the formula is an approximation).
- **They do so early:** after 3.6 s and 8 % of the path (median), and at the latest at 47 %. So the first choice decides the run.

![**The two ways to hold the tip.** **a, b:** one place of the magnet in the mid plane, tip 7.5 mm below the axis; both directions are within all limits. **c:** share of all allowed poses found, at 2,980 random combinations of magnet place, target and length of the outer catheter. **d:** all 40 runs that change from push to pull, over the time from the change. Where a line leaves the top, the target is less than 2 mm off the straight line, and from that place the magnet can bend the beam in one direction only.](../../runs/phase8d_dual_catheter_overlap_wide_ring/multisolution/two_ways.png)

## 2. What I tried

| Idea | Taken from | Result | Use it? |
|---|---|---|---|
| Formula for the two directions | the model | **98.8 %** of the poses after 2 tries per place | **yes** |
| Vector quantization: 2 to 16 typical directions, learnt from the poses of the other 19 paths | signal compression | 89.9 % after 2 tries, 97.3 % after 4, 99.9 % after 16 | only where there is no formula |
| Random directions | – | 44.7 % after 2 tries, 97.9 % after 16 | as a check before the start |
| Separate peaks of the stiffness at the end of the path, instead of six hand-made kinds of route | topology | no better plans. 62 of 100 starts have one peak only (test runs) | no |
| Plan one route instead of four | – | as good in closed loop, 6 times faster | **yes** |
| Let the tip wait at the start | contouring control of machine tools | gives a route to all 14 starts that had none | **yes** |
| Random configurations during navigation | sampling-based control | 29 instead of 28 of 41 runs end firm | no |

The present map tries directions in a different way and already has 96.9 to 99.8 % of the poses that the formula finds on four paths. So the
map can stay as it is. The formula is not faster for a whole map (20 to 54 s of computing instead of 10 to 32 s). Its value is the insight, and that
it needs no luck.

### How many plans, and when

| What the MPC does | 41 starts in repulsion: firm / lost | 59 other starts: firm / lost |
|---|---|---|
| only the plan that it finds without the map | 28 / 3 | 53 / 4 |
| the same, and random configurations on the way | 29 / 2 | – |
| the same, and random places with the formula on the way | 28 / 3 | – |
| the same, and the map on the way | 29 / 2 | – |
| **one plan from the map before the start** | **40 / 0** | **59 / 0** |
| up to four plans from the map and the random guesses before the start (as now) | 39 / 0 | 59 / 0 |

- **One plan** takes 8 s of computing (median, 34 s at most), all plans 50 s (156 s at most), each on one core. If no plan comes out of the cheapest route, the next one is tried.
- **Only one start ends clearly softer with one plan:** *random 6 any 0* ends with 0.56 of the best stiffness, instead of 0.94.
- **Keeping other plans alive hardly matters.** With all plans, the MPC changes its plan in 3 of 100 runs. In 70 starts only one plan is left
  anyway, once those that lead to the same solution are merged.
- **The same holds with a wrong model.** I repeated the 60 cases of the study on learning (wrong stiffness and magnet, slack, vessels), with only the cheapest plan and no look at the map on the way. With all
  plans, the MPC changed its plan in 16 of them. With one plan, the tip is lost in none either. It ends over 10 % softer in 2 runs and over 10 % firmer in 1. The clearest loss is *S-bend* in a vessel, 13 instead of
  33 mN/m. (In 4 runs the beam leans on the wall at the end, so its own stiffness says nothing.)
- **Waiting replaces the random guesses.** From 14 starts the map has no route, not because there is no way, but because the tip leaves too soon for it. If the
  tip waits for 0.8 to 6.4 s, all 14 have one, and all 14 end firm. With random guesses it was 12.
- **On the way it is too late.** A second core tried 178 random configurations; 21 became plans that could be used, and 3 runs changed to one. Even
  the map does no better there, although 75 of its 205 candidates could be used.

## 3. What I would change in the controller

1. **Plan one route from the map before the start**, and a second one only if the first fails.
2. **Let the tip wait** if there is no route, instead of guessing. If waiting does not help either, refuse to start.
3. **Keep the random guesses as a check before the start:** if they find something clearly better, the map is too coarse there.
4. **Look at the map again on the way only after a surprise**, such as a snap or a tip that is far off.
5. **Never try random configurations with the real magnet.** The closest snap I found was 1.5 mm or 1.4° away. Small, known motions
   are different: they could help the MPC to learn the beam (section 4, last row but one).

I have not built this into the MPC. The old way is still there, and `dual_catheter_route_search.py` shows the new one.

## 4. Gaps in the literature

Ranked by what they would add to this paper for the work they need. "Not found" means not found in a limited search, see section 7.

| | Gap | What exists | Idea from | What I measured | Work |
|---|---|---|---|---|---|
| **1** | **How far is the next snap, in mm and degrees of the magnet?** | Stiffness or an eigenvalue ([Edelmann 2017](https://journals.sagepub.com/doi/abs/10.1177/0278364916683443), [Peyron 2018](https://ethz-msrl-publications.netlify.app/publication/2018/07/13/bifurcations)). For other continuum robots, the *force* that makes them unstable ([Zaccaria 2024](https://doi.org/10.1109/tro.2024.3428432), [Briot 2026](https://doi.org/10.1115/1.4071691)). Not found: a margin in the motion of the magnet | power networks: distance to the collapse of the voltage ([Dobson and Lu 1993](https://minds.wisc.edu/items/a28a97bc-4f84-49fd-be29-ef8ad758067b/full)) | the present limit allows poses that snap after 1.5 mm or 1.4° | small |
| **2** | **How many poses of the magnet hold a given tip?** | That there are several ([Kratchman 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5722034)), and which shapes a given field allows ([Peyron 2018](https://ethz-msrl-publications.netlify.app/publication/2018/07/13/bifurcations), [Lin 2022](https://ieeexplore.ieee.org/document/9992259/)). Not found: a count, or where the solutions meet | geometry | section 1 | small |
| **3** | **Why must the tip keep to a fixed timing?** | Not found: an MPC for magnetic catheters that is free to choose its timing | machining and racing: progress along the path is free ([contouring control](https://www.researchgate.net/publication/224220235_Model_Predictive_Contouring_Control), [racing](https://arxiv.org/pdf/1711.07300)) | waiting at the start: 14 of 14 | small at the start, medium along the whole path |
| **4** | **The magnet must stay out of the X-ray views** | Kim et al. expect their magnet not to block the view ([2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9254892/)). In Alabay et al. it "entered the imaging field during the robot control" ([2024](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1495445/full)). Not found: a planner that knows the views | – | two views change which side is firmest, but the linear MPC with stability still finds it (test runs) | small |
| **5** | **What does the robot do in an emergency stop?** | Not found for magnetic catheters | cars: a safe plan is always ready ([contingency MPC](https://arxiv.org/abs/2102.12045)) | straight away from the middle of the head: 9 of 1600 poses snap. Straight up: 45 | small |
| **6** | **No shared test for controllers** | The reviews I read name none ([1](https://pmc.ncbi.nlm.nih.gov/articles/PMC13728231), [2](https://www.mdpi.com/2312-7481/12/6/66), [3](https://pmc.ncbi.nlm.nih.gov/articles/PMC12114355/)) | machine learning | 20 paths, 100 starts and 5 controllers are ready | publish them |
| **7** | **Feel the snap coming, and learn without moving the tip** | Stability comes from the model only | [critical slowing down](https://www.nature.com/articles/nphys3915): close to a tipping point, a system answers more slowly; [vibrations of beams](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7865273/) before they buckle | nothing yet: needs the rig | medium |
| **8** | **Does the choice survive the weight of the magnets?** | Lloyd et al. also leave gravity out. With it, they write, their constant curvature "would need to be revisited" ([2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13424712/)) | – | in 30 starts with weight, choosing brought nothing (test runs) | large: repeat all studies |

Row 8 comes last only because it is known already (`MULTISOLUTION_PAPER_PLAN.md`, section 6). It still decides whether claim 3 can lead the paper.

### Gap 1 in more detail: the margin to a snap

The controller now limits the stiffness ratio $\rho$ to 0.3 or more. That says how much stiffness is left, but not how large an error of the
robot the beam can bear. Close to a snap, $\rho^2$ falls in a straight line. So the slope of $\rho$, which the model already gives, tells the distance:

```math
\text{distance to the snap}\approx\frac{\rho}{2\,|\nabla\rho|} .
```

A straight line through $\rho$ itself would promise twice as much.

![**Least shift of the magnet that makes the tip snap**, for 1,600 poses of the 20 maps, found by following the beam in 25 directions. The top row holds the poses without a snap within 60 mm.](../../runs/phase8d_dual_catheter_overlap_wide_ring/multisolution/snap_margin.png "width=78%")

| Stiffness ratio | Closest snap, turn | Closest snap, shift | Snap within 5 mm |
|---|---|---|---|
| 0.3 to 0.4 | 1.4° | 1.5 mm | 16 % of the poses |
| 0.4 to 0.5 | 1.4° | 1.5 mm | 9 % |
| 0.5 to 0.6 | 7.2° | 7.2 mm | none |
| 0.6 to 0.8 | 16° | 15 mm | none |
| above 0.8 | 57° | 25 mm | none |

- **Raise the limit from 0.3 to 0.5** if the magnet on the rig is right to within 5 mm and 5°. Above it, no pose was closer to a snap than 7 mm or 7°.
  Of the 100 runs with one plan, 17 go below 0.5 for a while, 12 of them because they start there, and none ends there.
- **The formula sorts the poses better than the ratio does**, by how far the magnet can turn (rank correlation 0.95, ratio 0.86) or shift (0.70, 0.59). As a limit
  it is only a little better: "20 mm and 20° by the formula" misses 2 of the 106 poses with less than 10 mm or 10°, and forbids 23 % of the others. A ratio of 0.6 misses none and forbids 29 %.
  Its real use is that it can be compared with the error of the robot.
- **How close the controllers came to a snap** in the 41 runs from repulsion, counted as runs in which 3 mm would have been enough: inverse Jacobian 25, linear MPC 23,
  nonlinear MPC with one solution 3, linear MPC with stability 1, several solutions 0.
- **The tip stiffness $k$ says something else:** how hard the tip can be pushed. It sorts 300 poses almost as the force does that moves the tip by 15 mm or makes it snap (0.96).
  So the paper needs both numbers.
- **Close to a snap the formula promises a little too much:** 1.2 times the true shift and 1.4 times the true turn (median of the poses with less than 10 mm or 10°).
- **Checked** with the independent Python beam of `../from_scratch`, on the six poses with the smallest margin by the formula (1.6 to 2.3 mm; test runs). In five of them the tip snaps after 1.5 to 2.2 mm:
  up to 98 % of that distance it moves by 4 mm, and just behind it by 28 to 62 mm. The sixth is a false alarm, with no snap in that direction.

### Gap 4 in more detail: the X-ray views

I hoped that the views would close the short way round the head, so that several solutions would be needed even with weight. **They do not.** In
test runs with weight, a magnet of 50 × 50 mm and two views of 80 mm width through the tip, the firmest pose at the end of *S-bend* has 78 mN/m on the − side and 15 on the + side. But
the linear MPC with stability goes round the crown by itself, from all 20 starts on the four designed paths. The limit makes the study more real, and costs little. It does not save claim 3.

## 5. An objection to prepare for: is attraction not dangerous?

Our paper calls attraction the firmest way to hold the tip. Wang et al. show in an experiment that a catheter in attraction can run away onto the magnet
([2024](https://doi.org/10.1109/LRA.2024.3469818)): "such a positive feedback control could cause that the magnetic catheter goes out of control and crushes into the lumen walls". They
add that a position error of the external magnet makes this more likely.

Both are right, at different distances. The head keeps our magnet 73 mm or more from the tip. At the end of the 100 runs it is 77 to 115 mm away. I then moved it straight towards the tip, as
if the head were not there: up to 30 mm, the tip snaps in none of these 100 poses. Of 400 poses of the maps that attract the tip it snaps in 4, of 400 that repel it in 151. So the sentence for the
paper is: attraction is firm *as long as the head keeps the magnet away*. (Close to the magnet, the model with a point dipole is only rough.)

## 6. What this means for the paper

1. **Change claim 3 from "keep several solutions" to "make the first choice globally".** Section 1 gives the reason: two sheets, one gate, and it has to be passed early. That is a stronger
   and simpler message than a controller with many plans, and the numbers support it.
2. **Add the variant with one plan** to the table of the controllers. A reviewer will ask for it.
3. **Add the margin** in mm and degrees next to the stiffness, and use it as the limit (gap 1).
4. **Quote Lloyd et al. ([2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13424712/)) in the introduction.** They model two magnetic sleeves that slide and turn in each other, and conclude: "effective control strategies will need to incorporate state awareness or
   history-dependent formulations, such as branch tracking or model-based predictive control". This paper is such a controller.
5. **Add three references** to the related work: Zaccaria 2024, Briot 2026 (both on the distance to instability as a force) and Wang 2024 (attraction that runs away).
6. **Settle the weight first.** With it, almost no start in repulsion is left, and in 30 starts the linear MPC with stability was as good as any choice. Then section 1 can still
   lead, as the proof of *when* a choice is needed, and the controller would follow as its use.

I have not changed the draft.

## 7. Files and limits

| File | What it does | Time |
|---|---|---|
| `dual_catheter_two_sheets.py` | the formula; compares it with random directions and vector quantization; finds the gate in the runs | 3&nbsp;min |
| `dual_catheter_route_search.py` | one plan and waiting; the search on the way; one plan with a wrong model | 13&nbsp;min |
| `dual_catheter_snap_margin.py` | the margin to a snap: poses, push, approach, runs | 4&nbsp;min |
| `plot_dual_catheter_route_search.py` | the two figures | 10&nbsp;s |

```
python3 dual_catheter_two_sheets.py
python3 dual_catheter_route_search.py first way wrong table 12
python3 dual_catheter_snap_margin.py
python3 plot_dual_catheter_route_search.py
```

The results are in `runs/phase8d_dual_catheter_overlap_wide_ring/multisolution/`, folders `search` and `margins`. The scripts of the test runs are in `search/trials`, as they were.

- **With a wrong model, one plan was the cheapest of several** made before the start. The single plan from the map was tested with a perfect model only.
- **The margin holds for the magnet alone.** Errors of the beam model come on top.
- **Literature.** I read these papers in full or in large parts: Lloyd 2026, Kim 2022, Alabay 2024, Wang 2024, Brockdorff 2024, and the reviews partly. Of the others, among them
  Edelmann 2017, Peyron 2018, Lin 2022, Zaccaria 2024 and Briot 2026, I know the abstract or parts only. Several publishers' pages could not be opened. Search again before you write "for the first time".
- **Two searches at the end** for a count of the magnet poses, and for a margin in the motion of the magnet, found neither.
