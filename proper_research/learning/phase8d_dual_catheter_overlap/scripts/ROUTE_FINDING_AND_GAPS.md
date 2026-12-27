# Finding the routes without random guesses, and gaps the paper could fill

**In short**

- **Random guesses are not needed.** For a given place of the external magnet and length of the outer catheter, two directions of the dipole at
  most hold the tip: one pulls it, the other pushes it. Both follow from a formula. With two tries per place it finds 98 to 99.7 % of all poses. Random directions need 16 tries for as many.
- **One plan is enough.** In 300 runs, an MPC that kept several plans alive never changed over to another one on the way, and ended no better.
- **Random configurations during navigation do not help.** The magnet has to change from pushing to pulling early in the run, so what they find comes too late.
- **Vector quantization finds the same two directions from data**, but the formula is better. It is worth a try where there is no formula, for example with several external magnets.
- **The search turned up something new: the catheter can be switched off.** With its two tips 5.5 mm apart, the opposite tip magnets cancel. The external magnet can then turn as it
  likes, and the robot can let go of the tip and take hold again.
- **Of the eight gaps in the literature that I ranked, the paper now fills five**: the number of solutions, the distance to a snap, the weight of the magnets, a tip that waits at its start, and how to pull back
  in an emergency. Open are the X-ray views, a shared test for controllers, and feeling a snap before it comes.

**State: 27 December 2026.** The first version of this report (26 December) was about a model without the weight of the two ring magnets, and proposed changes. They are now built into the MPC and
described in the paper, and all studies were repeated. The numbers here are for the four settings of `DUAL_CATHETER_MULTISOLUTION_GUIDE.md`: a **strong** (50 × 50 mm) or **small** (30 × 30 mm) external magnet, and
tips that have their **weight** or are **balanced**, as if they were made to float.

All results are simulations with a perfect model, unless the text says otherwise. A run ends **firm** if the last tip stiffness is within 10 % of the firmest that any controller reached on this path,
and it is **lost** if the tip is more than 1 mm off its path or snaps. **Test runs** are separate trials that are not part of the cleaned scripts.

## 1. Why there are two directions at most

Hold the magnet at one place and the outer catheter at one length. Which directions $d$ of the dipole keep the tip on its target? The forces and torques on the ring magnets are
linear in $d$. Close to the shape that the beam would take under its weight and a force at its tip, the tip stays on the target if

```math
A\,d=b .
```

These are two equations, one for each direction across the end of the beam. The feed of the inner catheter takes care of the third. The
vectors that solve them form a line, and the unit vectors a sphere. A line meets a sphere in two points at most:

```math
d=m_0\pm\sqrt{1-|m_0|^2}\;n,\qquad m_0=A^{+}b .
```

Here $n$ is the direction of the line. The length $|m_0|$ is the share of its dipole that the magnet needs to hold the beam. At $|m_0|=1$ the
two directions become one, and beyond it the magnet is too weak at this place. Newton's method then makes both directions exact.

At random combinations of magnet place, target and outer length:

| | Strong, with weight | Strong, balanced | Small, with weight | Small, balanced |
|---|---|---|---|---|
| The magnet is too weak | 18 % | 8 % | 79 % | 28 % |
| Where it is strong enough, the push is not stable | 92 % | 93 % | 72 % | 62 % |
| Poses found with two tries: formula | **99.3 %** | **98.0 %** | **99.7 %** | **98.8 %** |
| – vector quantization | 95 % | 94 % | 86 % | 90 % |
| – random directions | 46 % | 49 % | 40 % | 45 % |
| Combinations on the maps with one, two and more ways | 178,820 / 901 / 6 | 249,837 / 5,715 / 87 | 37,178 / 3,835 / 0 | 186,053 / 37,340 / 6 |

![**The two ways to hold the tip** (small magnet, balanced tips). **a, b:** one place of the magnet in the mid plane, tip 7.5 mm below the axis. **c:** share of all allowed poses found, at 2,980 random combinations of magnet place, target and length of the outer catheter. **d:** the 37 runs that change from push to pull, over the time from the change. Runs that change at 0 let go of the tip. Where a line leaves the top, the tips are 4 to 9 mm apart, and the magnet has hardly any hold on them.](../../runs/phase8d_dual_catheter_overlap_wide_ring_no_weight_30mm/multisolution/two_ways.png)

What follows from this:

- **The poses form two sheets over the head**, one that pulls and one that pushes. The formula is a first approximation, but more than two ways are very rare: with 48 different first guesses at each of 11,920 random
  combinations of place, target and length, I found more than two only twice.
- **A magnet that is strong enough to carry the rings is too strong to repel them.** So with weight, there is mostly one way only. That decides when a controller has to choose (section 6).
- **There are two doors between the sheets.** One is the *gate* at $|m_0|=1$, where the magnet needs its whole dipole and both ways are the same. The other is the switched-off catheter of section 3. In 108 of the
  first 400 runs of this MPC the magnet changes from a push to a pull. 43 do it with the tips less than 10 mm apart. Of the other 65, 63 pass the gate ($|m_0|$ from 0.83 to 1.18).
- **They do so early:** 0.8 to 2.7 s after the start (medians of the four settings). So the first choice decides the run.

## 2. What I tried

| Idea | Taken from | Result | In the MPC now? |
|---|---|---|---|
| Formula for the two directions | the model | 98.0 to 99.7 % of the poses after 2 tries per place | **yes** |
| Vector quantization: 2 to 16 typical directions, learnt from the poses of the other 19 paths | signal compression | 86 to 95 % after 2 tries, 98.5 to 99.8 % after 16 | no. Useful where there is no formula |
| Random directions | – | 40 to 49 % after 2 tries, 97.8 to 98.9 % after 16 | no |
| 20 random first guesses for a plan, instead of the map | multi-start optimisation | no plan at all from 63 of 400 starts. From 6, the best guess is 4 to 18 % cheaper | no |
| Separate peaks of the stiffness at the end of the path, instead of six hand-made kinds of route | topology | no better plans (test runs of the first round) | no |
| One plan instead of up to four | – | as good in closed loop | **yes** |
| Let the tip wait at the start | contouring control of machine tools | 67 of 800 runs wait, for 0.8 to 15 s, and none of them loses the tip | **yes** |
| Let go of the tip and take hold again | came out of the optimiser | the cheapest plan in 52 of 800 runs, and the only good one in 7 | **yes** |
| Random configurations during navigation | sampling-based control | 185 tried, 11 became plans, none changed a run | no |

### How many plans, and when

For the small magnet and balanced tips, where the choice matters most:

| What the MPC does | 38 starts that repel the tip: firm / lost | 62 other starts: firm / lost |
|---|---|---|
| only the plan that it finds without the map | 31 / 3 | 60 / 2 |
| the same, and random configurations on the way | 31 / 3 | – |
| the same, and random places with the formula on the way | 31 / 3 | – |
| the same, and the map on the way | 31 / 3 | – |
| up to four plans, kept alive on the way | 36 / 0 | 62 / 0 |
| **one plan, chosen before the start (this MPC)** | **38 / 0** | **62 / 0** |

- **On the way it is too late.** A second core worked on new plans while the robot moved. Of the plans from the map, 71 of 173 could have been used, but only one of the 114 runs changed its plan at all, and it ended the same.
- **In the settings with weight, several plans bring nothing either.** With the strong magnet, all 100 runs end firm with one plan, with several, and without the map. With the small one, it is 100 with one or
  several plans, and 96 without the map (3 lost).
- **Waiting is what helps the small magnet with weight.** A nonlinear MPC with one solution loses 3 of these 100 runs. If its tip may wait as well, it loses none.
- **With balanced tips, waiting is not enough:** from the 38 starts of the table, that MPC still loses 3 tips if it may wait, and the linear MPC with stability 6.
- **With a wrong model** I compared one plan with several only in the first round (60 cases, no weight): one was as good.

## 3. What changed in the controller

1. **One plan, chosen before the start.** It is the cheapest of three: the best route of the map, the local plan that an ordinary nonlinear MPC would find, and a regrasp.
2. **If none is good, the tip waits** as briefly as possible. If waiting does not help either, the controller says so before the robot moves.
3. **The limit on the stiffness ratio is 0.5** instead of 0.3 (section 4).

**Letting go of the tip.** Feeding the outer catheter until the tips are 5.5 mm apart switches the catheter off:

| Distance of the two tips (mm) | 3 | 4 | 5.5 | 7 | 10 | 20 |
|---|---|---|---|---|---|---|
| By turning, the strong magnet moves the tip by up to ± (mm) | 0.9 | 0.6 | **0.3** | 0.7 | 1.9 | 7.1 |
| The small magnet | 0.25 | 0.18 | **0.10** | 0.21 | 0.57 | 2.1 |

The magnet can then turn from a push to a pull right at the head, while the tip stays where it is. This only pays with balanced tips. With weight, the magnet has to carry the tip all the time, and
letting go would lower it by about 7 mm.

**I did not plan this.** I gave the optimiser a motion in which the magnet went far away from the head to turn there, and it came back with one in which it turned at the head, with the tips 4 to 6 mm apart. The effect itself is known: Xu, Li and Zuo
([2026](https://spj.science.org/doi/10.34133/cbsystems.0675)) park a catheter this way in the field of coils while they steer another one. I found nobody who uses it to get from one way of holding the tip to another.

**Never try random configurations with the real magnet.** With the small magnet, the closest snap I found was 0.4 mm or 0.8° away.

## 4. Gaps in the literature

Ranked as in the first version, by what they would add to this paper for the work they need. "Not found" means not found in a limited search, see section 7.

| | Gap | What exists | Idea from | What I found | State |
|---|---|---|---|---|---|
| **1** | **How far is the next snap, in mm and degrees of the magnet?** | Stiffness or an eigenvalue ([Edelmann 2017](https://journals.sagepub.com/doi/abs/10.1177/0278364916683443), [Peyron 2018](https://ethz-msrl-publications.netlify.app/publication/2018/07/13/bifurcations)). For other continuum robots, the *force* that makes them unstable ([Zaccaria 2024](https://doi.org/10.1109/tro.2024.3428432), [Briot 2026](https://doi.org/10.1115/1.4071691)). Not found: a margin in the motion of the magnet | power networks: distance to the collapse of the voltage ([Dobson and Lu 1993](https://minds.wisc.edu/items/a28a97bc-4f84-49fd-be29-ef8ad758067b/full)) | a formula, checked at 4,900 poses; see below | **in the paper** |
| **2** | **How many poses of the magnet hold a given tip?** | That there are several ([Kratchman 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5722034)), and which shapes a given field allows ([Peyron 2018](https://ethz-msrl-publications.netlify.app/publication/2018/07/13/bifurcations), [Lin 2024](https://ieeexplore.ieee.org/document/9992259/)). Not found: a count, or where the solutions meet | geometry | two at each place, one gate (section 1) | **in the paper** |
| **3** | **Why must the tip keep to a fixed timing?** | Not found: an MPC for magnetic catheters that is free to choose its timing | machining and racing: progress along the path is free ([contouring control](https://www.researchgate.net/publication/224220235_Model_Predictive_Contouring_Control), [racing](https://arxiv.org/pdf/1711.07300)) | waiting at the start works | start: **in the paper**. Along the path: open |
| **4** | **The magnet must stay out of the X-ray views** | Kim et al. expect their magnet not to block the view ([2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9254892/)). In Alabay et al. it "entered the imaging field during the robot control" ([2024](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1495445/full)). Not found: a planner that knows the views | – | two views change which side is firmest, but with the strong magnet and weight the linear MPC with stability still finds it (test runs) | open, small |
| **5** | **What does the robot do in an emergency stop?** | Not found for magnetic catheters | cars: a safe plan is always ready ([contingency MPC](https://arxiv.org/abs/2102.12045)) | take the magnet straight away from the middle of the head; see below | **in the paper** |
| **6** | **No shared test for controllers** | The reviews I read name none ([1](https://pmc.ncbi.nlm.nih.gov/articles/PMC13728231), [2](https://www.mdpi.com/2312-7481/12/6/66), [3](https://pmc.ncbi.nlm.nih.gov/articles/PMC12114355/)) | machine learning | 20 paths, 800 starts, four settings and five controllers are ready | open: publish them |
| **7** | **Feel the snap coming, and learn without moving the tip** | Stability comes from the model only | [critical slowing down](https://www.nature.com/articles/nphys3915): close to a tipping point, a system answers more slowly; [vibrations of beams](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7865273/) before they buckle | nothing yet: needs the rig | open, medium |
| **8** | **Does the choice survive the weight of the magnets?** | Lloyd et al. also leave gravity out. With it, they write, their constant curvature "would need to be revisited" ([2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13424712/)) | – | not with the strong magnet; in the other settings it does (section 6) | **in the paper** |

### Gap 1 in more detail: the margin to a snap

The stiffness ratio $\rho$ says how much of its own stiffness the beam has left, but not how large an error of the
robot it can bear. Close to a snap, $\rho^2$ falls in a straight line. So the slope of $\rho$, which the model already gives, tells the distance:

```math
\text{distance to the snap}\approx\frac{\rho}{2\,|\nabla\rho|} .
```

A straight line through $\rho$ itself would promise twice as much.

![**Least shift of the magnet that makes the tip snap** (strong magnet, with weight), for 883 poses of the 20 maps, found by following the beam in 25 directions. The top row holds the poses without a snap within 60 mm.](../../runs/phase8d_dual_catheter_overlap_wide_ring_weight_50mm/multisolution/snap_margin.png "width=78%")

The *closest* snap of all poses in a group, so the worst case:

| Stiffness ratio | Strong, with weight | Strong, balanced | Small, with weight | Small, balanced |
|---|---|---|---|---|
| 0.3 to 0.4 | 2.5° or 1.6 mm | 2.8° or 3.0 mm | 0.8° or 0.4 mm | 0.8° or 0.9 mm |
| 0.4 to 0.5 | 3.8° or 7.8 mm | 3.5° or 5.1 mm | 1.0° or 0.6 mm | 1.5° or 1.4 mm |
| 0.5 to 0.6 | 7.4° or 7.7 mm | 10.9° or 9.3 mm | 0.9° or 0.6 mm | 2.9° or 3.0 mm |
| 0.6 to 0.8 | 19° or 20 mm | 49° or 15 mm | 2.5° or 1.7 mm | 7.0° or 7.9 mm |
| above 0.8 | 54° or over 60 mm | 89° or 37 mm | 9.7° or 5.5 mm | 69° or 32 mm |

- **A limit of 0.5 is right for the strong magnet**, if the magnet on the rig is right to within 5 mm and 5°.
- **For the small magnet it is not enough by itself:** 20 % of the poses between 0.5 and 0.6 snap within 5 mm. There, the price of a soft hold keeps the plans away. None of the first 100 runs with weight came within 10 mm of a snap.
- **Close to a snap the formula promises a little too much:** 1.0 to 1.4 times the true turn, and 1.1 to 1.5 times the true shift (medians of the poses with less than 10° or 10 mm, by setting).
- **It sorts the poses at least as well as the ratio does**, by how far the magnet can turn (rank correlation 0.57 to 0.95, ratio 0.50 to 0.79) or shift (0.30 to 0.75, ratio 0.30 to 0.58). Its real use is that it can be compared with the error of the robot. As a limit in the plans it is
  the natural next step.
- **How close the controllers came to a snap**, counted as runs of 100 in which an error of 3 mm would have been enough (same order of the settings): inverse Jacobian 13, 22, 79 and 26, linear MPC 13, 21, 80 and 23, linear MPC with stability none, nonlinear MPC with one solution 0, 1, 0 and 1, several solutions none.
- **The tip stiffness $k$ says something else:** how hard the tip can be pushed. It sorts the poses almost as the force does that moves the tip by 15 mm or makes it snap (0.90 to 0.97; the ratio only 0.41 to 0.63).
  So the paper needs both numbers.
- **Checked** with the independent Python beam of `../from_scratch` (test runs of the first round), on the six poses with the smallest margin by the formula: in five of them the tip snaps after 1.5 to 2.2 mm, the sixth is a false alarm.

### Gap 4 in more detail: the X-ray views

I hoped that the views would close the short way round the head, so that several solutions would be needed even with weight and the strong magnet. **They do not.** In
test runs with two views of 80 mm width through the tip, the firmest pose at the end of *S-bend* has 78 mN/m on the − side and 15 on the + side. But
the linear MPC with stability goes round the crown by itself, from all 20 starts on the four designed paths. The limit makes the study more real, and costs little.

### Gap 5 in more detail: pulling back in an emergency

From 10,346 poses along the first 400 runs, I took the magnet 40 cm away, with the catheters held still:

| Way of the magnet | Strong, with weight | Strong, balanced | Small, with weight | Small, balanced |
|---|---|---|---|---|
| **straight away from the middle of the head** | **never snaps** | **never** | **never** | **never** |
| straight up | never | from 1 of 2,638 poses | from 180 of 2,539 (7 %) | never |

Straight away, the field at the tip gets weaker but hardly turns: by 4° after 10 cm (median, small magnet with weight). Straight up it turns by 43°. The poses that snap have the magnet to the side of the crown, and they do so after 24 to 44 mm.
So the emergency move is simple. What is still missing is the test that the arm can always make it.

## 5. An objection to prepare for: is attraction not dangerous?

Our paper calls attraction the firmest way to hold the tip. Wang et al. show in an experiment that a catheter in attraction can run away onto the magnet
([2024](https://doi.org/10.1109/LRA.2024.3469818)): "such a positive feedback control could cause that the magnetic catheter goes out of control and crushes into the lumen walls". They
add that a position error of the external magnet makes this more likely.

Both are right, at different distances. The head keeps our magnet at least 74 mm (small) or 93 mm (strong) from the tip, and at the end of the 400 runs it is 77 to 131 mm away. I then moved it straight towards the tip, as
if the head were not there. Up to 30 mm, the tip snaps in none of these 400 poses. Of 1,600 poses of the maps that attract the tip it snaps in 17, of 898 that repel it in 323. So the sentence for the
paper is: attraction is firm *as long as the head keeps the magnet away*. (Close to the magnet, the model with a point dipole is only rough.)

## 6. What became of this in the paper

| Proposal of the first version | Now |
|---|---|
| Change claim 3 from "keep several solutions" to "make the first choice globally" | Done. The paper asks two questions: how many equilibria are there to choose from, and when does a controller have to choose? |
| Add the variant with one plan to the comparison | It *is* the controller now. The nonlinear MPC with one solution is the variant without the map |
| Give the margin in mm and degrees | Section IV-E of the paper, and the limit of 0.5 follows from it |
| Quote Lloyd et al., Zaccaria et al., Briot and Wang et al. | The first three are in. Wang et al. (section 5) are not yet: bring them in if a reviewer asks whether attraction is dangerous |
| Settle the weight first | Done, in four settings |

The answer to the second question, in runs of 100 that lose the tip (first 400 starts):

| | Strong, with weight | Strong, balanced | Small, with weight | Small, balanced |
|---|---|---|---|---|
| Linear MPC with stability | 0 | 6 | 5 | 11 |
| Nonlinear MPC, one solution | 0 | 4 | 3 | 5 |
| Nonlinear MPC, several solutions | 0 | 0 | 0 | 0 |

**With the strong magnet and weight, knowing the stability is enough.** The small magnet with weight mostly needs time to get into place. With balanced tips a controller has to look beyond its present pose, or let go. New starts gave the same picture.

**What I would look at next:** a regrasp *while the tip moves*. In the two clearest of the 6 starts where a random guess was cheaper, the magnet turns while the tip is already on its way, with the rings 6 mm apart. This MPC lets the tip wait for that.

## 7. Files and limits

| File | What it does | Time |
|---|---|---|
| `dual_catheter_two_sheets.py` | the formula; compares it with random directions and vector quantization; finds the gate in the runs; where the rings cancel | 6&nbsp;min |
| `dual_catheter_route_search.py` | several plans; the other controllers if they may wait; the search on the way | 20 to 50&nbsp;min |
| `dual_catheter_snap_margin.py` | the margin to a snap: poses, push, approach, runs, pulling back | 7&nbsp;min |
| `plot_dual_catheter_route_search.py` | the two figures | 10&nbsp;s |

```
python3 dual_catheter_two_sheets.py
python3 dual_catheter_route_search.py several wait way table 12
python3 dual_catheter_snap_margin.py
python3 plot_dual_catheter_route_search.py
```

Put `DUAL_CATHETER_SETUP=30mm_weightless` (or another setting) in front of a command to change the setting. The results are in the folder `multisolution` of each setting, under `search` and `margins`. Those of the first version, and the scripts of its test runs, are
in `runs/phase8d_dual_catheter_overlap_wide_ring/multisolution/search`.

- **The margin holds for the magnet alone.** Errors of the beam model come on top.
- **Literature.** I read these papers in full or in large parts: Lloyd 2026, Kim 2022, Alabay 2024, Wang 2024 and Brockdorff 2024. Of Xu 2026 I read about a third, and of the reviews parts. Of the others, among them
  Edelmann 2017, Peyron 2018, Lin 2024, Zaccaria 2024 and Briot 2026, I know the abstract or parts only. Several publishers' pages could not be opened. Search again before you write "for the first time".
- **Searches for a count of the magnet poses, for a margin in the motion of the magnet, and for a regrasp** found none of the three.
