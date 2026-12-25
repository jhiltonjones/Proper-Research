# Paper plan: choosing between the solutions of a magnetic catheter

Working title: *Choosing Between Equilibria: Multi-Solution Predictive Control of a Two-Magnet Catheter*

**In short.** Many poses of the external magnet hold the catheter tip at the same point, but not equally firmly. In our
simulations the firmest pose is over ten times as stiff as the softest on 15 of 20 paths, and some of the soft ones end in a
snap. The firmest one attracts the tip on every path. A controller that follows the slope of the model stays with the
solution it starts in. Ours plans several solutions, picks the best one by accuracy and stability, and corrects its model
while it moves. From 40 starts in repulsion it takes the magnet round to attraction every time; a linear MPC does so in 8.

It is a second paper next to the T-RO draft in `paper/framework_main_v2.tex`, which has one catheter and one solution.
From that draft it can reuse the delay-aware loop, the rig and the rules for a fair inverse-Jacobian baseline.

**Still to be updated.** All numbers here are for the ring magnet of the paper. The studies are being repeated with a ring that fits.

## 1. Four claims and how to show them

| Claim | Scenario | Result so far | Figure | State |
|---|---|---|---|---|
| **1. Model.** Two nested catheters with opposite tip magnets have an analytic Jacobian, also for the tip stiffness | A | 0.5 ms for a solve with all slopes; those of the tip and its stiffness match finite differences to 0.15 % at 150 poses | 2 | simulation done, rig open |
| **2. Tracking.** An MPC on this model steers the inner tip along one 3D reference within all limits | B, D | tip error below 0.1 mm in all 100 runs with a perfect model | 4 | simulation done, rig open |
| **3. Choice.** Planning several solutions finds firmer poses and avoids snaps that a linearised controller runs into | C, D, E | tip lost in 0 of 100 runs; linearised controllers lose it in 26 and 24, and in 9 if they also look at stability. A nonlinear MPC with one solution loses it in 2 and ends over 10 % softer in 9 | 1, 3–6 | simulation done, rig open |
| **4. Adaptation.** Learning from the measured tip keeps accuracy *and* the predicted stability right when the beam is not as modelled | F | with fitted beam parameters and an offset, the tip is lost in 0 of 60 runs; with an offset only in 5, without learning in 35. The parameters also predict the stiffness ratio two to six times better at poses never visited | 7 | simulation done, rig open |

**What is known already, and what would be new:**

| Claim | Known | New, as far as we found |
|---|---|---|
| 1 | model and Jacobian of a catheter with several magnets ([Edelmann 2017](https://journals.sagepub.com/doi/abs/10.1177/0278364916683443)); opposite magnets and the several shapes they allow ([Lin 2022](https://ieeexplore.ieee.org/document/9992259/)) | two catheters that slide in each other, tip magnets that act on each other, and the slope of the tip *stiffness* |
| 2 | predictive control of one magnetic catheter ([Pratt 2023](https://www.mdpi.com/2218-6581/12/1/11/html), [Wang 2026](https://doi.org/10.1109/ICIA69307.2026.11780083)) | both catheters and the robot arm in one MPC, with one reference |
| 3 | a controller that raises the stability *step by step* ([Edelmann 2017](https://journals.sagepub.com/doi/abs/10.1177/0278364916683443)); planning that avoids snaps ([Lin 2022](https://ieeexplore.ieee.org/document/9992259/)) | comparing *separate* solutions, and moving from one to another within the limits |
| 4 | a Jacobian updated inside an MPC to allow for wall contact ([Wang 2026](https://doi.org/10.1109/ICIA69307.2026.11780083)) | fitted physical quantities, which also correct the predicted stability |

So **lead the paper with claim 3**; claims 1 and 2 are its foundation. Read these papers in full first. For Edelmann, Lin and Wang I
could only read the abstracts.

What ties 3 and 4 together: **to choose between solutions, a controller has to know how a pose behaves that
it has never visited.** An offset or a corrected Jacobian holds only near the present pose. Corrected physical
quantities, such as the stiffness of the tubes, hold everywhere, and they also correct the predicted stability.

## 2. The scenarios

| | Scenario | What it shows | State |
|---|---|---|---|
| **A** | Model against a second, independent model; solving speed | the model and its slopes are right and fast | done |
| **B** | Square and 3D paths without a head | one reference is enough; what the outer catheter does | done (`DUAL_CATHETER_MPC_GUIDE.md`) |
| **C** | Tip down by 15 mm while the magnet starts above the head | **the main example**: the linearised controllers stay above in repulsion (6 mN/m), ours goes round to the front and attracts (30 mN/m) | done |
| **D** | Side branch, S-bend, loop and 16 random paths; 100 start poses, 5 controllers | that the main example is not a special case | done |
| **E** | Energy, all stable shapes and the ridge between them, along each prediction and up to a snap | *why* a solution is good, and how a snap comes about | done |
| **F** | A real beam that is not the modelled one: wrong stiffness, magnet and start; slack at the groin; walls with friction | what each level of learning brings | done |
| **G** | Rig: tip position on a grid of magnet poses, and the dipole angle at which the tip snaps | claim 1. One camera is enough | open |
| **H** | Rig: head-shaped shell, magnet starts above; all controllers | claims 2 and 3, the video of the paper | open |
| **I** | Rig: bend with a side branch; wrong stiffness and magnet strength in the model on purpose; 1 m of tube to the groin | claim 4 | open |

The paths are made by ourselves. That is fine as long as the paper calls them test paths, and names what each of them tests.

### How F deals with the groin, contact and friction

Only the last 10 cm of the catheters are modelled. What differs in reality is corrected on two levels:

| What is wrong | Corrected by | Valid |
|---|---|---|
| stiffness of the tubes, strength of the magnet | physical quantities, fitted to the tip positions of the last 10 s | everywhere |
| start point and direction of the modelled part | the same fit | everywhere |
| length lost between groin and head | the same fit; the slack may change with every reversal | everywhere |
| what walls and friction do to the tip | an offset | near the present pose |
| what they do to its *sensitivity* | a correction of the Jacobian, learnt from the last moves | near the present pose |

The less certain the physical quantities are, the further the MPC stays away from a snap. This continues your
`paper/model_necessity_study.tex`, which found that contact turns the Jacobian, and that an offset repairs the next
step but not the ones after it.

**What the simulations show** (`adaptation.png`, 60 cases with five levels of learning each):

| What the MPC learns | tip lost (> 5 mm) | snaps | what it means for the paper |
|---|---|---|---|
| nothing | 35 of 60 | 0 | learning is needed |
| offset | 5 | 3 runs | does most of the tracking, says nothing about stability |
| offset and Jacobian | 5 | 4 runs | no gain over the offset alone, and the catheters become restless |
| **physical quantities and offset** | **0** | **0** | **the level to propose** |
| all three | 0 | 0 | no gain over the line above |

- **The strongest evidence for claim 4 is the prediction**, since 0 against 5 lost runs could just be chance (p = 0.06). At poses that the robot has
  never visited, the error of the predicted stiffness ratio falls to between a half and a sixth. That holds with and without a vessel. The
  error of the tip stiffness falls from 12 to 4 % without a vessel; with one, the gain is not certain.
- **The robot stays within its limits in all 300 runs**, however wrong the model is: the distance to the head, the keep-out around the insertion
  point, and the speeds. The last check of each command does not use the beam model at all.
- **The vessel belongs in the model and in the Jacobian** (`contact.png`). Without it, the MPC leans on walls that it does not know: in 4 of 20 runs, only the wall
  holds the beam for a while. At 496 poses in contact, the Jacobian without the wall is 105 % off, and with the wall as the image shows it 9 %. An offset hides that
  for one step, but 1.6 s ahead the predicted tip is 1.5 instead of 0.1 mm off.
- **The result does not depend on how the wall is simulated.** With the project's own `contact.py` as the real wall, the proposed level again loses none of 40 runs, an
  offset alone 3, and no learning 28.
- **A point worth its own paragraph in the paper:** in a vessel the beam can have several stable shapes at one and the same magnet pose. A plan has
  to follow the beam from shape to shape. When ours did not, the tip was up to 5.7 mm off with a *perfect* model; now it is 0.01 mm.

## 3. Figures

| | Figure | File | State |
|---|---|---|---|
| 1 | The idea: one tip position, several magnet poses, their energy wells | panels a and d of `predictions_down.png` | redraw as one simple sketch |
| 2 | Model: two catheters, opposite magnets, Jacobian; check against the rig | – | open |
| 3 | **Predictions of several solutions**, with cost, tip stiffness and energy | `predictions_down.png` | done |
| 4 | What the five controllers do on one path; the real tip on its reference path | `driven_down_4_0.png`, `tracking.png` | done |
| 5 | **How a snap happens**: stable shape and ridge meet, the barrier vanishes | `snaps.png` | done |
| 6 | 100 runs, five controllers | `controllers.png` | done |
| 7 | Adaptation: tip error, prediction ahead, stiffness of poses never visited | `adaptation.png` | done |
| 8 | Contact: closed loops against the wall, Jacobian with and without it | `contact.png` | done |
| 9 | Rig | – | open |

All are in `runs/phase8d_dual_catheter_overlap/multisolution/`; `paths.png` and `paths_random.png` show the 20 paths, and
`wall_script.png` the tests of the wall model, for a supplement.

## 4. Outline

1. Introduction: same tip, different stability; what a linearised controller cannot see.
2. Model: two nested catheters, equilibrium, energy, Jacobian, tip stiffness and stiffness ratio.
3. Solutions: attraction, repulsion and torque; when the beam snaps (figures 1, 2, 5).
4. Controller: map, routes, SQP plans, choice (figure 3); cost and limits.
5. Adaptation: physical quantities, offset, Jacobian correction, safety margin.
6. Simulations: scenarios C, D, F (figures 4, 6, 7, 8).
7. Rig: scenarios G, H, I (figure 9).
8. Discussion and limits.

## 5. Related work

- **Stability by redundancy: the closest earlier work.** Edelmann, Petruska and Nelson
  ([2017](https://journals.sagepub.com/doi/abs/10.1177/0278364916683443)) name the problem of bifurcations caused by the field, and add a
  stabilising controller that uses the spare degrees of freedom of a coil system. It made the restoring force and torque
  in the weakest direction 1.6 times larger on average. Anderson et al. do the like for
  [concentric tube robots (2023)](https://journals.sagepub.com/doi/10.1177/02783649231202548) and state the limit:
  such an approach "makes no claims of global optimization".
- **Several equilibria, but no choice between them.** Lin et al. show that catheters with *opposite* magnets, like ours, can take
  [several shapes in one field (2022)](https://ieeexplore.ieee.org/document/9992259/). They predict the jumps between them, to avoid
  them when planning the path of an external magnet. Peyron et al. compute all equilibria and their bifurcations for
  [magnetic continuum robots (2018)](https://publiweb.femto-st.fr/tntnet/entries/14912/documents/author/data) and for
  [magnetic concentric tubes (2022)](https://www.research-collection.ethz.ch/entities/publication/9742c406-8530-41d5-9114-b8bf401a7e8e).
- **Stability in planning, other robots.** Leibrandt et al. plan
  [stable paths for concentric tube robots (2017)](https://spiral.imperial.ac.uk/entities/publication/5c9e1ad4-84e5-400f-a7da-9ebef3778d69).
  An earlier version of that work combines a map of the workspace with local inverse kinematics. That is the closest relative of our map, but
  without magnets and without an MPC.
- **Magnetic catheters that follow one solution.** Kratchman et al. note that several poses of a robot-held magnet
  hold the same tip, and use this [to avoid obstacles (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5722034). Closed-loop control of
  [multi-magnet robots (Pittiglio 2023)](https://eprints.whiterose.ac.uk/199298/),
  [deflection with one permanent magnet (Wu 2024)](https://arxiv.org/abs/2408.03017),
  [predictive control, shown on hardware (Pratt 2023)](https://www.mdpi.com/2218-6581/12/1/11/html),
  [navigation in lumens (Tong 2025)](https://arxiv.org/abs/2503.08864),
  [fast Jacobians for an MRI catheter (Hao 2025)](https://arxiv.org/abs/2512.23085). Brockdorff et al. plan
  [the motion of two external magnets (2024)](https://eprints.whiterose.ac.uk/id/eprint/213192/).
- **Several plans at once.** De Groot et al. optimise
  [several evasive paths of a mobile robot in parallel (2024)](https://arxiv.org/abs/2401.06021) and drive the cheapest.
  This is the closest method outside catheters. There the solutions differ by the side on which the robot passes an obstacle; here by
  the magnet pose that holds the tip.
- **Adaptive control.** Wang et al. update
  [the Jacobian inside an MPC, to allow for contact with the vessel (2026)](https://doi.org/10.1109/ICIA69307.2026.11780083). Our level "offset and
  Jacobian" in scenario F is our version of that idea. Another controller for guidewires has
  [one learnable parameter that absorbs what the vessel does (2025)](https://doi.org/10.1109/ICARM65671.2025.11293687). Licher et al. estimate
  [the bending stiffness inside an MPC (2025)](https://arxiv.org/abs/2508.12681); Alambeigi et al. learn
  [the deformation behaviour in contact (2020)](https://arxiv.org/abs/2005.01951); Huang et al. use
  [an offset (2021)](https://arxiv.org/abs/2103.07379).

**The gap.** That a field can cause snaps, and that spare degrees of freedom help against them, is known. We found no
controller that *compares separate* stable magnet poses and moves from one to another within the limits, and none whose
learning also corrects the predicted stability.

So claim 3 has to be measured against Edelmann's idea, not only against
an inverse Jacobian. Our "stable linear MPC" is our version of it: a linearised controller that also raises the stability. It loses the tip in
9 of 100 runs and ends close to the firmest pose in 60, against 0 and 97 for ours. Of the 40 runs that start in
repulsion, it gets out into attraction in 16, ours in all 40. I read the titles of the 180 papers that Semantic Scholar lists as citing Edelmann et al., and the abstracts
of those that looked close. None does this. (22 of the 180 have no abstract there.)

The search was limited and mostly covered abstracts, so repeat it before submission. Avoid the name "branch MPC": it
already stands for planning over uncertain futures.

## 6. What a reviewer will ask

| Question | Answer today | To do |
|---|---|---|
| Can this catheter be built? | **Not as specified** (`catheters.png`): the ring magnet on the outer catheter has a hole of 1.2 mm, and the inner catheter is 1.8 mm thick. A ring of 3.5 × 2.5 × 1 mm fits. In 28 test runs with it, no tip is lost and all 12 starts in repulsion end in attraction, as before. Twice as long, it is too strong: the tip is lost in 2 of 28 | choose the ring, then repeat the simulations |
| Can the rig see the tip move down? | No. One camera from above sees only one plane | second camera |
| Would random restarts do as well as the map? | Almost. With 20 random first guesses instead of the map, the best plan is over 10 % more expensive in 5 of 100 starts and cheaper in 4. So claim the *choice* between solutions, not the map | use both |
| Does the choice depend on the weight of stability in the cost? | Little: with a quarter or four times of it, 34 and 37 of 40 first plans from repulsion still end in attraction (37 with the usual one). But in the main example, a quarter of it gives 15 instead of 30 mN/m | report this test in the paper |
| What about the delay of the arm? | not simulated | use the delay-aware loop of the first paper |
| Is it fast enough? | Without a vessel in the model: 37 ms per step (median), 86 ms (95 %). With one: 73 ms and 280 ms, so not yet. The first plans take 39 s before the start, 123 s at most | speed up or allow 300 ms |
| What if there is no other way? | 12 of 100 starts; then it is an ordinary MPC | let it refuse to start if no plan keeps the limits |
| How hard does it press on the vessel? | usually below 2 mN in simulation, but in one run up to 21 mN for 6 s, because nothing limits it | limit the predicted wall force; on the rig, read the push from the shape of the beam (guide, section 8) and check it with a force sensor under the vessel |
| Is the wall modelled well enough? | the tip is 0.1 mm from where a perfectly rigid wall would hold it, if the wall is checked about every millimetre along the beam | – |
| Do the other controllers fail in a vessel too? | not tested: the comparison of the five has no vessel | repeat it in the vessels of scenario F |
| Do real vessels fit? | only partly: the paths need vessels of 6.5 to 23.5 mm radius, since the tip stays on the centre line | let the tip leave the centre line |

## 7. Next steps

1. **Fix the catheter**: choose a ring for the outer catheter that lets the inner one through, for example 3.5 × 2.5 × 1 mm, and put it into
   `instrument_spec_dual.py`. Use the formula for rings instead of point magnets for the push between the two tips, and raise the price of feeding, which
   calms the outer catheter (guide, section 5). Then run the studies again (about 70 min).
2. **Add the second camera**, then scenario G. It is the cheapest rig test and carries the whole paper.
3. **Close the simulation gaps** in section 6: the delay of the arm, and the force on the vessel.
4. Scenario H, then I.
5. Sections 2 to 6 can be written now.

Two decisions are yours:

- **One paper or two?** I recommend one, with adaptation as the last result, because the choice between solutions needs it.
  If scenario I does not work out in time, claim 4 can move to a second paper without touching the rest.
- **Will there be a two-catheter prototype?** If not, claims 2 to 4 can be shown on the rig with the present single
  catheter. Its tip can also be attracted or repelled, but claim 1 would then rest on simulation.
