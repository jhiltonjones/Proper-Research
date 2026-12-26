# Paper plan: choosing between the solutions of a magnetic catheter

Working title: *Choosing Between Equilibria: Multi-Solution Predictive Control of a Two-Magnet Catheter*

**In short.** Many poses of the external magnet hold the catheter tip at the same point, but not equally firmly. In our
simulations the firmest pose is over ten times as stiff as the softest on 14 of 20 paths, and some of the soft ones end in a
snap. The firmest one attracts the tip on every path. A controller that follows the slope of the model stays with the
solution it starts in. Ours plans several solutions, picks the best one by accuracy and stability, and corrects its model
while it moves. From 41 starts in repulsion it takes the magnet round to attraction every time; a linear MPC does so in 10.

It is a second paper next to the T-RO draft in `paper/framework_main_v2.tex`, which has one catheter and one solution.
From that draft it can reuse the delay-aware loop, the rig and the rules for a fair inverse-Jacobian baseline.

All numbers here are for the catheter that can be built, with an outer ring magnet of 3.5 × 2.5 × 1 mm.

## 1. Four claims and how to show them

| Claim | Scenario | Result so far | Figure | State |
|---|---|---|---|---|
| **1. Model.** Two nested catheters with opposite tip magnets have an analytic Jacobian, also for the tip stiffness, and also in contact with the vessel wall | A | 0.24 ms for a solve with all slopes, 0.30 ms in contact; those of the tip and its stiffness match finite differences to 0.1 % at 150 poses, that of the push on the wall to 5·10⁻⁴ at 517 poses | 2, 10 | simulation done, rig open |
| **2. Tracking.** An MPC on this model steers the inner tip along one 3D reference within all limits | B, D | tip error below 0.1 mm in 99 of 100 runs with a perfect model, 0.64 mm at most in the other | 6 | simulation done, rig open |
| **3. Choice.** Planning several solutions finds firmer poses and avoids snaps that a linearised controller runs into | C, D, E | tip lost in 0 of 100 runs; linearised controllers lose it in 30 and 27, and in 7 if they also look at stability. A nonlinear MPC with one solution loses it in 7 and ends over 10 % softer in 20. The first choice does it: one plan from the map, made before the start, does as well as several (`ROUTE_FINDING_AND_GAPS.md`) | 1, 3, 5, 7, 8 | simulation done, rig open |
| **4. Adaptation.** Learning from the measured tip keeps accuracy *and* the predicted stability right when the beam is not as modelled | F | with fitted beam parameters and an offset, the tip is lost in 0 of 60 runs; with an offset only in 6, without learning in 36. The parameters also predict the stiffness ratio two to three times better at poses never visited | 9, 10 | simulation done, rig open |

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
| **C** | Tip down by 15 mm while the magnet starts above the head | **the main example**: the inverse Jacobian and the linear MPC stay above in repulsion (7.1 mN/m), ours goes round the head and attracts from below (30 mN/m) | done |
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
| nothing | 36 of 60 | 0 | learning is needed |
| offset | 6 | 8 runs | does most of the tracking, says nothing about stability |
| offset and Jacobian | 3 | 5 runs | no certain gain over the offset alone, and the catheters become restless |
| **physical quantities and offset** | **0** | **1 run, by 2 mm** | **the level to propose** |
| all three | 0 | 2 runs | no gain over the line above |

- **Claim 4 rests on two results.** With the physical quantities, no run is lost; with an offset alone 6 are (p = 0.03). And the MPC predicts better
  how the beam behaves at poses that the robot has never visited: the error of the stiffness ratio falls to between a third and a half, and that of
  the tip stiffness from 8.6 to 4.5 % without a vessel. Without a vessel these gains are certain (p < 0.001). With one, only the gain in the predicted
  tip is (3.3 to 1.2 mm if the vessel is in the model).
- **The robot stays within its limits in all 300 runs**, however wrong the model is: the distance to the head, the keep-out around the insertion
  point, and the speeds. The last check of each command does not use the beam model at all.
- **The vessel belongs in the model and in the Jacobian** (`contact.png`). Without it, the MPC leans on walls that it does not know: in 4 of 20 runs, only the wall
  holds the beam for a while. At 501 poses in contact, the Jacobian without the wall is 104 % off, and with the wall as the image shows it 9 %. An offset hides that
  for one step, but 1.6 s ahead the predicted tip is 1.6 instead of 0.1 mm off.
- **The result does not depend on how the wall is simulated.** With the project's own `contact.py` as the real wall, the proposed level again loses
  none of 40 runs, an offset alone 8 (p = 0.008), and no learning 28. These are the same cases as above, so they are not independent evidence.
- **A point worth its own paragraph in the paper:** in a vessel the beam can have several stable shapes at one and the same magnet pose. A plan has
  to follow the beam from shape to shape. When ours did not, the tip was up to 5.7 mm off with a *perfect* model; now it is 0.08 mm at most.

## 3. Figures

These are the figures of the draft. `../paper/make_figures.py` draws them from the stored results into `../paper/figures/`.

| | Figure | File |
|---|---|---|
| 1 | The idea: one tip position, three magnet poses, their energy valleys | `teaser.pdf` |
| 2 | Instrument, beam with its loads, places of the magnet, contact with a wall | `model.pdf` |
| 3 | **How a snap happens**: stable shape and ridge meet, the barrier vanishes | `snap.pdf` |
| 4 | The controller, as a diagram | in the LaTeX file |
| 5 | **Predictions of several solutions**, with cost, tip stiffness and energy | `plans.pdf` |
| 6 | The four designed paths, and the real tip on them | `paths.pdf` |
| 7 | 100 runs, five controllers | `runs.pdf` |
| 8 | What the five controllers do on two paths | `loops.pdf` |
| 9 | Adaptation: tip error, prediction ahead, stiffness of poses never visited | `learning.pdf` |
| 10 | Contact: closed loops against the wall, prediction with and without it | `contact.pdf` |
| – | Rig: still open | – |

Larger versions for looking closely are in `runs/phase8d_dual_catheter_overlap_wide_ring/multisolution/`; `catheters.png` and `tip_magnets.png` show the two
ring magnets, `paths_random.png` the 16 random paths, and `wall_script.png` the tests of the wall model, for a supplement.

## 4. Outline

1. Introduction: same tip, different stability; what a linearised controller cannot see.
2. Model: two nested catheters, equilibrium, energy, Jacobian, tip stiffness and stiffness ratio.
3. Solutions: attraction, repulsion and torque; why there are two at most at each place of the magnet, and where they meet; when the beam snaps (figures 1 to 3).
4. Controller: map, routes, SQP plans, choice (figures 4 and 5); cost and limits.
5. Adaptation: physical quantities, offset, Jacobian correction, safety margin.
6. Simulations: scenarios C, D, F (figures 6 to 10).
7. Rig: scenarios G, H, I (still open).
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
- **Two magnetic sleeves.** Lloyd et al. model sleeves with soft magnetic rings that slide and turn in each other
  ([2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13424712/)). They find several stable shapes, and conclude that control "will need to incorporate state awareness or
  history-dependent formulations, such as branch tracking or model-based predictive control". That is what this paper does, so quote it in the introduction.
- **How far is the next snap?** For other continuum robots this is measured as the force that makes them unstable: Zaccaria et al. ([2024](https://doi.org/10.1109/tro.2024.3428432)) and
  Briot ([2026](https://doi.org/10.1115/1.4071691)). We can give it in millimetres and degrees of the external magnet (`ROUTE_FINDING_AND_GAPS.md`, section 4).
- **Attraction can run away.** Wang et al. show a catheter that is pulled onto the external magnet ([2024](https://doi.org/10.1109/LRA.2024.3469818)). See section 6.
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

So claim 3 has to be measured against Edelmann's idea, not only against an inverse Jacobian. Our "stable linear MPC" is our version of it: a
linearised controller that also raises the stability. It loses the tip in 7 of 100 runs and ends close to the firmest pose in 64, against 0 and 98 for
ours. Of the 41 runs that start in repulsion, it gets out into attraction in 22, ours in all 41. I read the titles of the 180 papers that Semantic
Scholar lists as citing Edelmann et al., and the abstracts of those that looked close. None does this. (22 of the 180 have no abstract there.)

The search was limited and mostly covered abstracts, so repeat it before submission. Avoid the name "branch MPC": it
already stands for planning over uncertain futures.

## 6. What a reviewer will ask

| Question | Answer today | To do |
|---|---|---|
| **Where is the weight of the tip magnets?** | Missing in the model, and it matters: 0.25 and 0.30 mN in blood, against 0.1 to 1.2 mN from the external magnet. In a small map it removes over 90 % of the poses on three of the four designed paths and nearly all that repel the tip, so most of the 41 starts in repulsion would not exist. A magnet of 50 × 50 mm brings the poses back (4511 instead of 851), **but choosing between solutions brought nothing in 30 starts with weight** (5 with the present magnet, 25 with the larger one): the linear MPC with stability ended as firmly as the best of several plans. Only the inverse Jacobian stays behind. Without weight, the choice paid off from strongly repelling starts, and with weight none of these has a way to the end. So claim 3 is open until the studies are repeated | add it to the model and repeat all studies, *before* anything is submitted. Bigger or smaller rings do not change the ratio of the two forces, because moment and weight both grow with the volume |
| Are 24 segments enough? | For comparing controllers, yes: beam and model are cut the same way. For a real catheter the tip is up to 1.9 mm off at the end of plans, 4.9 mm in a soft and strongly bent pose | let each segment bend in its middle: 0.14 mm at most, at no extra cost |
| Can this catheter be built? | Yes, by its measures (`catheters.png`). The paper's ring magnet (2.0 × 1.2 mm) does not fit over the inner catheter (1.8 mm), so the outer one now has a ring of 3.5 × 2.5 × 1 mm. The conclusions are the same with both rings. A ring that is 2 mm long is worse: the tip was lost in 3 of 28 test runs | order the ring, and check on the rig how the two magnets slide into each other |
| Do the tubes stretch? | Not in the model. In test runs with stretching tubes (10 cm and 1 m of plain PDMS), no beam snapped and the tip was at most 0.3 and 1.0 mm off with learning | tubes that are stiff lengthwise, at least up to the last 10 cm |
| Can the rig see the tip move down? | No. One camera from above sees only one plane | second camera |
| Would random restarts do as well as the map? | Almost. With 20 random first guesses instead of the map, the best plan is over 10 % more expensive in 7 of the 86 starts from which the map has a route, and cheaper in 3. So claim the *choice* between solutions, not the map | plan from the map, and use random guesses only as a check before the start |
| Why several plans, if one does as well? | For the closed loop, one is enough. With only the cheapest route of the map, 99 of 100 runs end firm (98 with all plans). It is the same in 60 runs with a wrong model or a vessel | present the choice *before the start* as the contribution, with the reason for it: at each place of the magnet there are two solutions at most, and one gate between them. Show the variant with one plan in the table |
| Does the choice depend on the weight of stability in the cost? | Little: with a quarter or four times of it, 37 and 39 of 41 first plans from repulsion still end in attraction (39 with the usual one) | report this test in the paper |
| Was the linear MPC with stability tuned well enough? | Yes. With 3, 10 and 30 times the weight on stability it loses 11, 11 and 14 of the 100 runs instead of 7, and gets out of repulsion in 24, 25 and 26 of 41 instead of 22. Even with the best of these weights chosen for every run afterwards, it loses 6 and gets out in 28 | report this in the paper |
| Is attraction not dangerous? | Close to the magnet, yes (Wang 2024). Here the head keeps the magnet 73 mm or more from the tip. From none of the 100 last poses would the tip snap onto the magnet, even if that came to 30 mm | cite the experiment and state these distances |
| How far is the next snap? | The limit of 0.3 on the stiffness ratio allows poses in which an error of the magnet of 1.5 mm or 1.4° is enough. Above a ratio of 0.5, none of 1600 poses was closer than 7 mm or 7° | raise the limit to 0.5 and give the margin in mm and degrees |
| What about the delay of the arm? | not simulated | use the delay-aware loop of the first paper |
| Is it fast enough? | Without a vessel in the model: 30 ms per step (median), 73 ms (95 %). With one: 42 ms and 246 ms, which is too slow. The first plans take 50 s before the start, 156 s at most; one plan takes 8 s, 34 s at most | speed up the case with a vessel, or allow 300 ms |
| What if there is no other way? | From 14 of 100 starts the map has no route. 20 random guesses then take its place; 12 of these runs still end within 10 % of the firmest pose. If the tip waits 0.8 to 6.4 s at the start instead, all 14 have a route and end firm | let the tip wait, and refuse to start if that does not help either |
| How hard does it press on the vessel? | Below 2.1 mN for 95 % of the time. The peaks (44 mN with springs as walls, 0.8 N with `contact.py`) come from sharp edges, which our made-up vessels have on the inside of tight bends | give the vessels rounded bends, then state peaks. The MPC can also limit the push (guide, section 8). On the rig, read the push from the shape of the beam and check it with a force sensor under the vessel |
| Is the wall modelled well enough? | the tip is 0.1 mm from where a perfectly rigid wall would hold it, if the wall is checked about every millimetre along the beam | – |
| Do the other controllers fail in a vessel too? | not tested: the comparison of the five has no vessel | repeat it in the vessels of scenario F |
| Do real vessels fit? | only partly: the paths need vessels of 6.5 to 19.5 mm radius, since the tip stays on the centre line | let the tip leave the centre line |

## 7. Next steps

0. **Add the weight of the tip magnets to the model, and segments that bend in their middle, and repeat the studies.** Both changes are written down and
   tested in the small version of the project (`../from_scratch/IMPLEMENTATION_GUIDE.md`, "Changing things"). Do this first, with the present magnet and with a stronger one: it decides whether claim 3 can lead the paper.
   If the choice brings nothing on the 20 paths either, look for a task in which it still matters (for example, a room that blocks the short way round the
   head), or lead with the model and the adaptation.
1. **Order the ring magnet** for the outer catheter: 3.5 mm outside, 2.5 mm inside, 1 mm long. The simulations are done with it.
2. **Add the second camera**, then scenario G. It is the cheapest rig test and carries the whole paper.
3. **Close the simulation gaps** in section 6: the delay of the arm, vessels with rounded bends, all five controllers in these vessels, and steps under 100 ms with a
   vessel in the model. Also the restless outer catheter: a higher price for feeding calms it in most runs, but not in *side branch* (guide, section 5).
4. Scenario H, then I.
5. **Simplify the planner** as `ROUTE_FINDING_AND_GAPS.md` suggests: one route, a tip that may wait, and a margin to the next snap in mm and degrees. The tests are done, but the MPC still works the old way.
   That file also ranks the gaps in the literature that this paper could fill.
6. A first draft of the whole paper, with the results as they are, is in `../paper/multisolution_mpc.tex` (LaTeX, IEEEtran). Its last page lists what is still missing.
   `../paper/check_equations.py` compares the equations of the model, as they are printed there, with the project's code.

Two decisions are yours:

- **One paper or two?** I recommend one, with adaptation as the last result, because the choice between solutions needs it.
  If scenario I does not work out in time, claim 4 can move to a second paper without touching the rest.
- **Will there be a two-catheter prototype?** If not, claims 2 to 4 can be shown on the rig with the present single
  catheter. Its tip can also be attracted or repelled, but claim 1 would then rest on simulation.
