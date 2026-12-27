# Paper plan: choosing between the solutions of a magnetic catheter

Working title: *Choosing Between Equilibria: Multi-Solution Predictive Control of a Telescoping Two-Magnet Catheter*

**State on 27 December 2026.** The draft is complete with all simulations: `../paper/multisolution_mpc.tex`, 12 pages and one more for the authors with what is still missing. The rig is open.

**In short.** Many poses of the external magnet hold the catheter tip at the same point, but not equally firmly: at the end of our 20 paths, the firmest is
22 to 38 times as stiff as the softest (medians of the four settings), and some of the soft ones end in a snap. The paper asks two questions:

1. **How many solutions are there?** At each place of the magnet two at most, a pull and a push. Both follow from a formula.
2. **When does a controller have to choose between them?** Not if a strong magnet (50 × 50 mm) carries the weight of the tips: there, knowing the slope of the stability is enough. With the small magnet (30 × 30 mm), or with
   tips that are balanced, it has to look beyond its present pose, wait, or let go of the tip.

Our controller compares the solutions before it moves and follows the best one. It lost no tip in 800 simulated runs. While it moves, it corrects its model from the measured tip.

It is a second paper next to the T-RO draft in `paper/framework_main_v2.tex`, which has one catheter and one solution.
From that draft it can reuse the delay-aware loop, the rig and the rules for a fair inverse-Jacobian baseline.

## 1. Four claims and how they are shown

| Claim | Scenario | Result | Figure | State |
|---|---|---|---|---|
| **1. Model.** Two nested catheters with opposite tip magnets have an analytic Jacobian, with weight, also for the stability, and also in contact with the vessel wall | A | 0.23 ms for a shape with all slopes, 0.30 ms in contact. The slopes of the tip match finite differences to 5·10⁻⁷, those of the stability and of the push on the wall to 9·10⁻⁴ | 2, 11 | simulation done, rig open |
| **2. Two ways.** Each place of the magnet holds the tip in two ways at most, and they meet where the magnet is only just strong enough | A | the formula finds 98 to 99.7 % of all poses with two tries per place. Of 11,920 random combinations, 2 had more than two solutions | 3, 4 | simulation done, rig open |
| **3. Choice.** Comparing these solutions before the start, waiting, and letting go of the tip avoids losses that other controllers run into | C, D, E | tip lost in 0 of 800 runs, against 23 for a nonlinear MPC with one solution and 46 for a linear MPC with stability. Without stability in the cost, over a third of 400 is lost | 1, 5 to 9 | simulation done, rig open |
| **4. Adaptation.** Learning from the measured tip keeps accuracy *and* the predicted stability right when the beam is not as modelled | F | with fitted beam parameters and an offset, the tip is lost in 0 of 240 runs, with an offset only in 18, without learning in 121. Without a vessel, the parameters also predict the stiffness three to five times better at poses never visited | 10, 11 | simulation done, rig open |

Tracking is no claim of its own any more: every MPC on this model follows the one reference to 0.1 mm or better (mean), as long as it holds the tip. That is why the tip error alone says nothing.

**What is known already, and what would be new:**

| Claim | Known | New, as far as we found |
|---|---|---|
| 1 | model and Jacobian of a catheter with several magnets ([Edelmann 2017](https://journals.sagepub.com/doi/abs/10.1177/0278364916683443)); opposite magnets and the several shapes they allow ([Lin 2024](https://ieeexplore.ieee.org/document/9992259/)) | two catheters that slide in each other, tip magnets that act on each other, and the slopes of the *stability* |
| 2 | several shapes for one pose of the magnet ([Peyron 2018](https://publiweb.femto-st.fr/tntnet/entries/14912/documents/author/data), Lin 2024); the closest collapse of a power network ([Dobson and Lu 1993](https://minds.wisc.edu/items/a28a97bc-4f84-49fd-be29-ef8ad758067b/full)) | the reverse question, how many poses of the magnet hold one tip position; the distance to a snap in mm and degrees of the magnet |
| 3 | a controller that raises the stability *step by step* (Edelmann 2017); planning that avoids snaps (Lin 2024); tip magnets that cancel each other when drawn together ([Xu 2026](https://spj.science.org/doi/10.34133/cbsystems.0675)) | comparing *separate* solutions, and moving from one to another within the limits, also by letting go of the tip |
| 4 | a Jacobian updated inside an MPC to allow for wall contact ([Wang 2026](https://doi.org/10.1109/ICIA69307.2026.11780083)) | fitted physical quantities, which also correct the predicted stability |

So **lead the paper with claims 2 and 3**. Claim 1 is their foundation. Read these papers in full first. For Edelmann, Lin and Wang I
could only read the abstracts, and of Xu about a third.

What ties 3 and 4 together: **to choose between solutions, a controller has to know how a pose behaves that
it has never visited.** An offset or a corrected Jacobian holds only near the present pose. Corrected physical
quantities, such as the stiffness of the tubes, hold everywhere, and they also correct the predicted stability.

## 2. The scenarios

| | Scenario | What it shows | State |
|---|---|---|---|
| **A** | Model against a second, independent model; solving speed; counting the solutions | the model and its slopes are right and fast; two ways at most | done |
| **B** | Square and 3D paths without a head | one reference is enough; what the outer catheter does | done, not in the paper (`DUAL_CATHETER_MPC_GUIDE.md`) |
| **C** | Tip down by 15 mm while the magnet starts above the head (small magnet, balanced tips) | **the main example of a choice**: the controllers with one solution stay above (9.4 mN/m), ours goes round the head and attracts from below (29 mN/m) | done |
| **D** | Side branch, S-bend, loop and 16 random paths; four settings, 100 start poses in each, five controllers; then 400 new starts | when a choice is needed, and when not | done |
| **E** | Energy, all stable shapes and the ridge between them, along each prediction and up to a snap | *why* a solution is good, and how a snap comes about | done |
| **F** | A real beam that is not the modelled one: wrong stiffness, magnet and start; slack at the groin; walls with friction. Once more with the project's own `contact.py` as the wall | what each level of learning brings | done |
| **G** | Rig: tip position on a grid of magnet poses, and the dipole angle at which the tip snaps | claims 1 and 2. One camera is enough | open |
| **H** | Rig: head-shaped shell, magnet starts above; all controllers | claim 3, the video of the paper | open |
| **I** | Rig: bend with a side branch; wrong stiffness and magnet strength in the model on purpose; 1 m of tube to the groin | claim 4 | open |

The four settings are a strong or a small external magnet, and tips with their weight or balanced. Our instrument is not balanced. Those settings show what the weight changes.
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

**What the simulations show** (all numbers in sections 5 and 8 of `DUAL_CATHETER_MULTISOLUTION_GUIDE.md`):

- **Propose physical quantities and an offset.** An offset alone does most of the tracking, but loses 12 of 60 tips with the small magnet and weight (p = 0.0005), and it says nothing about stability. A learnt Jacobian brings no certain gain
  on top of either.
- **The parameters predict poses that the robot has never visited better.** Without a vessel that is certain for the tip, its stiffness and the stiffness ratio. In a vessel it is certain only for the tip.
- **The robot stays within its limits in all runs**, however wrong the model is: the distance to the head, the keep-out around the insertion
  point, and the speeds. The last check of each command does not use the beam model at all.
- **The vessel belongs in the model and in the Jacobian.** At 415 poses in contact, the Jacobian without the wall is 111 % off, and with the wall as the image shows it 9 %. An offset hides that
  for one step, but 1.6 s ahead the predicted tip is 1.4 instead of 0.1 mm off.
- **The result does not depend on how the wall is simulated.** With `contact.py` as the real wall, the proposed level again loses none of 40 runs, an offset alone 11 (p = 0.001), and no learning 25.
- **A point worth its own sentence in the paper:** in a vessel the beam can have several stable shapes at one and the same magnet pose. A plan has
  to follow the beam from shape to shape. When ours did not, the tip was up to 5.7 mm off with a *perfect* model.

## 3. Figures

`../paper/make_figures.py` draws them from the stored results into `../paper/figures/`.

| | Figure | File |
|---|---|---|
| 1 | The idea: one tip position, three magnet poses, their energy valleys | `teaser.pdf` |
| 2 | Instrument, beam with its loads, places of the magnet, contact with a wall | `model.pdf` |
| 3 | **Two ways at most**: the line and the sphere, the gate, the switched-off catheter, how often each way can be used | `two_ways.pdf` |
| 4 | **How a snap happens**: stable shape and ridge meet, the barrier vanishes | `snap.pdf` |
| 5 | The controller, as a diagram | in the LaTeX file |
| 6 | **Predictions of several solutions**, with cost, tip stiffness and energy | `plans.pdf` |
| 7 | The four designed paths, and the real tip on them | `paths.pdf` |
| 8 | All runs of the five controllers in the four settings | `runs.pdf` |
| 9 | What the five controllers do on two paths | `loops.pdf` |
| 10 | Adaptation: lost runs, tip error, poses never visited, prediction ahead | `learning.pdf` |
| 11 | Contact: closed loops against the wall, prediction with and without it | `contact.pdf` |
| – | Rig: still open | – |

Larger versions for looking closely are in the folder `multisolution` of each setting: `catheters.png` and `tip_magnets.png` show the two
ring magnets, `paths_random.png` the 16 random paths, and `wall_script.png` the tests of the wall model, for a supplement.

## 4. Outline

1. Introduction: same tip, different stability; the two questions.
2. Related work.
3. Model: two nested catheters with weight, equilibrium, one form for every load, Jacobian, stability and its slopes, contact.
4. How many ways to hold the tip: the formula, when a push exists, how firmly, how a snap comes about, how far it is.
5. Controller: cost and limits, map, routes, plans; choosing, waiting and regrasping; every step.
6. Adaptation: physical quantities, offset, Jacobian correction, margin to a snap.
7. Simulations: checks, five controllers, sensitivity to details, learning, contact, computing time.
8. Discussion: when a controller has to choose, pulling back in an emergency, limits.
9. Rig: scenarios G, H, I (still open; belongs before the discussion).

## 5. Related work

- **Stability by redundancy: the closest earlier work.** Edelmann, Petruska and Nelson
  ([2017](https://journals.sagepub.com/doi/abs/10.1177/0278364916683443)) name the problem of bifurcations caused by the field, and add a
  stabilising controller that uses the spare degrees of freedom of a coil system. It made the restoring force and torque
  in the weakest direction 1.6 times larger on average. Anderson et al. do the like for
  [concentric tube robots (2023)](https://journals.sagepub.com/doi/10.1177/02783649231202548) and state the limit:
  such an approach "makes no claims of global optimization".
- **Several equilibria, but no choice between them.** Lin et al. show that catheters with *opposite* magnets, like ours, can take
  [several shapes in one field (2024)](https://ieeexplore.ieee.org/document/9992259/). They predict the jumps between them, to avoid
  them when planning the path of an external magnet. Peyron et al. compute all equilibria and their bifurcations for
  [magnetic continuum robots (2018)](https://publiweb.femto-st.fr/tntnet/entries/14912/documents/author/data) and for
  [magnetic concentric tubes (2022)](https://www.research-collection.ethz.ch/entities/publication/9742c406-8530-41d5-9114-b8bf401a7e8e).
- **Tip magnets that work against each other.** Xu, Li and Zuo draw two opposite magnets together until they cancel, to park one catheter in a field while they steer another
  ([2026](https://spj.science.org/doi/10.34133/cbsystems.0675)). That is the switched-off state that our regrasp uses, so it is *known*. What we did not find is its use for getting from one
  solution to another. Park et al. (RA-L 9(7), 2024) move an opposite magnet along the robot, Lee et al. (RA-L 11(2), 2026) magnetise asymmetrically, and Sayres and Pittiglio turn two rings against each
  other ([2026](https://arxiv.org/abs/2605.13613)). All of them change what the field does to the robot.
- **Two magnetic sleeves.** Lloyd et al. model sleeves with soft magnetic rings that slide and turn in each other
  ([2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13424712/)). They find several stable shapes, and conclude that control "will need to incorporate state awareness or
  history-dependent formulations, such as branch tracking or model-based predictive control". That is what this paper does. The introduction quotes it.
- **How far is the next snap?** For other continuum robots this is measured as the force that makes them unstable: Zaccaria et al. ([2024](https://doi.org/10.1109/tro.2024.3428432)) and
  Briot ([2026](https://doi.org/10.1115/1.4071691)). We give it in millimetres and degrees of the external magnet (`ROUTE_FINDING_AND_GAPS.md`, section 4).
- **Attraction can run away.** Wang et al. show a catheter that is pulled onto the external magnet ([2024](https://doi.org/10.1109/LRA.2024.3469818)). See section 6. It is not in the paper yet.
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

So claim 3 has to be measured against Edelmann's idea, not only against an inverse Jacobian. Our "linear MPC with stability" is our version of it: a
linearised controller that also raises the stability. With the strong magnet and weight it is as good as ours (0 of 100 lost, 98 firm at the end). In the other settings it loses 6, 5 and 11 of 100, and ends firm in 78, 91 and 69, against 0 lost and 100 firm for
ours. I read the titles of the 180 papers that Semantic
Scholar lists as citing Edelmann et al., and the abstracts of those that looked close. None does this. (22 of the 180 have no abstract there.)

The search was limited and mostly covered abstracts, so repeat it before submission. Avoid the name "branch MPC": it
already stands for planning over uncertain futures.

## 6. What a reviewer will ask

| Question | Answer today | To do |
|---|---|---|
| **Does the choice matter for your instrument?** | With the strong magnet, no: knowing the stability is enough. With the present, small one, the tip mostly needs time: a nonlinear MPC with one solution loses 3 of 100 tips, and none if it may wait. The choice itself matters with balanced tips | say it as openly as the draft does, and lead with the two questions |
| Where is the weight of the tip magnets? | In the model since 26 December: 0.25 and 0.30 mN in blood, about as much as the forces of the small external magnet. Bigger or smaller rings do not change that ratio, because moment and weight both grow with the volume | – |
| Was the controller fitted to its own test? | The wait and the regrasp were added after we had seen where it failed. So the finished controller got 400 new starts, and lost none | the paths were the same. New paths would be a harder test |
| Are the statistics sound? | Starts on one path are related, so the paper tests by path: on 10 of 20 paths the MPC with one solution loses the tip or holds it over 10 % softer, on none the other way round (p = 0.002). For lost tips alone it is 5 paths (p = 0.06), and 7 with the new starts (p = 0.016) | give both |
| Is letting go of the tip new? | That opposite magnets cancel is known (Xu 2026). Its use to change from one solution to another we did not find | search once more before calling it new |
| Is a magnet of 0.74 kg near a head acceptable? | The present one weighs 0.16 kg. The arm (UR10e) is made for more than ten times 0.74 kg. The rest has not been looked at | the field near implants and steel tools, and what happens if the power fails. Otherwise stay with the small one and let the tip wait |
| **What happens in an emergency stop?** | Take the magnet straight away from the middle of the head: from none of 10,346 poses along the runs does the tip snap. Straight up, it snaps from 7 % of the poses with the small magnet and weight | check that the arm can always make this move |
| Are 24 segments enough? | Yes, since each one bends in its middle: in four poses the tip is at most 0.08 mm from that of a mesh of 144 segments. Before, it was up to 3.8 mm | – |
| Can this catheter be built? | Yes, by its measures (`catheters.png`). The ring magnet of the instrument's paper (2.0 × 1.2 mm) does not fit over the inner catheter (1.8 mm), so the outer one has a ring of 3.5 × 2.5 × 1 mm. In the first round the conclusions were the same with both rings, and a ring of 2 mm length was worse | order the ring, and check on the rig how the two magnets slide into each other |
| Do the tubes stretch? | Not in the model. In test runs of the first round with stretching tubes (10 cm and 1 m of plain PDMS), no beam snapped and the tip was at most 0.3 and 1.0 mm off with learning | tubes that are stiff lengthwise, at least up to the last 10 cm |
| Can the rig see the tip move down? | No. One camera from above sees only one plane | second camera |
| Would random restarts do as well as the map? | No. From 63 of 400 starts, none of 20 random first guesses gives a good plan. But from 6 starts the best guess is 4 to 18 % cheaper than our plan | a regrasp while the tip moves would find these |
| Why not keep several plans? | They are compared before the start. In 300 runs, a version that kept several alive never changed over on the way | – |
| Does the choice depend on the weight of stability in the cost? | Little: with a quarter or four times of it, 762 of 800 plans end alike | – |
| Was the linear MPC with stability tuned well enough? | Yes. With the best of five weights for every single run, picked afterwards, it still loses 13 of 300 tips in the three settings in which it loses any | – |
| Is attraction not dangerous? | Close to the magnet, yes (Wang 2024). Here the head keeps the magnet 74 mm (small) or 93 mm (strong) or more from the tip. From none of the 400 last poses would the tip snap onto the magnet, even if that came to 30 mm | cite the experiment and state these distances |
| How far is the next snap? | The plans keep a stiffness ratio of 0.5. Above it, no pose with the strong magnet is closer to a snap than 7 mm or 7°. With the small one, every fifth pose between 0.5 and 0.6 snaps within 5 mm; there, the price of a soft hold keeps the plans away | use the distance itself as the limit |
| What about the delay of the arm? | not simulated | use the delay-aware loop of the first paper |
| Is it fast enough? | Without a vessel in the model: 24 ms per step (median), 58 ms (95 %). With one: 50 ms and 323 ms, which is too slow. Before the start, map and plans take 45 and 27 s on one core (medians) | speed up the case with a vessel, or allow 300 ms |
| What if there is no way at all? | The controller says so before the robot moves. In the 800 runs that never happened | – |
| How hard does it press on the vessel? | Below 1.4 to 3.4 mN for 95 % of the time. The peaks (18 to 34 mN with springs as walls, 0.7 N with `contact.py`) come from sharp edges, which our made-up vessels have on the inside of tight bends | give the vessels rounded bends, then state peaks. The MPC can also limit the push (guide, section 8). On the rig, read the push from the shape of the beam and check it with a force sensor under the vessel |
| Is the wall modelled well enough? | the tip is 0.1 mm from where a perfectly rigid wall would hold it, if the wall is checked about every millimetre along the beam | – |
| Do the other controllers fail in a vessel too? | not tested: the comparison of the five has no vessel | repeat it in the vessels of scenario F |
| Do real vessels fit? | only partly: the paths need vessels of 6 to 23 mm radius, since the tip stays on the centre line | let the tip leave the centre line |

## 7. Next steps

1. **Order the ring magnet** for the outer catheter: 3.5 mm outside, 2.5 mm inside, 1 mm long. The simulations are done with it.
2. **Choose the external magnet.** The strong one makes everything easier, if the arm may carry it near a head.
3. **Add the second camera**, then scenario G. It is the cheapest rig test and carries claims 1 and 2.
4. **Close the simulation gaps** of section 6: the delay of the arm; vessels with rounded bends, and all five controllers in them; steps under 100 ms with a
   vessel in the model; new paths. Also the restless outer catheter (guide, section 5).
5. Scenario H, then I.
6. **Read the closest papers in full** (Edelmann, Lin, Xu, Wang 2026, Zaccaria, Briot, Park), and search again.
7. If there is time: a regrasp while the tip moves, and the distance to a snap as the limit in the plans.

Two decisions are yours:

- **One paper or two?** I recommend one, with adaptation as the last result, because the choice between solutions needs it.
  If scenario I does not work out in time, claim 4 can move to a second paper without touching the rest.
- **Will there be a two-catheter prototype?** If not, claims 2 to 4 can be shown on the rig with the present single
  catheter. Its tip can also be attracted or repelled, but claim 1 would then rest on simulation, and a single tip magnet cannot be switched off.
