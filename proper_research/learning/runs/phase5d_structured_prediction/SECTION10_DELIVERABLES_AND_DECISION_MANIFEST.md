# Phase 5D Section 10 — deliverables and decision manifest

## What was built

- `phase5d_structured_prediction/models/structured_predictor.py` — the FK-anchored structured
  tip-displacement predictor (§3), verified by direct smoke test and by §9's focused checks to
  match the plant's own forward kinematics and the project's standard delay-propagation recipe
  exactly.
- `phase5d_structured_prediction/models/explicit_objective.py` — explicit V2-reward scoring over
  a predicted tip trajectory, reusing (never reimplementing) `compute_step_reward`; no learned
  reward head, no learned terminal value anywhere (§5).
- `phase5d_structured_prediction/models/structured_planner.py` — a CEM/MPPI constrained planner
  (same feasibility-gated elite-selection and 3-tier fallback structure as the existing
  `ConstrainedMPPIPlanner`) scored by the explicit objective over either the structured learned
  predictor or the analytical Jacobian, with no learned policy or value network anywhere (§7).
- A bounded, freshly-generated, documented dataset (60 requested / 45 kept episodes, 1,464
  transitions, 25–90mm insertion coverage), 3-seed trained predictor checkpoints, and full
  per-section evaluation artifacts (JSON + markdown) under
  `runs/phase5d_structured_prediction/`.
- A corrected critic-evaluation contract, with the error in the prior Phase 5C audit's own
  methodology identified, quantified, and appended as a dated correction to
  `runs/phase5c_tdmpc2_v2_audit/SECTION5_CANDIDATE_RANKING_MATCHED.md`.
- A documented, non-hidden reproducibility limitation in the simulation/solver pipeline (§4,
  §7): the same declared RNG seed does not guarantee the same physical outcome across separate
  process runs for this environment.

## What this architecture is actually called

**Structured model-based planning with constrained predictive control** (Sections 3, 5–7): an
explicit-kinematics tip predictor plus a CEM/MPPI planner scored by an explicit, audited reward
— no learned policy, no learned value function, no RL training anywhere in this phase's own
new work. The one RL-trained artifact anywhere in this phase is the **preserved, frozen Phase
5C TD-MPC2 checkpoint**, used strictly as a read-only comparison baseline, never retrained,
never retuned, and never called "unchanged TD-MPC2" as if it were this phase's own output.

## The six directive questions

**1. Did explicit kinematics improve the physical prediction/control pipeline?**
No, not in this bounded pilot. §4's one-step accuracy is statistically indistinguishable from a
trivial zero-displacement baseline, and its multi-step accuracy is 9–260x *worse* than the
existing analytical Jacobian linearization at every lead time tested. §6's independent
candidate-ranking experiment found the same thing a second way: the structured model's ranking
regret is roughly double the Jacobian's at both horizons tested (5 and 15 ticks). Explicit
FK-based input structure, by itself, did not close the gap to — let alone beat — the much
simpler analytical baseline already used elsewhere in this project.

**2. Can the learned model distinguish beneficial movement from holding?**
Less reliably than the simpler analytical alternative. The *explicit objective*, when paired
with an accurate predictor (the oracle, or the analytical Jacobian), clearly can: §6.2 found
real states where movement beats holding by a wide margin, more often and more clearly at the
longer horizon. But evaluator B's (the learned model's) own ranking correlation with the oracle
(Spearman 0.44 at H=5, 0.28 at H=15) was consistently well below evaluator A's (Jacobian: 0.72,
0.48) — so the *capacity to distinguish* exists in the objective and the system dynamics, but
the *learned model specifically* exploits it less well than a simple linearization does.

**3. Does the short horizon or objective explain the previous preference for holding?**
Partially. §6.2 directly reran the original audit's "is hold oracle-best" question at two
horizons: holding was oracle-best in 40% of independent episodes at H=5, falling to 30% at
H=15, and the available improvement from the best possible motion was roughly 3x larger at
H=15 than at H=5. A short horizon does materially understate the case for movement. But holding
remained oracle-best in a real minority of states even at H=15 — horizon alone does not fully
explain the original finding, and no reward term was retuned to erase that remaining minority,
per the directive's explicit instruction not to tune the objective merely to make movement win.

**4. Does useful behaviour survive held-out initial conditions?**
Inconclusively, at the sample size this bounded pilot could afford. §7's closed-loop evaluation
on 4 genuinely held-out initial conditions (never used in generating the predictor's training
data) found all five controllers — the frozen TD-MPC2 checkpoint, both structured planners, the
bare analytical teacher, and zero-hold — statistically indistinguishable in discounted return
and tracking error. No controller demonstrated a performance advantage that clearly survived
held-out testing. One asymmetry did appear: the frozen TD-MPC2 checkpoint terminated early on
1 of 4 held-out episodes and relied on its own fallback chain for every tick of a different
one, while neither structured planner (which scores the same explicit objective fresh at every
tick, independent of any trained policy's coverage) did either — a real but narrow finding
about generalization robustness, not about return or tracking quality.

**5. Did RL add anything beyond the demonstration-initialized policy and planner?**
No RL training happened in this phase (question 6/the gate decision below explains why), so
there is no new RL-trained artifact to evaluate here. Using the one RL-trained artifact
available — the preserved frozen TD-MPC2 checkpoint — as the point of comparison: §7 found it
performed statistically indistinguishably from, and in the generalization sense above somewhat
less robustly than, the non-learned structured and analytical planners on held-out conditions.
On the evidence collected in this phase, the existing RL training does not demonstrate an
advantage over a well-constructed explicit planner for this task and regime.

**6. What remains before testing adaptation to hidden mechanical changes?**
Per `SECTION8_RL_GATE_DECISION.md` §8.3, concretely:
- A predictor that beats the analytical Jacobian baseline at the horizons actually planned over
  — not yet achieved; without this, a learned correction has no demonstrated role to adapt.
- Actually exercising the dynamics-randomization environments that already exist in this
  codebase (`ENVIRONMENT_B_EPISODE_LEVEL`, `ENVIRONMENT_C_WITHIN_EPISODE`) — every dataset and
  evaluation in this phase used only the fixed-parameter `ENVIRONMENT_A_NOMINAL`; adaptation to
  *changing* mechanical properties cannot be tested against data that never varied them.
  *(Memory note for future phases: this hardware/sim stack's online real-time runners live
  under `proper_research/hardware/online/` — `CameraSource`/`RobotSink`/`AdvancerSink`/
  `OnlineMPCRunner` — not touched in this simulation-only phase, but relevant context for
  whatever eventually follows an adaptation study.)*
- Confirming whether larger-deflection insertion regimes (where the beam's response is more
  nonlinear, and where a learned correction over the Jacobian is more plausible) were actually
  exercised — §4.4's bounded dataset covered the intended 25–90mm insertion range well, but
  recorded displacement magnitudes stayed modest (under 5mm); the regime where a learned
  correction might earn its keep was not clearly reached.
- A reliable terminal-value or validated longer-horizon signal (§5.2 found the existing critic
  uncalibrated under the corrected contract); this phase's planner stayed strictly finite-
  horizon specifically to avoid relying on it.
- The real-time gap found in §9 (every non-trivial controller tested, including the frozen
  checkpoint, exceeded the real 0.1s control period) would need closing before any
  adaptation study that assumes closed-loop real-time operation.

## Overall verdict

This phase tested, rather than assumed, whether explicit physical structure improves
prediction and planning over the prior implicit-FK-learning approach. It does not, in this
bounded pilot, at this task scale and modest-deflection regime — a negative result reached
through matched, multi-angle comparison (one-step accuracy, multi-step accuracy, candidate
ranking, and closed-loop evaluation, each independently), not a single ambiguous metric. The
conditional RL pilot was correctly not attempted, because its own stated precondition was
checked honestly and found unmet, per §8.
