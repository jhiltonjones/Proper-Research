# Phase 5C Section 9 — Hybrid architecture assessment

This is a writing task, not an experiment: per the directive, none of
the three architectures below is implemented in this phase. Each
specification is grounded explicitly in this phase's own findings
(cited by section) rather than general RL/MPC literature claims.

## 9.1 Architecture A — Full TD-MPC2 control

- **Observations**: the existing 33-dim flat observation (joint/
  insertion state, delay-window action history, task/reference vector)
  — unchanged from the current implementation.
- **Actions**: the existing 7-dim normalized joint-velocity +
  insertion-rate command.
- **Prediction responsibilities**: entirely learned — encoder→latent,
  latent dynamics model for every horizon step, a learned reward head,
  a learned terminal value, and a learned policy prior proposing
  candidates. Nothing about multi-step dynamics is analytical.
- **Compute frequency**: intended for full closed-loop control at the
  real control rate (10Hz target), replanning every tick via sample-
  based optimisation (CEM/MPPI-style).
- **Constraint handling**: only via the independent, non-learned
  `FullHorizonConstraintChecker` overlaid as a safety gate on the
  learned ranking — constraint satisfaction is NOT learned by the
  model itself, and (Section 1.3) this checker was never exercised
  during this phase's own training data collection, only at evaluation.
- **Expected advantages (in principle)**: if the learned model were
  accurate, a single unified framework could in principle discover
  action sequences an analytical linearization would miss, and could
  extend to settings with no good analytical model (e.g. contact) more
  naturally than a system built around one.
- **Known limitations (demonstrated this phase, not hypothetical)**:
  Section 6 showed the model's own reward/value pipeline ranks real
  candidates no better than chance (mean Spearman 0.014 against the
  oracle; single-step reward-prediction correlation also ≈0) — the
  exact mechanism this architecture depends on most. Section 4 showed
  training itself is unstable (non-monotonic tracking error; `pi_loss`
  trending the wrong way over 50,000 transitions). Section 5 showed the
  raw trained actor violates a real constraint when evaluated without
  the safety screen. Section 7 showed the safety wrapper itself
  (forward kinematics) dominates compute (~66% of the measured ~103ms
  decision time) — even a fixed learned core would not be real-time
  without that separate fix.
- **Catheter-integration requirements**: a reward/value pipeline shown
  to track real cost at better than chance (not demonstrated here), a
  stable training procedure (not demonstrated here), and a vectorized
  constraint-checking path (Section 7). None of these prerequisites are
  currently met.

## 9.2 Architecture B — Residual RL around analytical MPC

- **Observations**: the same 33-dim flat observation the analytical
  controller already consumes, plus the analytical controller's own
  planned action as additional context for the residual learner.
- **Actions**: a small, bounded residual delta added to the analytical
  controller's planned action, verified by the SAME independent
  `FullHorizonConstraintChecker` already used today (reusing, not
  relaxing, existing verification).
- **Prediction responsibilities**: the analytical linearized MPC
  (already re-linearizing every tick against the real nonlinear plant,
  established in Phase 5A/5B and reused unmodified throughout this
  phase) retains all multi-step dynamics prediction and primary
  feasibility reasoning. The RL component predicts nothing about
  dynamics — it learns only a residual policy mapping (state,
  base-action) → correction, learnable via simple policy-gradient/
  actor-critic methods with no learned world-model rollout in the loop
  at all, directly sidestepping Section 6's demonstrated failure mode.
- **Compute frequency**: same per-tick frequency as the existing
  analytical controller, which Section 5 measured at ~1.5s/tick for
  full re-linearization — far from 10Hz as-is. This is a pre-existing
  cost independent of whether residual RL is added, not introduced by
  this architecture.
- **Constraint handling**: unchanged from today's analytical-MPC path
  — the same real, independent, geometric feasibility checking, with
  the residual's output subject to the identical gate.
- **Expected advantages**: directly builds on the one family of
  components shown to work reasonably in this phase (Section 5's
  teacher and, on its own training task only, the BC student) while
  keeping the learning problem small and bounded — a residual
  correction, not full dynamics/value learning — which avoids Section
  6's demonstrated reward/value-ranking failure entirely, since there
  is no learned multi-step rollout to mis-rank. A bounded residual also
  naturally limits worst-case deviation from a known-reasonable base
  policy, consistent with Section 8's finding that the analytical
  controller was the one method that held up reasonably across
  held-out tasks while the purely learned/imitated methods did not.
- **Known limitations**: inherits the analytical controller's own
  ~1.5s/tick cost, which is the larger blocker to 10Hz than anything
  RL-related; the analytical controller's own tracking error is
  non-trivial (Section 3: 5.6–32mm depending on task), so the baseline
  residual RL would correct around is itself imperfect, especially on
  combined-motion trajectories; not empirically tested in this phase
  (no implementation, per the directive) — this is a reasoned
  prediction, not a demonstrated result.
- **Catheter-integration requirements**: the analytical controller's
  per-tick compute cost would need to be addressed (a separate, already
  -known problem) before this could run in real closed-loop 10Hz
  control; a contact/compliance-aware analytical base model (not yet
  built, explicitly out of scope this phase) would be needed before
  this architecture could extend past free-space navigation, since the
  residual only corrects a base whose own validity is limited to the
  regime the analytical model covers.

## 9.3 Architecture C — Hierarchical RL feeding constrained MPC

- **Observations**: a high-level policy sees a coarser, longer-horizon
  observation (tip position/orientation relative to the overall target,
  insertion depth, and — for future work — anatomical/geometry
  context); the low-level constrained MPC sees the same 33-dim per-tick
  observation it uses today, with the high-level policy's output
  substituted for the externally supplied reference.
- **Actions**: the high-level policy's "action" is a target waypoint or
  short reference segment (same units the benchmark tasks already use
  for references), not a direct joint/insertion-rate command; the
  low-level MPC's action remains the real 7-dim command, subject to the
  same feasibility checker as today.
- **Prediction responsibilities**: the high-level policy only reasons
  about task-level progress/subgoal selection, not fine-grained
  dynamics — a substantially easier learning problem than full
  action-level TD-MPC2, since it does not require the accurate
  multi-step latent dynamics/reward model Section 6 showed fails here.
  The low-level MPC keeps doing exactly what the already-partially-
  verified feasibility/tracking machinery from Phase 5B does.
- **Compute frequency**: high-level policy at low frequency (e.g.
  1–2Hz, matched to how often a new subgoal is meaningfully different);
  low-level MPC at the full control rate. Section 7's forward-
  kinematics vectorization need applies regardless of which
  architecture is chosen, since all three still rely on the same
  constraint-checking machinery for final safety.
- **Constraint handling**: entirely at the low level, unchanged from
  today's verified checker. An infeasible subgoal simply triggers the
  low-level controller's existing fallback behavior (zero-hold /
  best-feasible-candidate) — not a new failure mode.
- **Expected advantages**: decomposes the problem into a part RL is
  plausibly well-suited for (long-horizon subgoal sequencing, not
  requiring precise multi-step dynamics prediction) and a part already
  shown to work reasonably (low-level tracking via the analytical/
  constrained-MPC machinery). Most naturally extends toward future
  catheter/contact/complex-geometry work, since subgoal sequencing
  ("advance past this branch, then bend toward this vessel") is the
  kind of decision a hierarchical policy is suited to, while leaving
  safety-critical low-level tracking to already-independently-verified
  machinery.
- **Known limitations**: not tested in this phase (no implementation,
  per the directive); still depends on the low-level MPC actually
  reaching the subgoals it is given, which Sections 3 and 8 show is
  imperfect, especially on combined-motion tasks; introduces an
  untested credit-assignment problem (the high-level reward would need
  to reflect eventual task success, harder to shape than per-tick
  tracking error); needs genuine anatomical/vascular observations
  before it could plan clinically relevant subgoals, far beyond this
  phase's free-space-only scope.
- **Catheter-integration requirements**: a vascular/anatomical
  observation representation for the high-level policy (does not exist
  yet, out of scope this phase); the low-level MPC's real-time budget
  resolved (Section 7); a validated low-level controller that can at
  least approximately reach a given subgoal under contact, not
  attempted in any phase to date.

## 9.4 Evidence-based recommendation

Given that (a) Section 6 showed the specific mechanism Architecture A
depends on most — learned reward/value ranking — is the demonstrated,
not hypothetical, bottleneck; (b) Sections 5 and 8 showed the analytical
-controller family is the one method that holds up reasonably across
tasks without catastrophic failure, while the imitation-learned student
overfit severely to its single training task; and (c) Section 7 showed
the dominant real-time cost for any of these architectures is forward-
kinematics/constraint-checking, not neural inference, with a clear,
architecture-independent vectorization fix —

**the evidence most directly supports Architecture B (residual RL
around analytical MPC) as the next concrete step.** It is the only one
of the three that does not depend on first fixing the demonstrated
reward/value-ranking failure, builds directly on the one component
family shown to work reasonably in this phase, and keeps the learning
problem small and bounded rather than asking RL to learn full dynamics
from scratch.

**Architecture C (hierarchical)** is the most promising longer-term
path specifically toward catheter/contact work, because subgoal-level
decisions sidestep the fine-grained dynamics-prediction problem
entirely — but it carries more open, untested design questions (credit
assignment, subgoal representation, anatomical observations) and should
be pursued after Architecture B's residual-correction approach is
validated, not instead of it.

**Architecture A (full TD-MPC2)** is not recommended to pursue further
in its current form. Continuing to scale up the current system without
first directly addressing Section 6's demonstrated reward/value
miscalibration is not well-supported by this phase's evidence — more
training data or a larger model would not obviously fix a ranking
signal shown to be uncorrelated with reality from the very first
predicted step.

## 9.5 AUDIT CORRECTION (appended 2026-12-21, from `phase5c_tdmpc2_v2_audit`)

**Original claim treated as established** (9.2's "Expected advantages"
and 9.4): Architecture B's residual RL "directly sidestep[s] Section
6's demonstrated failure mode" and "avoids Section 6's demonstrated
reward/value-ranking failure **entirely**, since there is no learned
multi-step rollout to mis-rank."

**Correction**: this overstates what removing the multi-step latent-
dynamics rollout buys. A residual actor-critic policy still requires a
**critic** — a learned value function `Q(s, a)` (or `V(s)`) trained
from the environment's reward signal — to know which direction a
residual correction should move the base action. Section 6's single-
step finding (6.3: predicted reward uncorrelated with real reward, mean
correlation ≈0, even for the very first action from the very first
state) is a defect in the **reward head**, not specifically in the
**multi-step latent-dynamics rollout**. Removing the multi-step rollout
(what Architecture B actually does) removes dependence on *compounding*
dynamics-prediction error — it does **not**, by itself, remove
dependence on an accurate reward signal, since any actor-critic
training (residual or full) still needs a critic fit to that same
reward.

Whether a *newly trained* residual critic, fit on a different
(smaller, bounded-action) problem with a different training procedure,
would inherit the SAME single-step miscalibration Section 6 measured in
the current system is **not established either way** by this phase's
evidence — Section 6 did not test whether the defect lives in the
reward FUNCTION/observation pipeline generally (which a new critic
would also have to contend with) or specifically in how the current
latent-dynamics-coupled architecture learns to predict it (which a
residual critic, with a much simpler prediction target, might avoid).
The audit's §6 (bounded isolation test: can the reward head fit a small
fixed dataset at all?) is designed to start distinguishing these two
possibilities, but was not run as part of the original Phase 5C.

**Revised recommendation wording**: Architecture B removes dependence
on multi-step latent-dynamics rollout, which was one plausible
contributor to the ranking failure (6.4's "Learned dynamics
accuracy / multi-step prediction accuracy" row) — this is a real,
defensible reason to prefer it over Architecture A. It does **not**
automatically resolve a defect rooted in reward-signal fitting itself,
since a residual critic still depends on one. Architecture B should be
recommended on the basis that it is the smallest, most bounded next
learning problem that builds on the one component family shown to work
(Sections 5, 8) — not on the stronger, unsupported claim that it
sidesteps Section 6's failure mode entirely.
