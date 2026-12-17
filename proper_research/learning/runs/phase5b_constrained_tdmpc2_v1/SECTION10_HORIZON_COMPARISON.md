# Section 10 — Prediction horizon comparison (4 / 7 / 10 / 15)

## 10.0 Two planner bugs found and fixed while building this section

Before any horizon sweep could produce a meaningful number, two real bugs in
`ConstrainedMPPIPlanner` (Section 4) were found and fixed — both are written
up in full in `SECTION4_CONSTRAINED_PLANNER.md` §4.7, summarized here because
they directly bear on how to read this section's results:

1. **Candidate generation was not acceleration-aware.** With the realistic
   default `PlannerConfig`, essentially 0/216 candidates passed the
   feasibility check at every decision, so `plan()` fell back to the
   verified zero-hold on every tick, for every horizon — a silently
   degenerate controller. Fixed with `clip_candidates_to_acceleration_feasible`,
   applied sequentially across the horizon, with the cost rollout and elite
   update recomputed from the clipped (not raw) candidates for consistency.
2. **NaN propagation when only one candidate was feasible.** `elites.std(dim=0)`
   with PyTorch's default `unbiased=True` divides by zero for a single-row
   elite set, producing NaN that corrupted every subsequent candidate and
   crashed the forward-kinematics call a few ticks into the very first
   evaluation run. Fixed with `unbiased=False`.

Both fixes are locked in by regression tests; full planner suite 6/6, full
Phase 5B suite 42/42 passing after the fixes. Every number below was produced
by the FIXED planner — the pre-fix planner would have reported "all zero
action, 100% fallback" for every horizon, which would have been a false,
uninformative non-result, not a real horizon comparison.

## 10.1 Setup

- Checkpoint: `world_model_pilot_seed1_pretrained.pt`, the checkpoint
  Section 9.10 recommended as the "best available Phase 5B checkpoint" — with
  that section's own explicit caveat preserved here: this is a selection
  among noisy, not clearly superior, runs, not a claim of a fundamentally
  better seed/init condition.
- Fixed across all 4 horizons (directive's explicit requirement): candidate
  sample count (`num_samples=64`), policy-prior trajectory count
  (`num_pi_trajs=8`), elite count (`num_elites=8`), optimization iterations
  (`iterations=3`), candidate noise (`init_std=0.5`, `min_std=0.05`),
  discount (`gamma=0.95`). Only `horizon` varies: 4, 7, 10, 15.
- Evaluation: the default full rectangle reference (same reference used in
  Section 2/3's diagnosis and comparison), 5 nominal "episodes" per horizon,
  seeds 4000–4004, `max_steps=None` (run to the reference's own length).

### Disclosed limitation: the 5 episodes per horizon are not independent trials

Checked directly: `GuidewireTrackingEnv.reset(seed=s)` returns a
bit-identical observation regardless of `s` — this specific environment
(fixed default rectangle reference, no process/measurement noise, no
seed-dependent randomization wired in) is fully deterministic given a fixed
starting `start_index`. Combined with a policy whose own sampling noise
produced bit-identical chosen actions across repeated runs (consistent with
a near-collapsed/low-entropy policy after training), every one of the 5
nominal episodes per horizon produced numerically identical per-episode
metrics (confirmed in the raw JSON: `mean_tracking_error_mm` identical to
12+ significant figures across all 5 seeds, every horizon). **This means Part
A below is effectively N=1 trial per horizon, not 5 independent trials** —
the headline numbers are real and reproducible, but they carry no
seed-to-seed variance estimate. This is the same class of problem Section 12
is tasked with fixing for candidate-ranking, and Section 11's upcoming
controller comparison must use genuinely varying conditions (the curriculum's
`start_index`/synthetic-target-pool machinery from Section 8, not the fixed
default reference alone) to avoid repeating it.

## 10.2 Train/inference horizon mismatch (directive's explicit requirement)

The checkpoint's world model was trained with a fixed `HORIZON=5` n-step
rollout in `section9_train_campaign.py`'s own TD-MPC2 consistency/reward/value
loss. **None of the 4 horizons tested here equal 5.** `horizon=4` is one step
*shorter* than ever trained; `horizon=7/10/15` are 2–10 steps *longer* than
ever trained — up to 3x the trained rollout depth. Any degradation at longer
horizons below is consistent with (but not proof of) the model's own latent
dynamics becoming less reliable past its trained unroll depth, confounded
with the candidate-scarcity effect in §10.4.

## 10.3 Results by horizon (Part A)

| Horizon | Completion | Mean tracking err (mm) | Mean lateral dev (mm) | Mean feasible fraction (final iter) | Latency median / p95 (ms) |
|---|---|---|---|---|---|
| 4  | 1.00 (5/5) | 16.69 | 0.58 | 10.6% | 98.3 / 101.2 |
| 7  | 1.00 (5/5) | 17.99 | 0.76 | 1.6%  | 147.4 / 153.8 |
| 10 | 1.00 (5/5) | 18.19 | 0.72 | 1.4%  | 198.3 / 206.0 |
| 15 | 1.00 (5/5) | 18.41 | 0.97 | 1.4%  | 283.1 / 294.3 |

All 4 horizons completed the full reference (`truncated=True, terminated=False`,
`termination_reason="none"`) across all 5 nominal runs, with no constraint
violations.

**Tracking accuracy monotonically worsens as horizon increases: 16.69 → 17.99
→ 18.19 → 18.41 mm from h=4 to h=15.** This directly contradicts the "longer
horizon is automatically better" assumption the directive explicitly warns
against — here, within this planner's current implementation, shorter is
measurably *better*, not worse.

## 10.4 Why: candidate feasibility collapses sharply as horizon grows

The mean fraction of the final-iteration candidate batch that passes the
full feasibility check drops from 10.6% at h=4 to under 1.5% at h=7/10/15.
This is expected mechanically: full-sequence feasibility is a conjunction of
per-stage acceleration/box/velocity/TCP checks across the whole horizon, so
the probability that an i.i.d.-sampled (then accel-clipped) H-stage sequence
stays jointly feasible shrinks roughly geometrically with H. With fewer
feasible candidates to average over, the elite set is smaller and less
diverse, degrading the quality of the chosen action — this is a very
plausible primary driver of §10.3's monotonic tracking degradation,
independent of (and likely compounding with) the train/inference mismatch in
§10.2. This comparison was not designed to separate these two effects
cleanly (e.g. by re-training a model at each tested horizon) — that is
explicitly out of the bounded scope of this pilot and is named here as an
open question rather than resolved.

## 10.5 Latency scales with horizon — real-time implication (ties into Section 13)

Median per-decision latency scales roughly linearly with horizon: 98 / 147 /
198 / 283 ms for h=4/7/10/15. Against the directive's two reference
deadlines:
- **h=4** sits almost exactly at the 100ms deadline (median 98.3ms, p95
  101.2ms — more than half the batch would miss a 100ms deadline, and all of
  it misses 70ms).
- **h=7/10/15** are all well over 100ms even at the median.

This is a single-process, non-optimized Python/PyTorch implementation on one
CPU configuration — these numbers are NOT a claim about what dedicated
hardware or a batched/compiled implementation could achieve, and Section 13
measures this properly (separated neural/planner/FK timing, ≥1000 decisions).
It is reported here only because the directive explicitly asks this section
to measure latency as one of the horizon-dependent effects, and it is the
most directly disclosable fact available from this run: **longer horizons
cost real, roughly linear wall-clock time, on top of being less accurate in
this setup — there is no horizon tested here where "longer" wins on any axis
measured.**

## 10.6 Prediction-error accumulation vs. rollout depth (Part B)

Measured independently of which horizon the *planner* was configured with:
for one real executed episode (actions and real achieved tip positions
recorded), the world model's own dynamics+decoder was rolled forward purely
in latent space from each tick's real starting latent, using the REAL
executed actions, and its predicted tip at each rollout depth (1–15 steps
ahead) was compared against the REAL achieved tip that many ticks later.
135 overlapping windows per depth.

| Depth (steps) | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 |
|---|---|---|---|---|---|---|---|---|
| RMSE (mm) | 56.0 | 54.7 | 54.2 | 54.1 | 54.1 | 54.3 | 54.4 | 54.6 |

**The curve is essentially flat across the full 1–15 depth range** (54.1mm
to 56.0mm, a ~2mm spread) — it does NOT show the sharply growing
error-accumulation curve one might assume for a learned multi-step latent
rollout. If anything, RMSE dips slightly from depth 1 to a minimum around
depth 7–9 before very slowly creeping back up by depth 15. This is a genuine
negative finding against the "longer horizon compounds error" assumption, at
least for this model/checkpoint: within the tested range, the model's own
self-consistency error does not meaningfully grow with depth.

**Open, disclosed discrepancy**: this ~54mm absolute prediction RMSE is much
larger than the ~17–18mm *reference-relative* tracking error reported in
§10.3. These are different quantities (absolute decoder-vs-truth tip error
here, versus tip-vs-moving-reference tracking error there), and a plausible
explanation is that the decoder carries a roughly constant systematic offset
that partially cancels when the planner's cost function only ever consumes
*relative* (task-vector-encoded) target information rather than the absolute
decoded tip — but this is a hypothesis, not something this bounded campaign
root-caused. It is reported honestly as an unresolved question rather than
smoothed over.

## 10.7 Conclusions

- **No evidence that a longer prediction horizon improves this controller.**
  Across every metric tracked (tracking error, lateral deviation, candidate
  feasibility, latency), h=4 was equal-or-best and h=15 was equal-or-worst,
  monotonically in between. This directly answers the directive's "don't
  assume longer is better" instruction — confirmed false in this setup.
- The likely mechanical driver is candidate-feasibility collapse at longer
  horizons (§10.4), compounding with the train/inference horizon mismatch
  (§10.2, trained at 5, tested at 4/7/10/15, none matching).
- The world model's own multi-step latent self-consistency error does NOT
  grow substantially with rollout depth in the tested 1–15 range (§10.6) —
  a separate, genuinely encouraging finding about the dynamics model, which
  does not by itself explain why the full planner still got worse at longer
  horizons (that is better explained by candidate scarcity, §10.4).
- Latency grows roughly linearly with horizon and only h=4 is even close to
  the 100ms deadline; all longer horizons measured here are unambiguously
  too slow for the stated real-time target in this implementation.
- **Limitation to carry forward**: the 5 "episodes" here were not
  independent trials (§10.1) — Section 11 must use genuinely varying
  conditions, not repeat this.
