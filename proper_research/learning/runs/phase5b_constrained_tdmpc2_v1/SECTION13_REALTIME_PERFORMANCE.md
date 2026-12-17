# Section 13 — Real-time performance, properly separated timing

## 13.1 Setup

1000 real decisions (not simulator step time inferred as a proxy — the
directive explicitly warns against that), horizon=4 (default
`PlannerConfig`; the only horizon Section 10 found anywhere near the
stated deadlines), same checkpoint as Sections 10–11
(`world_model_pilot_seed1_pretrained.pt`). 4 categories measured
SEPARATELY, same 1000 real ticks across a sequence of episodes on the
default reference:

1. **`neural_inference`** — `model.encode` + one MPPI iteration's worth of
   latent rollout (`_latent_rollout_return`, 72 candidates × horizon 4),
   isolated from any feasibility checking at all.
2. **`full_constrained_planner`** — the COMPLETE `ConstrainedMPPIPlanner.plan()`
   call: candidate generation, acceleration clip (§4.7's fix), latent
   rollout, feasibility checking on every one of the 3 MPPI iterations,
   elite update, and the final independent re-verification of the
   elite-averaged mean sequence.
3. **`nonlinear_env_propagation`** — the REAL `env.step()` wall-clock time
   (the nonlinear beam solve) — reported separately, never used as a
   stand-in for any hardware deadline.
4. **`combined_loop`** — `plan()` + `env.step()` together, measured as one
   continuous span (not summed from 2+3 separately — this is what a
   deployed decide-then-execute loop would actually see).

**Hardware disclosure**: this is a single-process, non-optimized Python +
PyTorch (CPU) implementation on one development machine. These numbers are
NOT a claim about what dedicated/optimized/compiled/batched hardware could
achieve — they are reported because the directive explicitly asks for this
measurement on the actual system as built, not a projection.

## 13.2 Results (1000 decisions each)

| Category | Median (ms) | p95 (ms) | p99 (ms) | Max (ms) | Miss@70ms | Miss@100ms |
|---|---|---|---|---|---|---|
| neural_inference | 4.9 | 5.3 | 5.5 | 30.6 | 0/1000 (0%) | 0/1000 (0%) |
| full_constrained_planner | 98.5 | 101.1 | 103.5 | 171.4 | 1000/1000 (100%) | 158/1000 (15.8%) |
| nonlinear_env_propagation | 28.7 | 34.9 | 35.1 | 35.4 | 0/1000 (0%) | 0/1000 (0%) |
| combined_loop | 127.1 | 135.2 | 136.7 | 191.1 | 1000/1000 (100%) | 916/1000 (91.6%) |

Deadlines were NOT adjusted to produce a favorable result — both 70ms and
100ms are reported exactly as the directive specifies, including the
unfavorable ones.

## 13.3 Reading the breakdown

- **Neural inference alone is cheap** (~5ms median) and never misses
  either deadline — the learned world model itself is not the bottleneck.
- **The full constrained planner is the dominant cost** (~98.5ms median,
  ~20x the neural-inference-alone cost): the difference (~93.5ms) is spent
  on candidate generation/clipping, 3 MPPI iterations of feasibility
  checking (box/velocity/acceleration every iteration, TCP-workspace FK on
  the final iteration per §4.6's disclosed cost tradeoff), and the final
  independent re-verification. The planner alone already misses the 70ms
  deadline on 100% of decisions and the 100ms deadline on 15.8%.
- **Nonlinear env propagation (~28.7ms median) is real and non-trivial but
  secondary** to the planner's own cost — it alone would comfortably meet
  both deadlines.
- **The combined, realistic decide-then-execute loop misses the 100ms
  deadline on 91.6% of ticks** (median 127.1ms) and misses 70ms on every
  single tick measured. At horizon=4 — the SHORTEST horizon tested and the
  only one Section 10 found "close" to real-time — this constrained
  planner implementation, as currently built, does not meet either stated
  deadline in the large majority of decisions.
- This is consistent with, and sharpens, Section 10's own latency finding
  (median 98.3ms at horizon=4 there, matching the 98.5ms `full_constrained_planner`
  median found independently here): longer horizons (7/10/15) would only
  make this worse, not better (Section 10 §10.5).

## 13.4 What this does not show

This does not identify WHERE inside the planner the ~93.5ms (full planner
minus neural-inference-alone) is actually spent — breaking that down
further (candidate generation vs. per-iteration feasibility checking vs.
the final TCP-workspace re-verification) was not measured as its own
separate category here and would be a reasonable next profiling step
beyond this bounded section. It also does not evaluate any optimized
implementation (vectorized/batched feasibility checking, compiled model,
GPU, reduced candidate count) — those are legitimate paths to closing the
gap found here, but implementing and re-measuring them is out of this
bounded campaign's scope. The finding stands as measured: **as built, this
system does not meet either stated real-time deadline for the large
majority of decisions, even at its best-performing horizon.**
