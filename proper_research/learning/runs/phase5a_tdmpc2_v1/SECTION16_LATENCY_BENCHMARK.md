# Phase 5A Section 16 — End-to-End Real-Time Latency Benchmark

Code: `phase5a_tdmpc2/scripts/section16_latency_benchmark.py`. Results:
`section16_latency_benchmark.json` (100 trials, CPU, no GPU).

## 16.1 Three timings, kept separate (directive's explicit "raw-network vs full-planner" distinction)

| | median | p95 | p99 | max | ≤100ms (control period) | ≤70ms (tight sub-budget) |
|---|---|---|---|---|---|---|
| **network-only** (encode + policy prior, no planning) | 0.35 ms | 0.83 ms | 13.7 ms | 15.1 ms | ✅ (p99, max) | ✅ (p99, max) |
| **planner-only** (full MPPI latent rollout, Section 13, no real sim call) | 21.3 ms | 41.1 ms | 63.2 ms | 73.8 ms | ✅ (p99, max) | ✅ p99, ❌ max |
| **full end-to-end** (planner + the real environment's own physics step) | 62.4 ms | 90.2 ms | **118.0 ms** | **127.7 ms** | ❌ (p99, max) | ❌ (p99, max) |

## 16.2 Honest finding: the real physics solve, not the learned model, is the bottleneck

The bare neural network is effectively free (<1ms typical). The planner
alone comfortably fits the 100ms control period even at its tail. **The
full end-to-end loop exceeds the 100ms control period at p99 and max**
(118ms / 128ms) — and the gap between "planner-only" (median 21ms) and
"full end-to-end" (median 62ms) is almost entirely the real nonlinear
plant's own QP solve inside `env.step()`, not the planner's own
computation. This is reported as a genuine limitation, not minimized:
**as currently configured (horizon=4, 64 samples, 8 policy-seeded
trajectories, 3 iterations), this system would occasionally miss its own
100ms control period in a real deployed loop**, driven by the existing,
unmodified simulator's physics-solve cost rather than anything built in
this phase.

## 16.3 What this does and does not mean

- It does **not** mean the TD-MPC2 planner itself is too slow — Section
  13.3's isolated measurement and this section's "planner-only" row
  agree (~21-25ms median), comfortably inside budget.
- It **does** mean that, at this configuration, the overall control loop
  (as this benchmark defines "end-to-end") is occasionally too slow,
  purely because of the real solver's own cost, not the learned
  components' -- consistent with this being the SAME solver every other
  phase in this project has used, run here at the SAME cost, now exposed
  against a tighter latency bar than those offline analyses ever checked.
- A real deployment would likely decouple planning (at the control rate)
  from physics logging/telemetry, or reduce planner iterations/samples
  further, or accept executing the previous plan's action while the next
  one is still being computed (standard receding-horizon practice) --
  none of which this bounded pilot implements or claims to have solved.

## 16.4 Disclosed limitations

- CPU-only, no GPU, single-threaded Python loop overhead included in
  every number — not representative of an optimized/compiled deployment.
- 100 trials from one machine, one session — not a statistically
  rigorous latency characterization, just a first honest look.
