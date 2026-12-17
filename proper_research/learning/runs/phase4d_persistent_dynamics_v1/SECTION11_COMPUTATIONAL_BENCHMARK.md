# Phase 4D Section 11 — Computational Readiness Benchmarks

Script: `phase4d_persistent_dynamics/scripts/section11_computational_benchmark.py`.
CPU timing (this machine, single-threaded PyTorch, `torch.set_num_threads(1)`,
no GPU) — absolute numbers are machine-dependent; relative ratios and
budget-margin conclusions are the load-bearing result, as in Phase 4C
Section 15 (whose reference rows for the full nonlinear solve, Model A's
analytical linearization, and Model B's plain forward are reused
unchanged in `SECTION11_COMPUTATIONAL_BENCHMARK.json`'s
`reference_phase4c_section15`, since neither those architectures nor this
machine changed).

## 11.1 Single-step forward + context-update cost by batch size

Median / p95 / p99 over 200 repeats, batch sizes 1–256:

| batch | BP forward median/p95/p99 (ms) | BP context-update median (ms) | DP forward median/p95/p99 (ms) | DP context-update median (ms) |
|---|---|---|---|---|
| 1 | 0.0186/0.0195/0.0200 | 0.0100 | 0.0198/0.0203/0.0206 | 0.0112 |
| 8 | 0.0215/0.0226/0.0229 | 0.0128 | 0.0218/0.0236/0.0239 | 0.0127 |
| 32 | 0.0300/0.0311/0.0339 | 0.0179 | 0.0312/0.0327/0.0360 | 0.0178 |
| 128 | 0.0346/0.0360/0.0384 | 0.0251 | 0.0349/0.0358/0.0363 | 0.0249 |
| 256 | 0.0478/0.0509/0.0533 | 0.0350 | 0.0496/0.0517/0.0536 | 0.0341 |

BP and DP cost essentially the same per step (DP's extra analytical-term
addition is negligible next to the shared head/GRU cost) — consistent
with Phase 4C Section 15's own finding that the residual head's cost
doesn't depend on how the context was produced. Scaling from batch 1 to
256 is sub-linear (forward cost grows ~2.5x for a 256x batch increase):
both are dominated by fixed per-call Python/PyTorch overhead at these
tiny tensor sizes, not by FLOPs.

## 11.2 Multi-step rollout cost (sequential, recursion is inherently serial)

Median / p95 over 50 repeats, combined forward+context-update per step:

| batch | H=1 median/p95 (ms) | H=15 median/p95 (ms) | H=30 median/p95 (ms) |
|---|---|---|---|
| BP, B=1 | 0.030/0.033 | 0.436/0.467 | 0.902/0.913 |
| BP, B=32 | 0.048/0.049 | 0.692/0.696 | 1.377/1.416 |
| DP, B=1 | 0.034/0.034 | 0.464/0.469 | 0.928/0.986 |
| DP, B=32 | 0.049/0.051 | 0.712/0.722 | 1.403/1.434 |

A single-episode (B=1) 30-step rollout costs under 1ms for either model;
a 32-candidate batched rollout (the TD-MPC2-relevant case — scoring many
candidates per control tick) costs under 1.5ms even at H=30. Cost per
step is ~0.03ms regardless of horizon, confirming no hidden per-step cost
growth across the rollout.

## 11.3 Budget analysis (single step, B=1, forward + context update combined)

Production control period: **100ms (10Hz)**, with a stricter **70ms
solver-specific deadline** inside that cadence (corrected convention,
Phase 4D Section 2B / `controllers/mpc_delay_aware/`). 10/25/50/70/100ms
are the directive's requested checkpoints:

| model | 10ms | 25ms | 50ms | 70ms | 100ms |
|---|---|---|---|---|---|
| BP | 0.287% | 0.115% | 0.057% | 0.041% | 0.029% |
| DP | 0.309% | 0.124% | 0.062% | 0.044% | 0.031% |

Both models use under 0.31% of even the tightest (10ms) budget for a
single forward+context-update step, and under 1.5ms for a full 30-step,
32-candidate batched rollout (11.2) — several orders of magnitude of
headroom under every budget checkpoint, at any realistic control rate.
This matches Phase 4C Section 15's finding for model_B/C/D/DP almost
exactly (0.015–0.24ms/tick there vs. ~0.02–0.03ms/tick here) — the
persistent-context mechanism (GRUCell, O(1) per tick regardless of
episode length) adds no meaningful cost over the sliding-window or
stateless alternatives Phase 4C benchmarked.

## 11.4 Reference costs (reused unchanged from Phase 4C Section 15)

| method | mean time/tick |
|---|---|
| full nonlinear beam solve (25-90mm envelope) | 63.6–140.6ms |
| Model A analytical (`linearize_corrected`) | 14.8ms |
| model_B forward (plain learned) | 0.015ms |

Both BP and DP remain ~500-4,700x cheaper than the full nonlinear solve
and ~500-700x cheaper than Model A's own local linearization, while
matching model_B's cost to within the same order of magnitude (BP/DP's
~0.02-0.03ms vs model_B's 0.015ms) — the small gap is the GRU context
update, not the prediction head itself (11.1).

## 11.5 Conclusion

**No computational obstacle exists to using BP or DP inside a TD-MPC2
planning loop at any realistic control rate.** The entire remaining
computational budget at 10Hz (100ms) or even inside the 70ms solver
deadline is available for the planner's own search (candidate generation,
optimization, batched scoring across many candidates and horizons) — the
world model itself is not the bottleneck. This closes out the readiness
question computationally; Section 10's finding (ranking QUALITY, not
speed, favors the physics-anchored models) is the more consequential
constraint on which model to actually deploy.
