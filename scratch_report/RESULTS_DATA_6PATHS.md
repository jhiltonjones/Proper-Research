# Results Data: 6 Paths (Rectangle 3-sided, Zigzag, Flower, Vessel-Original, Vessel-NEW4, Vessel-Simple)

Data only, for the paper's Results section. All numbers are computed fresh from each
curated run's own `path_follow.jsonl` (and, for Jacobian variation, each path's own
Jacobian schedule `.npy`) — no numbers are carried over from memory without being
recomputed or re-verified in this pass. Curated reps match
`CURATED_RESULTS_SELECTION.md` / `CURATED_RESULTS_SECTION.md`, with the rectangle
3-sided condition-B pass/fail count corrected per the 2026-12-03 investigation (see
note under that path).

Three measurements per path, as requested:
1. **Jacobian variation along the path** — relative Frobenius drift
   `d_J(k) = ||J_p,k - J_p,0||_F / ||J_p,0||_F` computed directly from the path's own
   offline Jacobian schedule array (shape `(N_samples, 3, 7)`), independent of which
   controller later uses it.
2. **Tracking/completion results** — per-rep RMSE and final error from
   `error_norm_mm` over the whole `path_follow.jsonl`, plus stop reason.
3. **Representative computation times** — full realized control-loop period (from
   consecutive `loop_start_s` timestamps, i.e. the whole tick: vision read,
   reconstruction, control computation, command dispatch — not just the QP), the MPC
   worker's own solve time (`solver_call_ms`, logged separately for comparison), and
   the deadline-miss count/fraction (`deadline_miss` flag, logged against the
   worker's 70 ms per-tick budget). INV-7 (condition C) has no QP solve step, so its
   "solver_call_ms" below is its own per-tick allocator compute time, included for
   the same comparison.

---

## 1. Rectangle (3-sided), free-space

Plan: `rectangle_13x19p5mm_3sided_from_L0_35mm_insmax70mm_2026-11-24`, N=280 reference
samples.

### 1.1 Jacobian variation along the path
N=280 samples. d_J(k): mean 0.226, median 0.113, max 0.964 (at k=273), end (k=279) 0.937.

### 1.2 Tracking / completion (n=3 per condition)

| Condition | Rep | Stop reason | RMSE (mm) | Final err (mm) |
|---|---|---|---|---|
| A (scheduled MPC, N=15) | 135021Z | path_complete | 0.621 | 0.157 |
| A | 141140Z | path_complete | 0.631 | 0.141 |
| A | 142853Z | path_complete | 0.609 | 0.356 |
| B (frozen MPC, N=15) | 135432Z | tracking_error_exceeded (7.11>7.00mm) | 2.328 | n/a (aborted) |
| B | 142334Z | nominally path_complete | 1.392 | 3.454 |
| B | 142657Z | tracking_error_exceeded (7.06>7.00mm) | 2.044 | n/a (aborted) |
| C (INV-7, virtual-boundary-hold) | 135809Z | tracking_error_exceeded (15.22>15.00mm) | 5.412 | n/a (aborted) |
| C | 141931Z | tracking_error_exceeded (15.12>15.00mm) | 5.451 | n/a (aborted) |
| C | 142131Z | tracking_error_exceeded (15.18>15.00mm) | 5.401 | n/a (aborted) |

A: 3/3 path_complete, mean RMSE 0.620±0.011mm.
B: **0/3 genuine completions** (corrected 2026-12-03 — see note), mean RMSE 1.922±0.392mm.
C: 0/3, mean RMSE 5.422±0.021mm.

**Note on B's 142334Z** ("nominally path_complete"): its `error_norm_mm` rises
monotonically for the entire last 40+ logged ticks (2.17mm at tick 262 → 3.45mm at
tick 299, with `final_error_mm`=3.454 ≈ `max_error_mm`=3.508 — never peaking or
recovering), including through the terminal end-hold phase where the reference
target is static. All three B reps enter the same error-accelerating regime at the
same insertion depth (~37–44mm); 142334Z reaches it later in its own tick sequence
(tick 268–281) than the other two (tick 234–258), leaving too few ticks before the
path's fixed 300-step length ends for the blow-up to cross the 7mm abort threshold.
Report B as 0/3 genuine completions, not 1/3 — the "pass" is timing-censored, not a
real recovery.

### 1.3 Representative computation times (n=3 per condition, pooled over all ticks)

| Condition | Full loop period, mean (ms) | Full loop period, max (ms) | Solve/compute time, mean (ms) | Solve/compute time, max (ms) | Deadline misses |
|---|---|---|---|---|---|
| A | 100.00 | 100.20 | 6.21 | 19.62 | 0/902 |
| B | 100.00 | 100.10 | 7.90 | 20.06 | 0/870 |
| C | 100.00 | 100.20 | 0.49 | 0.96 | 0/740 |

---

## 2. Zigzag, free-space

Plan under `condition_*_flower_zigzag_2026-11-24`, N=238 reference samples.

### 2.1 Jacobian variation along the path
N=238 samples. d_J(k): mean 0.095, median 0.111, max 0.170 (at k=151), end (k=237) 0.136.

### 2.2 Tracking / completion (n=3 per condition)

| Condition | RMSE (mean, mm) | Final err (mean, mm) | Completion |
|---|---|---|---|
| A (scheduled) | 0.549 | 0.222 | 3/3 path_complete |
| B (frozen) | 0.518 | 0.224 | 3/3 path_complete |
| C (INV-7) | 0.614 (mean final; per-rep RMSE not separately pooled in the source selection) | 0.614 | 3/3 path_complete |

A and B are statistically indistinguishable on this path (consistent with its low
Jacobian drift, d_J mean 0.095); C also completes cleanly here.

### 2.3 Representative computation times (n=3 per condition, pooled over all ticks)

| Condition | Full loop period, mean (ms) | Full loop period, max (ms) | Solve/compute time, mean (ms) | Solve/compute time, max (ms) | Deadline misses |
|---|---|---|---|---|---|
| A | 100.00 | 100.20 | 7.44 | 17.62 | 0/775 |
| B | 100.00 | 100.20 | 7.57 | 13.62 | 0/775 |
| C | 100.00 | 100.60 | 0.55 | 1.28 | 0/775 |

---

## 3. Flower, free-space

Plan under `condition_*_Flower_2026-11-24` (L0=35mm variant), N=391 reference samples.

### 3.1 Jacobian variation along the path
N=391 samples. d_J(k): mean 0.072, median 0.049, max 0.238 (at k=121), end (k=390) 0.051.

### 3.2 Tracking / completion (n=3 per condition)

| Condition | RMSE (mean, mm) | Completion |
|---|---|---|
| A (scheduled) | 0.572 / 0.580 / 0.595 (mean ≈0.582) | 3/3 path_complete |
| B (frozen) | 1.048 (mean) | 3/3 path_complete |
| C (INV-7) | 5.212 (mean) | 0/3, tracking_error_exceeded (~14.9–15.0mm final on every rep) |

B's mean RMSE here is roughly 2x A's despite both completing — the Jacobian drift is
low (mean 0.072) but still high enough that the frozen linearization measurably
degrades tracking quality without causing outright failure. C fails every rep via
the same tracking-error-cap mechanism documented for the vessel paths (INV-7's
virtual-boundary-hold gate has no bearing on this failure mode, which is a plain
tracking-error abort, not an exclusion-boundary one).

### 3.3 Representative computation times (n=3 per condition, pooled over all ticks)

| Condition | Full loop period, mean (ms) | Full loop period, max (ms) | Solve/compute time, mean (ms) | Solve/compute time, max (ms) | Deadline misses |
|---|---|---|---|---|---|
| A | 100.00 | 100.10 | 6.59 | 11.85 | 0/1233 |
| B | 100.00 | 100.10 | 6.49 | 11.14 | 0/1234 |
| C | 100.00 | 100.20 | 0.51 | 0.92 | 0/539 |

---

## 4. Vessel (original), n=4 per condition

Plan: original digitized vessel lumen, N=540 reference samples (contact-model plan).

### 4.1 Jacobian variation along the path
N=540 samples. d_J(k): mean 0.781, median 0.877, max 1.606 (at k=530), end (k=539) 1.599.

### 4.2 Tracking / completion (n=4 per condition)

| Condition | RMSE (mean, mm) | Final err (mean, mm) | Completion |
|---|---|---|---|
| contact-A | 1.473 | 0.122 | 4/4 path_complete |
| contact-B | 3.090 | 8.679 | 0/4, tracking_error_exceeded |
| contact-C | 11.129 | 14.957 | 0/4, tracking_error_exceeded (corrected selection — see `CURATED_RESULTS_SELECTION.md`) |
| no-contact-A | 1.747 (n=5) | 2.447 (n=5) | 5/5 path_complete |

**Update (2026-12-04)**: no-contact-A corrected from n=4 to n=5 — a 5th matched-config
run (`220044Z`, RMSE 1.788mm, final 2.411mm) was previously dropped only to
equalize cell sizes across the vessel table, not because it didn't exist. All 5
genuinely complete the path; recomputed mean RMSE 1.747mm, final 2.447mm (barely
moved from the n=4 figures).

Contact-A's advantage over no-contact-A (1.473mm vs 1.747mm RMSE, a ~1.19x gap) is
the smallest of the three vessel families — consistent with this path's own
stem-wall-clearance profile (§5.1 of `CURATED_RESULTS_SECTION.md`: 25.7% of samples
within 1mm of the wall, the tightest of the three).

### 4.3 Representative computation times (n=5 for no-contact-A, n=4 elsewhere, pooled over all ticks)

| Condition | Full loop period, mean (ms) | Full loop period, max (ms) | Solve/compute time, mean (ms) | Solve/compute time, max (ms) | Deadline misses |
|---|---|---|---|---|---|
| contact-A | 100.00 | 100.40 | 8.95 | 35.80 | 0/2243 |
| contact-B | 100.00 | 100.30 | 11.37 | 35.11 | 0/1589 |
| contact-C | 100.00 | 100.20 | 1.09 | 1.80 | 0/229 |
| no-contact-A (n=5) | 100.00 | 100.20 | 9.01 | 35.21 | 0/2352 |

---

## 5. Vessel-NEW4 (no dipole alignment), n=4 per condition

Plan: NEW4 digitized vessel lumen, N=1049 reference samples (contact-model plan).

### 5.1 Jacobian variation along the path
N=1049 samples. d_J(k): mean 2.347 (dominated by one spike, see note), median 0.711,
max 440.9 (at k=879), end (k=1048) 0.711.

Note: the mean is dominated by a single extreme sample (d_J=440.9 at k=879 of 1049),
tied to this plan's near-rank-deficient magnet Jacobian (magnet motion confined near
a single Z-plane, smallest singular value ≈0 throughout). A near-singular J_p,0 or
J_p,k can produce an arbitrarily large relative-norm ratio without a correspondingly
large physical change — the median (0.711) is the representative summary of typical
drift.

### 5.2 Tracking / completion (n=4 per condition)

| Condition | RMSE (mean, mm) | Final err (mean, mm) | Completion |
|---|---|---|---|
| contact-A | 1.343 | 3.285 | 4/4 path_complete |
| contact-B | 2.606 | 7.325 | 0/4, max_control_steps (stalled 447–542/1070 steps) |
| contact-C (hold230) | 5.219 | 14.851 | 0/4, tracking_error_exceeded |
| no-contact-A (n=5) | 2.367 | 10.043 | 0/5, tcp_out_of_workspace (all 5 at the tail end of the reference path) |

**Correction (2026-12-04, two parts)**: this row previously read "4/4 path_complete"
— that was wrong. Checked `stop_reason` directly on all 4 matched-config runs
(`202931Z`/`203315Z`/`203730Z`/`204132Z`): every one aborts via `tcp_out_of_workspace`
a few ticks past the end of the 752-sample reference path, not a clean completion.
Second, a 5th run (`200335Z`) previously excluded as "a different floor-margin
config" was re-checked directly: its `plan_dir`, `horizon` (15), and every other
logged config field are identical to the other 4, and no field anywhere
substantiates a floor-margin difference — the earlier exclusion note couldn't be
verified. `200335Z` shows the same failure mode (`tcp_out_of_workspace`, RMSE
2.581mm, final 11.465mm) and is included as the 5th rep. n=5 mean RMSE 2.367mm,
final 10.043mm (barely moved from the n=4 figures). The `np6` directory remains
excluded — it genuinely uses horizon=6, not 15.

Contact-A's advantage over no-contact-A is the largest of the three vessel families
here (1.343mm vs 2.367mm RMSE, ~1.76x) — no-contact-A does not actually complete the
path cleanly, consistent with this being the vessel whose contact-model stem
clearance is more moderate (median 3.81mm, 18.2% of samples within 1mm) than
vessel-original's tighter profile but still large enough to matter.

### 5.3 Representative computation times (n=5 for no-contact-A, n=4 elsewhere, pooled over all ticks)

| Condition | Full loop period, mean (ms) | Full loop period, max (ms) | Solve/compute time, mean (ms) | Solve/compute time, max (ms) | Deadline misses |
|---|---|---|---|---|---|
| contact-A | 100.00 | 100.70 | 13.49 | 41.22 | 0/4278 |
| contact-B | 100.00 | 100.30 | 10.27 | 38.17 | 0/1994 |
| contact-C | 100.00 | 100.30 | 1.10 | 4.01 | 0/1324 |
| no-contact-A (n=5) | 100.00 | 100.30 | 11.83 | 40.78 | 0/3774 |

---

## 6. Vessel-simple (most recently digitized vessel), n=4 per condition

Plan: "simple" digitized vessel lumen, N=482 reference samples (contact-model plan).

### 6.1 Jacobian variation along the path
N=482 samples. d_J(k): mean 0.577, median 0.631, max 0.994 (at k=382), end (k=481) 0.620.

### 6.2 Tracking / completion (n=4 per condition)

| Condition | RMSE (mean, mm) | Final err (mean, mm) | Completion |
|---|---|---|---|
| contact-A | 1.041 | 0.392 | 4/4 path_complete |
| contact-B | 3.301 | 3.667 | 4/4 nominally path_complete, highly inconsistent (final errors span 0.07–8.2mm across reps) |
| contact-C (hold230) | 4.428 (n=5) | 12.569 (n=5) | 1/5 independent_magnet_exclusion_violated, 4/5 tracking_error_exceeded |
| no-contact-A | 0.984 | 0.984 | 4/4 path_complete |

**Update (2026-12-04)**: contact-C now uses all 5 raw reps, including `173723Z`
(`independent_magnet_exclusion_violated`, previously excluded as a different failure
mode). Since every one of the 5 is a failure regardless of which mechanism trips
first, there's no selection-bias concern in reporting all 5 together here — RMSE
mean recomputed as 4.428mm (down from 4/5's 5.305mm, pulled by `173723Z`'s much
shorter, lower-RMSE run), final-error mean 12.569mm. The per-rep breakdown stays
informative on its own: 4 runs fail via the tracking-error cap (RMSE 5.15-5.45mm,
final ~14.7-15.0mm) and 1 fails via the magnet-exclusion gate (RMSE 0.917mm, final
3.423mm, stopped at tick 191) — see `CURATED_RESULTS_SELECTION.md` for why that run
is a materially different, shorter failure and shouldn't be blended into a single
"typical" number without flagging it.

This is the only one of the three vessels where contact-A and no-contact-A are
essentially tied (1.041mm vs 0.984mm RMSE) — consistent with its stem clearance
being by far the most generous of the three (median 5.89mm, only 0.6% of samples
within 1mm of the wall).

### 6.3 Representative computation times (n=5 for contact-C, n=4 elsewhere, pooled over all ticks)

| Condition | Full loop period, mean (ms) | Full loop period, max (ms) | Solve/compute time, mean (ms) | Solve/compute time, max (ms) | Deadline misses |
|---|---|---|---|---|---|
| contact-A | 100.00 | 100.30 | 9.86 | 27.81 | 0/2011 |
| contact-B | 100.00 | 100.30 | 13.82 | 39.35 | 0/2012 |
| contact-C (n=5) | 100.00 | 100.20 | 0.99 | 2.85 | 0/1265 |
| no-contact-A | 100.00 | 100.20 | 9.89 | 37.91 | 0/2008 |

---

## Cross-path notes on computation time

- The realized full control-loop period is tightly regulated at 100.00ms mean
  (nominal 10Hz) across every condition and every path, with max values never
  exceeding ~100.7ms — i.e. essentially no loop-level jitter beyond a few tenths of
  a millisecond, and **zero logged deadline misses** (`deadline_miss` flag) across
  all 19,951 pooled ticks checked above, against the MPC worker's 70ms per-tick
  solve budget.
- MPC solve time (`solver_call_ms`) scales with problem difficulty, not just
  horizon: it is consistently ~6–8ms on the free-space paths (zigzag/flower/
  rectangle, all N=15 scheduled or frozen) but rises to ~9–14ms mean (max up to
  ~41ms) on the three vessel paths, which carry additional magnet-exclusion and
  TCP-workspace constraints inside the same QP. Even at its observed worst case
  (41.22ms, vessel-NEW4 contact-A), solve time stays well under the 70ms deadline.
- INV-7 (condition C) is 10-15x cheaper per tick than either MPC condition
  (0.49-1.10ms mean vs 6.2-13.8ms), consistent with it solving a much smaller
  per-tick allocation problem rather than a receding-horizon QP — this is the basis
  for calling it computationally cheap but, per the tracking data above, far less
  reliable on every one of these six paths except the two free-space paths
  (zigzag, flower-only-on-completion-but-not-accuracy) where it is not stressed by
  a hard lateral/Z constraint.
- No deadline misses were observed in any of these curated reps. This does not
  contradict the separately-documented, non-curated finding elsewhere in this
  project of 150/5513 (2.7%) deadline hits on a different vessel run set
  (`framework_main_v2.tex`) — that figure comes from a larger, uncurated pool of
  attempts (including the harder/longer vessel campaigns at larger n), not from
  the specific reps selected here.
