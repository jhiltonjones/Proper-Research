# Phase 4C Section 12 — Adaptive memory investigation: D5/D15/D30/DP + context ablations

Data: `SECTION12A_D15_D30_RESULTS.json` (D15/D30 training), `SECTION12B_DP_RESULTS.json`
(DP training), `SECTION12C_ABLATIONS.json` (context ablations). Scripts:
`section12a_D15_D30_training.py`, `section12b_DP_training.py`, `section12c_ablations.py`.
Model code: `proper_research/learning/phase4c_extended_dynamics/models/persistent_context.py`.

Section 10/11 found model_D (Model D, GRU-sliding-window adaptive residual)
underperforming model_B/model_C and Model A at every horizon, on every
dataset, and — unlike B/C — not improving with more training data. This
section asks why, and whether a longer window (D15/D30) or a genuinely
different memory mechanism (DP, persistent recurrent state) fixes it.

## 12.1 — D5 vs D15 vs D30: does a longer sliding window help?
D5 is Section 10/11's existing model_D-on-L result (HISTORY_LEN=5, re-
encoded from zero every tick). D15/D30 use the SAME architecture/training
recipe/dataset (L, 73.4k transitions) with HISTORY_LEN=15/30 (verified:
the sliding-window re-encode mechanism in `differentiable_rollout.rollout_batch`
and `protocol_ab.online_adaptation_rollout` reads `HISTORY_LEN` from its
own module's global namespace at call time, so this is a correct, minimal,
runtime-only change — confirmed by inspecting `rollout_batch`'s source,
no file was edited to produce D15/D30).

| variant | part | h1 | h15 | h30 |
|---|---|---|---|---|
| D5 (L) | short | 3.34 | 13.40 | 18.83 |
| D5 (L) | long | 3.43 | 14.14 | 21.49 |
| D15 (L) | short | 3.03 | 13.77 | 21.10 |
| D15 (L) | long | 2.74 | 14.68 | 23.31 |
| D30 (L) | short | 3.31 | 11.37 | 17.56 |
| D30 (L) | long | 2.73 | 11.88 | 18.72 |

Widening the window gives a **modest** improvement (D30 beats D5/D15 by
~15% at h15, both partitions) but all three remain far worse than Model A
(short h15 1.81mm, long h15 4.96mm) and than model_B/model_C on L (short
h15 ~1.6-1.7mm, long h15 ~3.2-3.5mm — Section 10/11). **A longer window
alone does not fix Model D.**

## 12.2 — DP: a genuinely persistent context
DP (`ModelDP_PersistentContext`) replaces the sliding-window re-encode
(`nn.GRU` run over the last N ticks from a zero initial state, every
single tick) with a **true persistent recurrent state**: `nn.GRUCell`
stepped once per tick, carrying its hidden state forward across the whole
episode, reset only at episode boundaries. Verified correct before use:
`verify_persistent_matches_gru()` confirms the GRUCell-stepwise
computation is numerically identical (max abs diff 2.4e-7, float32 noise)
to running the reference `nn.GRU` over the same window at once — the two
are the same recurrence, so this only checks implementation correctness,
not whether persistence itself helps. Trained via single-K (K=15)
truncated BPTT (hidden state detached, not re-zeroed, at each window
boundary) on dataset W (12.9k transitions, 25-90mm) — **not** L and
**not** the D5/D15/D30 curriculum, both disclosed scope reductions (the
per-episode, unbatched truncated-BPTT loop is slower per gradient step
than the batched sliding-window approach, so W was used to keep wall time
reasonable; the comparison below is therefore suggestive, not a fully
matched ablation of "window vs. persistence" alone).

| variant | train set | part | h1 | h15 | h30 |
|---|---|---|---|---|---|
| D30 (sliding, longest window) | L (73.4k) | short | 3.31 | 11.37 | 17.56 |
| D30 (sliding, longest window) | L (73.4k) | long | 2.73 | 11.88 | 18.72 |
| DP (persistent) | W (12.9k) | short | 3.72 | 4.29 | 4.59 |
| DP (persistent) | W (12.9k) | long | 5.61 | 6.17 | 6.97 |

Two things stand out. First, DP's **error barely grows with horizon**:
short 3.72mm (h1) -> 4.59mm (h30), a 1.2x increase; long 5.61mm -> 6.97mm,
also 1.2x. D30's error grows ~5-7x over the same range (short 3.31->17.56,
long 2.73->18.72). Second, DP's **h1 (one-step) error is worse than
D30's on the long partition** (5.61mm vs 2.73mm) — so DP is not a strict
win; it trades a worse immediate prediction (likely reflecting the
simpler single-K, non-curriculum training recipe and smaller dataset) for
dramatically flatter, more stable long-horizon behavior. By h15 DP is
already better on both partitions despite the handicap, and the gap widens
at h30. **The memory *mechanism* (persistent state vs. windowed re-
encoding) looks like it matters far more than window length** — moving
D5->D15->D30 bought ~15%; moving to a persistent mechanism (even under a
weaker training recipe and 5.7x less data) bought a 2-4x reduction in
long-horizon error.

## 12.3 — Context ablations: does the learned context actually help?
Episode: Section 8's `G_step` pairing 0 (step stiffness change at tick 61,
insertion 39.0mm). Donor for `shuffled`: `G_gradual` pairing 0 (same
insertion, gradual instead of step change). D30 ablations use Phase 4B's
own audited `protocol_ab.online_adaptation_rollout` unchanged (HISTORY_LEN
runtime-patched to 30); DP's ablations are a smaller, separately
implemented 3-way set (`causal`/`zeroed`/`frozen_at_change`) against its
own step-wise mechanism — `reset` and `shuffled` are not meaningfully
distinct operations for a persistent state (no fixed window to clear or
swap a donor's entries into; `reset`-every-tick degenerates to `zeroed`),
so they are not reported for DP, disclosed rather than hidden.

**D30** (checkpoint seed1, lowest val MSE):

| context mode | pre-change 1-step mm | post-change-immediate mm | steady-state mm | h5 post-change | h15 post-change |
|---|---|---|---|---|---|
| causal (real context) | 1.22 | 0.73 | 1.46 | 8.95 | 23.72 |
| zeroed | 0.75 | 0.64 | 1.10 | 6.97 | 21.61 |
| reset | 0.75 | 0.64 | 1.10 | 6.97 | 21.61 |
| frozen at change | 1.22 | 0.73 | 1.02 | 5.72 | 19.92 |
| shuffled (donor: G_gradual) | 1.22 | 0.73 | 1.52 | 8.84 | 23.03 |

(`zeroed`/`reset` are numerically identical by construction once padded
to HISTORY_LEN — confirms the implementation is self-consistent, not a
new finding.)

**D30's causal context is uniformly worse than having no context at all**
(zeroed/reset): worse pre-change (1.22 vs 0.75mm), worse steady-state
(1.46 vs 1.10mm), worse h5 (8.95 vs 6.97mm) and h15 (23.72 vs 21.61mm).
Freezing the context at the moment of the change — so it stops updating
but isn't zeroed — does **better** than letting it keep updating causally
(steady-state 1.02mm, h15 19.92mm, D30's best result in this table).
**This directly explains Section 10/11's finding that Model D
underperforms Model A/B/C and doesn't improve with more data: its
sliding-window GRU context is not learning anything useful — it is
actively injecting harmful signal, and the harm gets worse, not better,
the longer it keeps updating online.** This is a genuine negative result
and is reported as such, not glossed over.

**DP** (checkpoint seed1, lowest val MSE):

| context mode | pre-change 1-step mm | post-change-immediate mm | steady-state mm |
|---|---|---|---|
| causal (real, persistent context) | 3.82 | 3.56 | 5.26 |
| zeroed | 5.37 | 4.85 | 15.47 |
| frozen at change | 3.82 | 3.55 | 5.16 |

**DP's causal context is clearly helpful**: removing it (zeroed) nearly
triples the steady-state error (15.47mm vs 5.26mm) and makes the one-step
error measurably worse too (5.37 vs 3.82mm pre-change). Freezing the
context at the change tick gives almost the same result as letting it
keep updating (5.16 vs 5.26mm steady-state) — the value DP's context
provides comes mostly from what it had already accumulated before the
change, not from tracking the post-change regime specifically within this
short (100-tick) episode.

## 12.4 — Summary
- **Window length (D5/D15/D30) is not the bottleneck.** Longer windows give modest gains (~15%, D5->D30) but the architecture stays far behind Model A/B/C regardless of window length.
- **The memory mechanism is the bottleneck.** The sliding-window re-encode-from-zero approach's learned context is actively harmful (ablation-confirmed on D30: causal context loses to no context at every metric). A genuinely persistent recurrent state (DP) is, by contrast, clearly beneficial (ablation-confirmed: removing it triples steady-state error) and gives far flatter horizon-degradation than any sliding-window variant, despite training on 5.7x less data and a weaker (non-curriculum) recipe.
- **DP is not a finished replacement for Model D** — its one-step accuracy remains well behind Model A, and the comparison to D5/D15/D30 is confounded by dataset size/training-protocol differences, disclosed above. The finding to carry forward is directional and mechanistic: *if* Model D's adaptive-context idea is pursued further, a persistent-state mechanism is a substantially more promising direction than widening the sliding window, and the window-based GRU context as currently implemented should be treated as a net negative, not a neutral-but-unhelpful addition.
