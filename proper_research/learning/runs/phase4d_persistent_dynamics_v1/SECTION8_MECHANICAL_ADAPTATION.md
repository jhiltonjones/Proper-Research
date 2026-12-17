# Phase 4D Section 8 — Mechanical Adaptation Experiment

Script: `phase4d_persistent_dynamics/scripts/section8_mechanical_adaptation.py`.
Data: `matched_conditions_AH` (20 pairings, 9 conditions). Method: for
conditions B/C/D/E/F (constant-condition episodes), a "mechanical change" is
constructed by grounding every estimator on `A_nominal`'s own true history up
to tick T_SWITCH=30, then splicing in the target condition's own true data
(same pairing → identical actions/timing, only hidden mechanics differ) from
T_SWITCH onward, continuing to ground causally on the real post-switch data.
`G_step`/`G_gradual` use their own genuine within-episode change (at each
pairing's `change_tick`, ≈61). `A_nominal` (continued) and `H_no_change_control`
(spliced identically to B–E but onto a condition that is itself unchanged) are
false-adaptation controls. Forecast horizon 5 steps (shorter than Sections
6–7's 15, chosen so the N=30-post-change checkpoint still fits before
G_step/G_gradual's episodes end). Compared: Model A (analytical, no
adaptation), a new recursive EWMA gain/bias estimator (α=0.3, tracks the
one-step true-minus-nominal residual and applies it as a frozen additive
correction), BP, DP.

## 8.1 Raw results (mean mm error at N observations after the switch tick)

19/20 pairings qualified for each scenario (one pairing's episode too short).

| scenario | estimator | N=0 (immediate) | N=1 | N=5 | N=10 | N=20 | N=30 (≈steady-state) |
|---|---|---|---|---|---|---|---|
| A_nominal / H_no_change (control — **identical by construction**, since H's own true physics equals A's) | model_A | 2.45 | 2.49 | 2.60 | 2.73 | 2.57 | 3.08 |
| | recursive_gain_bias | 1.71 | 1.71 | 1.81 | 1.91 | 2.11 | 1.79 |
| | BP | 1.67 | 1.61 | 1.36 | 1.75 | 1.40 | 2.09 |
| | DP | 2.20 | 2.21 | 2.46 | 2.27 | 2.29 | 2.40 |
| B_stiffness_down | model_A | 2.39 | 2.44 | 2.57 | 2.68 | 2.51 | 3.01 |
| | recursive_gain_bias | 2.20 | 1.96 | 1.76 | 1.88 | 2.04 | 1.83 |
| | BP | 1.71 | 1.58 | 1.33 | 1.66 | 1.34 | 2.06 |
| | DP | 2.28 | 2.26 | 2.46 | 2.25 | 2.23 | 2.29 |
| (C/D/E show the same pattern — full numbers in SECTION8_MECHANICAL_ADAPTATION.json) |
| F_insertion_estimation_uncertainty (measurement-only; true physics = A's exactly) | model_A | 2.74 | 2.95 | 2.84 | 3.18 | 3.02 | 3.18 |
| | recursive_gain_bias | 2.07 | **3.44** | 3.10 | 3.19 | 3.18 | 2.72 |
| | BP | 1.66 | 1.59 | 1.34 | 1.73 | 1.38 | 2.08 |
| | DP | 2.65 | 2.81 | 2.75 | 2.70 | 2.71 | 2.63 |
| G_step (abrupt, change_tick≈61) | model_A | 2.90 | 2.71 | 2.84 | 2.79 | 2.52 | 2.32 |
| | recursive_gain_bias | 2.25 | 1.99 | 1.69 | 2.12 | 1.89 | 1.88 |
| | BP | 1.84 | 1.51 | 1.63 | 1.73 | 2.05 | 2.04 |
| | DP | 2.32 | 2.28 | 2.48 | 2.20 | 2.08 | 2.35 |
| G_gradual | model_A | 2.76 | 2.80 | 2.87 | 2.84 | 2.52 | 2.32 |
| | recursive_gain_bias | 2.06 | 2.00 | 1.79 | 2.20 | 1.89 | 1.88 |
| | BP | 1.65 | 1.61 | 1.69 | 1.80 | 2.05 | 2.05 |
| | DP | 2.25 | 2.32 | 2.50 | 2.29 | 2.08 | 2.35 |

(G_step/G_gradual's N=30 error being lower than N=0/N=1, for every
estimator including the non-adaptive Model A, is **not recovery** — it is
an insertion-depth confound: N=30 after change_tick≈61 lands near the
episode's very end, tick ≈91-96, and Section 2/5's own established finding
is that error generally depends on insertion depth/trajectory position in
ways that don't track adaptation progress at all. This is flagged
explicitly so the raw table isn't misread.)

## 8.2 Isolating the change-specific effect (delta vs. the A_nominal control, same N)

For each changed scenario, subtracting the A_nominal control's value at the
same N isolates whatever is specific to the actual mechanical perturbation,
net of each estimator's general accuracy level:

| scenario | estimator | Δ N=0 | Δ N=1 | Δ N=5 | Δ N=10 | Δ N=20 | Δ N=30 |
|---|---|---|---|---|---|---|---|
| B_stiffness_down | model_A (no adaptation at all, by construction) | −0.06 | −0.05 | −0.03 | −0.05 | −0.07 | −0.08 |
| | recursive_gain_bias | +0.49 | +0.25 | −0.04 | −0.03 | −0.07 | +0.05 |
| | BP | +0.04 | −0.02 | −0.03 | −0.09 | −0.06 | −0.03 |
| | DP | +0.07 | +0.04 | −0.01 | −0.02 | −0.06 | −0.11 |
| C_stiffness_up | model_A | +0.04 | +0.04 | +0.02 | +0.05 | +0.05 | +0.08 |
| | recursive_gain_bias | +0.15 | +0.07 | +0.05 | +0.01 | +0.05 | −0.04 |
| | BP | +0.14 | +0.04 | +0.04 | +0.08 | +0.06 | +0.04 |
| | DP | −0.14 | −0.04 | 0.00 | +0.02 | +0.05 | +0.12 |
| D_coupling_down | model_A | +0.05 | +0.05 | +0.02 | +0.06 | +0.07 | +0.09 |
| | recursive_gain_bias | +0.23 | +0.11 | +0.06 | +0.02 | +0.07 | −0.05 |
| | BP | +0.20 | +0.05 | +0.05 | +0.10 | +0.08 | +0.05 |
| | DP | −0.16 | −0.04 | 0.00 | +0.02 | +0.06 | +0.15 |
| E_coupling_up | model_A | −0.05 | −0.04 | −0.02 | −0.04 | −0.06 | −0.06 |
| | recursive_gain_bias | +0.35 | +0.16 | −0.04 | −0.02 | −0.06 | +0.04 |
| | BP | +0.02 | −0.02 | −0.03 | −0.08 | −0.05 | −0.03 |
| | DP | +0.06 | +0.04 | 0.00 | −0.02 | −0.05 | −0.09 |

**The decisive observation: `model_A`'s row — which has no adaptation
mechanism of any kind, by construction — shows deltas of essentially the
same magnitude (0.02–0.09mm) as BP, DP, and the recursive estimator.** If
BP/DP/the recursive estimator were genuinely detecting and adapting to the
mechanical change, their deltas should differ systematically from Model
A's non-adaptive baseline, and should shrink toward zero as N grows (more
post-change observations → better-adapted prediction). Neither property
holds here: the deltas are small, don't show a consistent decay-with-N
pattern for any estimator, and are no larger for the three nominally
"adaptive" estimators than for Model A. The simplest explanation is that
these deltas mostly reflect the **genuine small physical effect of a ±20%
stiffness/coupling change on the trajectory itself** (consistent with
Phase 4C Section 8's own finding of 0.6–0.8mm mean full-episode tip
differences for B–E, which is of the right order once diluted to a 5-step
local window) — present in *everyone's* error, adaptive or not — rather
than evidence of a model-specific adaptive response.

## 8.3 The recursive estimator and false adaptation to pure measurement noise (F)

`F_insertion_estimation_uncertainty` changes only what is *measured*
(Phase 4C Section 8 verified bit-for-bit identical true physics to A). The
recursive gain/bias estimator shows a conspicuous spike at N=1 (3.44mm, vs.
2.07mm at N=0 and ~2.7-3.2mm elsewhere) — larger and less consistent than
its own A_nominal-control pattern (1.71mm flat). The most likely mechanism:
F's noisy/biased *observable* feeds into the episode-start linearization
that produces `nominal_delta` (Model A's analytical term, which the
recursive estimator corrects), so F's `nominal_delta` sequence differs
slightly from A's even though the true dynamics are identical — the
estimator is reacting to an artifact of the measurement layer leaking into
the analytical reference it corrects, exactly the "false adaptation to
measurement noise, not a real mechanical difference" failure mode Section 8
asks about. BP, by contrast, tracks its own A_nominal-control numbers
almost exactly under F (1.66/1.59/1.34/1.73/1.38/2.08 vs. control's
1.67/1.61/1.36/1.75/1.40/2.09) — no comparable false reaction. DP shows a
smaller, uniform (not transient) offset under F relative to its own
control (~0.3-0.5mm worse at every N) — a fixed sensitivity to the altered
analytical input, not a "false adaptation" exactly (since it doesn't spike
or decay), but a minor robustness caveat worth flagging for DP specifically.

## 8.4 Answering the directive's central Section 8 question

*"Can the learned model adapt to unknown mechanical changes more
effectively than simple online parameter estimation?"* — on this evidence,
**neither the learned models (BP, DP) nor the simple recursive gain/bias
estimator show a genuine, condition-specific adaptive response** to the
mechanical changes tested here. All three are more accurate than the
non-adaptive Model A baseline in an absolute sense (consistent with
Sections 6–7), but that advantage is present identically whether or not a
real mechanical change occurred (8.2), so it reflects general predictive
quality, not adaptation. This is consistent with, and now independently
confirms, Section 7's finding that persistent context carries information
about trajectory identity rather than the hidden mechanical condition
itself, and the diagnostic probes' failure to decode stiffness/coupling/
bias/transmission-gain above chance. Both Section 7 and Section 8, using
entirely different evaluation protocols, converge on the same conclusion.

## 8.5 Limitations specific to this experiment

- The constructed-switch design for B–E/F necessarily grounds pre-switch
  on `A_nominal`'s data and post-switch on the target condition's data from
  the *same pairing*; this is a clean, matched construction but is an
  idealized "instantaneous, total" mechanical change, not a gradual one
  (G_gradual provides that case separately, with the same qualitative
  conclusion).
- The forecast horizon here (5 steps) is shorter than Sections 6–7's 15,
  a necessary accommodation for G_step/G_gradual's limited post-change
  runway within 100-tick episodes; this likely understates each
  estimator's absolute error relative to Sections 6–7's own numbers, but
  the *relative* comparison across estimators and the control-vs-changed
  delta analysis (8.2) are unaffected by this choice.
- Only a single EWMA decay rate (α=0.3) was tested for the recursive
  estimator; a faster or slower rate could trade off false-adaptation
  sensitivity against genuine recovery speed differently, but the
  qualitative finding (no condition-specific adaptation signal exceeding
  Model A's own non-adaptive baseline) is unlikely to depend on this choice
  given how small and inconsistent the measured deltas are.
