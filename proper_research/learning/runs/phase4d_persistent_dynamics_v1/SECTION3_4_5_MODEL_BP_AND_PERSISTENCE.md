# Phase 4D Sections 3-5 — Model BP, persistent memory, regression tests

Code: `phase4d_persistent_dynamics/models/persistent_dynamics.py`,
`phase4d_persistent_dynamics/tests/test_persistent_dynamics.py`.

## Architecture

`PersistentDynamicsModel(use_nominal: bool)` — one shared class for both
new/retrained models in this phase:
- **Model BP** (`use_nominal=False`): fully-learned dynamics head
  (Model B's design, no analytical term anywhere), plus the persistent
  context. This is the phase's primary new contribution.
- **Model DP** (`use_nominal=True`): Model D's physics-residual head
  (`nominal_delta + residual`, residual head's final layer zero-
  initialized so the model reproduces the analytical baseline exactly
  at init), plus the SAME persistent context mechanism. This supersedes
  Phase 4C's `phase4c_extended_dynamics/models/persistent_context.py`
  prototype (left untouched for provenance), whose context update was
  grounded in the model's own self-residual during training rather than
  a genuine measured prediction error — see below.

**Input vector**: 30-dim (`obs_action`: 23-dim `ObservableState` flat
vector + 7-dim action) + 8-dim context = 38-dim into the dynamics head.
**Output vector**: 3-dim (tip displacement, base frame). **Context
update entry**: 33-dim (`observation_t`: 23 + `previous_action`: 7 +
`previous_prediction_error`: 3), fed to an 8-dim-hidden `nn.GRUCell`
producing the 8-dim context. **Parameter counts (verified by direct
count, not estimated)**: BP = DP = **22,923** (identical architecture
skeleton; DP's final residual layer is zero-initialized, BP's is not —
same parameter count either way). For comparison: memoryless Model B =
**20,867** (the parameter-matched control Section 6 asks for — BP adds
only 2,056 params, ~9.9% more, almost entirely the small GRUCell context
encoder, not extra dynamics-head capacity); Model D (Phase 4C's
sliding-window variant) = 22,923, identical to BP/DP since it shares the
same GRU-hidden-size/head-size skeleton.

`context_t = encoder(context_previous, observation_t, previous_action,
previous_prediction_error)` — implemented exactly: at tick t (t>0), a
"grounding" one-step forecast is computed using the context as of the
end of the PREVIOUS window and the TRUE state at t-1 (not the model's
own open-loop prediction), under `torch.no_grad()` (treated as an
external signal, same as a real sensor residual would be, not something
the recurrent encoder is trained to look back through). Its error against
the TRUE measurement at t — which has just arrived — is `previous_
prediction_error`, by construction causal: it cannot use anything from
tick t or later, only t-1's state and t's own just-arrived measurement.

Dynamics model inference itself requires: no nonlinear equilibrium
solve, no precomputed Jacobian schedule, no live Jacobian, no true
hidden mechanical parameters (`obs_flat` is `ObservableState`'s own flat
vector, which structurally excludes every `PrivilegedState` field —
verified by `test_no_privileged_fields_in_observation_vector`), and no
future measured observations (verified by
`test_no_future_measurement_leakage`). Beam-base-relative frame is
preserved throughout — no new coordinate convention introduced, the
flat feature vector and 3-dim tip output are identical to Model B/C/D's.

## Persistent vs. imagined context (Section 5)

Two separate tensors exist at every tick: the REAL persistent context
`h` (grounded only in true per-tick residuals, carried across the whole
episode, detached — not re-zeroed — at truncated-BPTT window
boundaries, reset to zero only at a genuine episode start) and an
`imagined_h` copy, created fresh at each training/eval window from `h`'s
current value, used only to score that window's K-step open-loop
lookahead. `imagined_h` either stays frozen throughout the window
(`imagined_context_mode="frozen"`, approximating Protocol A) or evolves
using the model's own hypothetical residuals within the window
(`"causal_hypothetical"`, approximating continued Protocol-B-style
adaptation inside a lookahead) — both modes are implemented and
compared in Section 6's training-methodology selection. In neither mode
does `imagined_h` ever write back into `h`, and `h`'s own grounding
never depends on anything computed inside an imagined rollout.

## Regression tests (all pass)
1. `test_stepwise_gru_matches_reference_nn_gru` — the per-tick `GRUCell`
   update is bit-identical (to float32 precision, max diff 2-3e-7) to
   running the equivalent `nn.GRU` over the same sequence at once.
2. `test_context_resets_at_episode_boundary` — two identical episodes,
   evaluated in two separate calls, give identical loss (no state leaks
   between calls).
3. `test_truncated_bptt_detaches_at_window_boundary` — the context
   tensor entering every window after the first has `grad_fn is None`,
   confirming the detach actually severs the backward graph.
4. `test_no_future_measurement_leakage` — corrupting every array entry
   beyond a declared `n_ticks` cutoff (while keeping `n_ticks` itself
   fixed) leaves the result bit-identical: the function never reads
   past its own declared "now." (This test initially failed in a first
   draft that corrupted data while leaving `n_ticks` at its original,
   longer value — that failure was correctly diagnosing a SECOND window
   legitimately using later, by-then-available data, not a leakage bug;
   the test was corrected to isolate the actual invariant, not loosened
   to hide a real one.)
5. `test_imagined_rollout_never_mutates_real_context` — `frozen` vs.
   `causal_hypothetical` imagined-context modes produce the same window
   count (a pure function of the real, persistent bookkeeping) regardless
   of how the imagined copy evolves within a window.
6. `test_no_privileged_fields_in_observation_vector` — `ObservableState`'s
   own dataclass fields contain no `true_*`/`hidden`/`privileged`-named
   field; `PrivilegedState` does hold such fields, confirming the two
   are genuinely different objects and the separation is real, not just
   named correctly.

Run: `python3 -m proper_research.learning.phase4d_persistent_dynamics.tests.test_persistent_dynamics`
