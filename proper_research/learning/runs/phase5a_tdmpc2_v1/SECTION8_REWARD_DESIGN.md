# Phase 5A Section 8 — Reward Design

Code: `phase5a_tdmpc2/envs/reward.py` (`compute_step_reward`,
`RewardConfig`), already wired into `GuidewireTrackingEnv.step()`
(Section 5). Full per-term docstring in the module; this section
documents the design decisions and verifies the terms empirically.

## 8.1 Terms (all bounded except the two one-off terminal bonuses)

| term | formula | bound | purpose |
|---|---|---|---|
| `tracking_axial` | `-tanh(\|axial tip error_mm\| / 5mm)` | [-1, 0] | axial (insertion-direction, X) tracking only |
| `tracking_lateral` | `-tanh(\|lateral tip error_mm\| / 5mm)` | [-1, 0] | lateral (Y,Z bending-plane) tracking only |
| `progress` | `max(0, Δpath_fraction)` | [0, 1] per step | net forward advance along the reference's own parameterization |
| `smoothness` | `-‖(a_t − a_{t−1})/action_scale‖` | unbounded but small by construction | discourage unnecessary control-rate changes |
| `completion` | `+10` once, iff truncated without violation | one-off | success signal independent of the per-step shaping |
| `failure` | `−10` once, iff terminated | one-off | failure signal, never co-occurs with `completion` (mutually exclusive by construction — `terminated`/`truncated` are mutually exclusive, Section 5.4) |

Total = `1.0·tracking_axial + 1.0·tracking_lateral + 2.0·progress + 0.1·smoothness + completion + failure`.

## 8.2 Directive pitfalls, addressed explicitly

- **"Avoid rewarding stationary behaviour on moving targets."** The
  tracking terms alone would reward standing still whenever the
  reference is itself briefly stationary (a real, physically correct
  behavior in that case) but NOT when the reference is moving away,
  since tracking error grows as soon as the agent fails to follow a
  moving reference — the pathology Section 4 found (standing still
  trivially minimizes *displacement-from-start*) does not apply here
  because the cost is tracking error against a reference that itself
  moves, not raw displacement from a fixed point.
- **"Avoid progress rewards that can be exploited through oscillations
  or repeated crossing of the same point."** `progress` is `max(0, Δpath_fraction)`
  — the reference's own monotonic path parameterization, not proximity
  to any single Cartesian point — so crossing the same point twice from
  oscillation does not credit `path_fraction` twice; only genuine net
  advance along the reference's parameterization is ever credited, and
  negative steps are clamped to zero rather than allowed to cancel out
  in a way that could be gamed by oscillating around a local region
  while still banking small net-positive progress noise (confirmed by
  construction, not just intended: `path_fraction_complete` is sourced
  from `FreeSpaceMPCEnv`'s own `control_index / sample_count` counter,
  which only advances with real commanded insertion/tracking progress,
  not proximity).
- **Normalized to physical scales**: tracking uses `tanh(error_mm / 5mm)`
  — 5mm is roughly the same order as Section 9's own established
  short-horizon prediction error scale (Phase 4D Section 9's h1 errors
  were sub-mm to ~2mm), so the reward saturates meaningfully within the
  regime the predictive models already operate in, not at an arbitrary
  scale.
- **Per-term contribution reported** (8.3) rather than only the scalar
  sum, per the directive's explicit request.
- **Primary success metric stays physical**, independent of this reward:
  Section 15's evaluation uses tracking RMSE/completion rate directly,
  never this scalar sum, per the directive's explicit instruction.

## 8.3 Empirical check (40 steps, smooth slowly-varying action, not random jumps)

| term | mean/step | sum over 40 steps |
|---|---|---|
| tracking_axial | -0.467 | -18.67 |
| tracking_lateral | -0.162 | -6.47 |
| progress | 0.005 | 0.19 |
| smoothness | -0.009 | -0.34 |
| completion / failure | 0.0 / 0.0 | 0.0 / 0.0 |

Tracking dominates the total (as intended); smoothness stays small under
a realistically smooth action sequence (it was only large, ~-1.6/step,
under the Section 5 smoke test's literal i.i.d. random actions — an
unrealistic worst case for that term, not a sign the coefficient is
miscalibrated for an actual policy). No term was observed to dominate
pathologically or go to zero/NaN.

## 8.4 Disclosed limitations

- Coefficients (`RewardConfig`'s defaults) are a first bounded pass, not
  tuned against any actual training run yet — Section 12's pilot may
  reveal they need adjusting (e.g. if `progress` is too weak/strong
  relative to tracking once a real policy is optimizing against it,
  rather than a hand-written smooth action).
- `tracking_scale_mm=5.0` and the `0.1` smoothness coefficient are
  reasonable, physically-motivated starting points, not independently
  cross-validated against alternative scales.
