# Phase 5D Section 5 — Explicit objective wiring and critic contract check

Code: `phase5d_structured_prediction/models/explicit_objective.py`,
`phase5d_structured_prediction/scripts/section5_critic_contract_check.py`
Data: `runs/phase5d_structured_prediction/section5_critic_contract_check.json`

## 5.1 Explicit objective, wired directly from predicted quantities

`rollout_structured_cost()` calls `compute_step_reward` — the SAME function object the real
environment and the original TD-MPC2 training use (`phase5b_constrained_tdmpc2/envs/
reward.py`), never reimplemented — feeding it the structured predictor's own fed-back tip
prediction, the real propagated insertion (`propagate_state7_sequence`, the exact delay
bookkeeping reused from the constraint checker), and the real action/previous-action pair.
**No learned reward head exists anywhere in the structured branch.** The running
`episode_mean_tracking_error_mm` state is carried explicitly into and through the rollout
(summed/counted, matching the real env's own `tracking_err_sum`/`tracking_err_count`
convention, confirmed in the Phase 5C audit's Section 4). `terminated`/`truncated` are held
`False` for every intermediate stage within a candidate's horizon (the real env does the same
for every non-final, non-terminating tick) — completion/failure bonus terms are never
speculatively credited before the candidate has actually reached them.

**No learned terminal value**: `rollout_structured_cost` sums exactly `H` discounted per-step
rewards and stops; `terminal_value_included: False` is returned explicitly alongside the
return, so downstream code cannot silently forget this limitation. The resulting finite-
horizon myopia (nothing beyond tick H is credited) is the same limitation flagged, not hidden,
in every table that uses this function (§6, §7).

## 5.2 Critic evaluation contract, verified before use (directive's explicit requirement)

Directly confirmed from `tdmpc2_trainer.py`'s TD-target (`td_target = reward +
gamma*(1-done)*Q_target(z', a'~target.pi(z'))`): **`Q(s,a)` represents "take `a` once, then
follow the trained actor policy forever after"** — not "repeat `a` forever." This is exactly
the distinction the directive warns about, and this phase's own prior work (the Phase 5C
audit's Section 5) got it wrong: it compared `Q(s,zero)` against a REAL **ten-zero-actions**
rollout. A correction has been appended to
`runs/phase5c_tdmpc2_v2_audit/SECTION5_CANDIDATE_RANKING_MATCHED.md` (dated 2026-12-21),
quoting the original claim before correcting it, per this project's established append-only
audit convention.

**Re-check, done correctly** (10 fresh decision points, same checkpoint/task): mean absolute
error between `Q(s,zero)` and a real zero-once-then-actor-continuation rollout = **5.20
reward-units**, versus **4.98** for the original, wrong zero-forever comparison — the fix does
not rescue the critic; if anything the gap is slightly larger under the correct contract. This
strengthens, not overturns, the original qualitative verdict (the critic's terminal value is
not currently reliable) while correcting the methodology that produced it.

**Consequence for this phase**: no part of Phase 5D's structured planner uses this (or any)
learned critic as a terminal value (§5.1). Where the frozen TD-MPC2 controller is compared
against in §7 as a whole-controller baseline, its own internal planning still uses its own
critic exactly as trained — this phase does not re-score it with a different contract, only
reports (here) that its value estimates should not be read as more accurate than this check
found them to be.

## Reproduction

```
PYTHONPATH=. python3 proper_research/learning/phase5d_structured_prediction/scripts/section5_critic_contract_check.py
```

## Task status

Task #200 complete. Proceeding to §6 (matched candidate-ranking experiment, horizons 5 & 15).
