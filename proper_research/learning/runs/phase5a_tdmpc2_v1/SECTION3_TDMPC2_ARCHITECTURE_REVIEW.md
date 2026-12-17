# Phase 5A Section 3 — TD-MPC2 architecture review

Read via two web-fetch passes: the TD-MPC2 paper (Hansen, Su, Wang,
arXiv:2310.16828v2, ICLR 2024, sections 1-4 verbatim, rest from a
model-extracted summary of the remainder — flagged `[S]` below where
relied on), the original TD-MPC paper (Hansen, Wang, Su, arXiv:2203.04955,
ICML 2022, same verbatim/summary split), and the official reference
implementation at `github.com/nicklashansen/tdmpc2` (`tdmpc2.py`,
`common/world_model.py`, `config.yaml` fetched and read directly — not
summarized).

## 3.1 License and dependencies (verified from the repo directly)

**MIT License** (`LICENSE`, copyright Nicklas Hansen 2023). The README
notes the repo depends on third-party code under its own licenses
(MuJoCo, dm_control, etc.) — none of those are relevant here since we
reuse our own existing nonlinear beam simulator, not their environments.
No `requirements.txt`; dependencies are pinned in `docker/environment.yaml`:
Python 3.11, PyTorch 2.7.1, gymnasium 0.29.1, hydra-core 1.3.2,
tensordict/torchrl, mujoco/dm_control (irrelevant to us), numpy 1.24.4,
wandb. **We do not need to match these exact pins** — only `gymnasium`'s
API conventions matter for Section 5's environment; our own PyTorch/numpy
versions (already in use throughout Phase 4) are compatible in spirit
(same ecosystem, no exotic dependency like `mujoco` is needed for a
free-space magnetic beam).

## 3.2 The six components (official repo, `common/world_model.py`, confirmed from source)

| component | official implementation | our adaptation |
|---|---|---|
| Encoder `z = h(obs)` | MLP(s), 2 layers, `enc_dim=256`, outputs `latent_dim=512`, Linear→LayerNorm→Mish, final layer passed through **SimNorm** (split into groups of `simnorm_dim=8`, softmax per group) | Same structure, drastically smaller (our observation is ~20-30 scalars, not pixels/multi-embodiment state; latent_dim on the order of 32-64, not 512) |
| Latent dynamics `z' = d(z,a)` | MLP, 2×512 hidden, Mish, output passed through SimNorm again | Same structure, smaller hidden width; **we add the two-step arm delay explicitly to the transition representation** (directive Section 9) — not present in the original, which assumes an instantaneous-actuation MDP |
| Reward predictor `r̂ = R(z,a)` | MLP, 2×512 hidden, outputs **101-bin discrete/two-hot distribution** over `[vmin,vmax]=[-10,10]`, trained by cross-entropy, not MSE | Keep discrete/two-hot regression (confirmed genuinely more stable per TD-MPC2's own stated motivation) but with task-appropriate bin range for our physically-scaled reward (Section 8), not [-10,10] |
| Critic/terminal value `Q_i(z,a)` | **Ensemble of 5** MLPs, 2×512 hidden, dropout=0.01, same 101-bin discrete output; TD target uses the min of **2 randomly-subsampled** members (REDQ-style); target network is a **Polyak/EMA average, τ=0.01** | Keep the ensemble-of-N + random-subset-min pattern (cheap, well-validated robustness trick) with N possibly smaller (3) given our much smaller action/state space; keep EMA target, same τ as a starting point |
| Policy prior `â = p(z)` | MLP, 2×512 hidden, outputs mean+log_std (`log_std∈[-10,2]`), tanh-squashed, trained to maximize `α·Q(z,p(z)) - β·H(p(·\|z))` (`entropy_coef=1e-4`) over model rollouts, gradients only to `p` | Same objective and squashing; this IS the piece that lets the planner seed good candidates without needing to randomly discover them (directive Section 13's "use the policy prior to propose promising actions") |
| **Physical decoder `predicted_tip = decoder(z)`** | **does not exist in official TD-MPC2** — it is decoder-free by design (the paper's own stated reason: avoids needing to model full observation reconstruction, which is expensive/unnecessary for control) | **This is Phase 5A's own explicit, intentional extension** (directive Section 9), added purely for inspectability of predicted physical tip motion during planning — trained with its own supervised loss against the true tip position, not part of standard TD-MPC2, and must never be described as such |

## 3.3 Loss function (confirmed `[V]` from the paper's Eq. 3, coefficients from `config.yaml`)

```
L = sum_t lambda^t [ consistency_coef * ||z'_t - sg(h(s'_t))||^2
                    + reward_coef   * CE(r_hat_t, r_t)
                    + value_coef    * CE(q_hat_t, td_target_t)
                    + termination_coef * CE(term_hat_t, term_t) ]   (episodic tasks only)
```
Official coefficients: `consistency_coef=20, reward_coef=0.1, value_coef=0.1,
termination_coef=1, rho(lambda)=0.5`. The consistency target is the
**online encoder under stop-gradient** (not a separate target encoder —
this is a deliberate TD-MPC2 change from the original TD-MPC, which used
a target encoder for consistency). TD target:
`r_t + gamma * Qbar(z'_t, p(z'_t))`, `Qbar` = EMA target critic, using
the random-2-of-5 minimum. **We adopt this loss structure and these
starting coefficients**, scaled for our physical reward's units
(Section 8), and add our own physical-decoder supervised term (not in
the original sum above) with its own coefficient, tuned so it neither
dominates nor is negligible next to the four TD-MPC2 terms.

## 3.4 Planning (MPPI, confirmed `[V]`/`[S]` from paper + `config.yaml`)

Official defaults: `horizon=3` (!), `iterations=6`, `num_samples=512`,
`num_elites=64`, `num_pi_trajs=24` (fraction of the 512 seeded directly
from the policy prior, rest from the Gaussian sampler), `temperature=0.5`,
`min_std=0.05, max_std=2`. Procedure: maintain a time-indexed diagonal
Gaussian `(mu,sigma)` over the H-step action sequence; each iteration,
sample `num_samples` sequences (some from `p`, rest from `N(mu,sigma)`),
score each by `sum_h gamma^h r_hat_h + gamma^H Q(z_H, a_H)` (finite-horizon
predicted reward + bootstrapped terminal value), keep the top `num_elites`,
re-fit `(mu,sigma)` as an exponentially-weighted average of the elites
(`weight ∝ exp(temperature·(value−max))`), warm-start the next replan by
shifting the solution one step. Execute only the first action, then
replan from the next real observation (receding horizon, exactly the
directive's Section 13 requirement). **We adopt MPPI with this same
elite-reweighting structure**; `horizon=3` is notably short even for the
original's continuous-control tasks — we will tune this against our own
control period (100ms/10Hz, 70ms solver deadline, Section 2D/11) rather
than copying 3 verbatim, and will keep an explicit, independent
analytical-delay-propagation + geometric-feasibility check on top of the
learned score (directive's explicit requirement — "do not treat
neural-network predictions as independent verification of geometric
feasibility").

## 3.5 Replay, batching, update ratio

Full-trajectory replay buffer (`buffer_size=1_000_000`), training samples
fixed-length sequences (not single transitions) for the multi-step
consistency loss; uniform sampling (TD-MPC2 explicitly dropped TD-MPC's
original prioritized replay); update-to-data ratio 1; `batch_size=256`
single-task, `lr=3e-4` (`enc_lr_scale=0.3` for the encoder specifically),
`grad_clip_norm=20`. **We adopt sequence-based replay and a 1:1
update-to-data ratio** as a starting point (directive Section 10's
"sequence-based replay and multi-step latent rollouts"); buffer size and
batch size will be far smaller, matched to our bounded ~10k-50k
transition campaign (Section 12), not the official 1M-buffer/10M-step
scale.

## 3.6 What TD-MPC2 changed from the original TD-MPC (confirmed `[V]` from the intro + summarized appendix)

LayerNorm+Mish throughout (vs. the original's unspecified/simpler MLPs);
SimNorm latent normalization (new); a 5-member dropout-regularized Q
ensemble with random-subset-min (vs. the original's smaller/undocumented
ensemble — the fetched text showed inconsistent Q1/Q2 vs. single-Q
descriptions, flagged `[S]`, not fully resolved here); a stochastic
max-entropy policy prior (vs. TD-MPC's deterministic DDPG/SAC-style
policy); discrete/two-hot log-space regression for reward and value (vs.
presumably plain MSE); dropped prioritized replay for uniform sampling;
a single hyperparameter set that scales across 104 tasks/4 domains
instead of per-task tuning. The original TD-MPC used `horizon=5`,
`N=512+5%-from-policy`, top-64 elites, 6-12 iterations depending on task,
and a target *encoder* for the consistency loss (not stop-gradient on the
online encoder).

## 3.7 Scale (confirmed `[V]` from Table 1)

Official model sizes: 1M/5M/19M/48M/317M parameters; the 5M single-task
model is the relevant comparison point for us, and is still **far larger**
than anything in Phase 4 (BP/DP's own param counts are in the low
thousands — see Section 11's benchmark). **Phase 5A's implementation will
be much smaller than even the 5M baseline** — our observation/action
space is a few dozen scalars, not raw pixels or multi-embodiment state, so
`latent_dim=512`/`mlp_dim=512` would be wasteful; actual sizing is
decided in Section 9 once the observation/action spaces (Sections 6-7)
are fixed.

## 3.8 Deviations this phase will introduce, stated explicitly up front

1. **Physical prediction decoder** (3.2) — not in standard TD-MPC2.
2. **Independent analytical-delay + geometric-feasibility check layered
   on top of planning** (3.4) — standard TD-MPC2 has no such check; ours
   is required by the directive and is a genuine deviation from "pure"
   latent-space planning.
3. **No multi-task embedding / task-conditioning network** — TD-MPC2's
   `task_dim=96` embedding exists for its 80-task multi-embodiment
   setting; Phase 5A is single-task (one physical system), so task
   conditioning, where used at all (e.g. desired-trajectory conditioning
   for the policy/value, per directive Section 9's "separate physical
   dynamics from task conditioning"), will be a much smaller, bespoke
   mechanism, not TD-MPC2's multi-task embedding table.
4. **Far smaller scale throughout** (3.7) — latent dim, MLP width, replay
   buffer, batch size, and total training steps all reduced by 1-3 orders
   of magnitude from the official defaults, appropriate to a bounded
   pilot on one physical system rather than a multi-domain benchmark.
5. **Horizon and planner iteration counts will be re-tuned against our
   own 100ms/70ms control-period budget** (3.4, Section 2D/11), not
   copied from the official `horizon=3`/`iterations=6` defaults verbatim.

Any later section that builds a component differently from what is
described above must say so explicitly, per the directive's instruction
not to describe a custom implementation as standard TD-MPC2 if components
are omitted or changed.
