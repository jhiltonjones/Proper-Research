# Controller comparison — beam-tip tracking

## Verdict

- **NOTE** — Most accurate: mpc_ltv_sqp_online. tip rms 0.0019 mm, worst-case solve 8.55 ms.
- **NOTE** — Cheapest worst case: mpc_lti. worst-case solve 2.47 ms, tip rms 0.0020 mm.
- **WARN** — Online relinearisation changes tip rms by +0.8% for 0.6x the worst-case solve time. If the gain is small, the offline schedule is already a good local model over one sample period and the extra machinery is not earning its deadline risk. The layer-4 one-step prediction check is the cheap way to predict this result before running it.
- **WARN** — naive_inverse_jacobian misses its deadline. 763 solve(s) exceeded the 10.0 ms sample period (worst 935.4 ms). An accuracy win that cannot be computed in time is not a win.
- **WARN** — mpc_ltv_offline misses its deadline. 1 solve(s) exceeded the 10.0 ms sample period (worst 14.9 ms). An accuracy win that cannot be computed in time is not a win.


## Experiment controls

Everything below differs only in the control law. Same reference, same plant, same initial state, same limits, same tolerances, same terminal hold, and the same closed-loop function stepping the plant.

- Reference: `full_control_stack/bends_p20_m40_jac_contact_plant_contact_1_ctrl_mpc_sqp_full_rollout10_Np15_sqp50_bends_20_-40/time_parameterized_configuration_path` — 749 samples, 7.480 s, dt = 10.00 ms.
- Jacobian model: **contact** — a dedicated diagnostic adapter around bundle.models['contact'] - structurally contact-aware
- Plant model: **contact enabled (the plant is never modified)**.
- Prediction horizon (MPC controllers): 15.
- Position tolerance 1.50 mm.


## Results

| controller | tip rms [mm] | tip p95 [mm] | tip max [mm] | joint max [deg] | solve mean [ms] | solve max [ms] | deadline overruns | all solved |
|---|---|---|---|---|---|---|---|---|
| naive_inverse_jacobian | 0.003651 | 0.003924 | 0.04095 | 0.0335 | 233.5 | 935.4 | 763 | yes |
| mpc_lti | 0.002017 | 0.004475 | 0.0108 | 0.03542 | 0.6152 | 2.469 | 0 | yes |
| mpc_ltv_offline | 0.001887 | 0.004165 | 0.0108 | 0.03542 | 0.6613 | 14.94 | 1 | yes |
| mpc_ltv_sqp_online | 0.001871 | 0.004139 | 0.0108 | 0.03538 | 0.7085 | 8.555 | 0 | yes |


## How to read this

- **naive -> LTI** prices preview and constraint handling. If the naive controller is close, the horizon is not buying much on this trajectory.
- **LTI -> LTV offline** prices scheduling the model along the path. A large gap means the Jacobian varies materially over the run.
- **LTV offline -> SQP online** prices relinearising on the measured state. A large gap means the plant leaves the neighbourhood the offline linearisation is valid in — which is exactly what the contact-free Jacobian is designed to provoke.
- Read accuracy and worst-case solve time together, never separately.
