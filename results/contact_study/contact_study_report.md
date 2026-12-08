# Contact study — is contact a disturbance, or is it model?

## Verdict

- **PASS** — V1 — contact changes the sensitivity, not just the output. On radius_x0p4 the row spaces of the two Jacobians differ by up to 88.43 deg, with a median relative gap of 34.30%. A rotated row space means a different set of joint motions reaches the tip under contact. No additive output disturbance can do that.
- **WARN** — V2 — the estimated disturbance (explained but not recovered). 12 cells show d_hat strongly explained by tracking error, but the fitted matrix does not match the measured Jacobian gap. Something input-dependent is driving the residual, and contact is not established as the whole of it. Check whether nominal_reference_positions_m was passed — the planner's own tip error lands in d_hat otherwise.
- **WARN** — V3 — no detectable dose response. The contact-free penalty does not measurably grow with engagement. Either the anatomy sweep did not vary contact enough, or the estimator is coping at these levels.
- **NOTE** — V4 — observer stage not run. No observer stage in this study.


## What this study compared

Four controllers, two Jacobian models, several anatomies. **The plant is contact-enabled in every cell.** Nothing here simulates a beam that does not touch the wall; the Jacobian factor changes only what the controller believes. A result obtained by also disabling contact in the plant would be an artefact, and the runner refuses to produce one.

The anatomy sweep scales the lumen radius with the centreline held fixed, so one planned trajectory stays valid across the whole sweep and engagement is the only thing that varies. Any cell whose centreline changed is marked `confounded` and excluded from the dose response — 0 were set aside.

- anatomies: radius_x1, radius_x0p75, radius_x0p55, radius_x0p4
- controllers: naive_inverse_jacobian, mpc_lti, mpc_ltv_offline, mpc_ltv_sqp_online
- Jacobian models: no_contact, contact
- initial conditions per cell: 1
- dose axis: 1/radius_scale - 1, a KNOB not a measurement — the beam models reported no contact diagnostics, so the dose axis is nominal


## V1 — the two Jacobians, per anatomy

| anatomy | classification | median gap [%] | max gap [%] | largest principal angle [deg] |
|---|---|---|---|---|
| radius_x1 | structural | 0.345 | 75.74 | 10.59 |
| radius_x0p75 | structural | 14.64 | 94.19 | 14.1 |
| radius_x0p55 | structural | 28.02 | 267.2 | 75.62 |
| radius_x0p4 | structural | 34.3 | 121.9 | 88.43 |

Read magnitude and angle together. A large gap with no rotation is a gain error; a rotation is a change in which joint motions reach the tip. Only the second rules out every additive-disturbance model, but neither is something a disturbance estimator can fix.


## V2 — is d_hat the missing model term?

The beam-output MPC estimates `d_hat = p_meas - (p_nom + J_free (z - z_ref))`. If the plant is really `p_nom + J_contact (z - z_ref)`, then algebraically `d_hat = (J_contact - J_free)(z - z_ref)`: not an exogenous signal at all, but a linear function of the controller's own tracking error, with the Jacobian gap as its coefficient matrix. The regression tests exactly that, and the recovery check compares the fitted matrix against the gap measured independently along the same run.

- contact-free MPC cells tested: 12
- median R² of d_hat on tracking error: 0.9689
- median relative error recovering the Jacobian gap: 26.5656


## V3 — dose response

**mpc_lti** — slope 0.01112 (90% bootstrap -0.3591 to 0.2218), R² 0.018 over 4 anatomies. No detectable rise. On this set of anatomies the contact-free model is not measurably penalised more as contact increases — either engagement did not vary enough, or the observer is coping.

**mpc_ltv_offline** — slope -2.475 (90% bootstrap -6.742 to 0.1758), R² 0.754 over 4 anatomies. No detectable rise. On this set of anatomies the contact-free model is not measurably penalised more as contact increases — either engagement did not vary enough, or the observer is coping.

**mpc_ltv_sqp_online** — slope -0.003549 (90% bootstrap -0.05535 to 0.1451), R² 0.009 over 4 anatomies. No detectable rise. On this set of anatomies the contact-free model is not measurably penalised more as contact increases — either engagement did not vary enough, or the observer is coping.

**naive_inverse_jacobian** — slope 3.124 (90% bootstrap -8.022 to 16.02), R² 0.259 over 4 anatomies. No detectable rise. On this set of anatomies the contact-free model is not measurably penalised more as contact increases — either engagement did not vary enough, or the observer is coping.


## The controller ladder

Each rung differs from the one below in exactly one thing. Read accuracy and worst-case solve time together: an accuracy win you cannot compute inside one sample period is not a win.

| anatomy | Jacobian | naive | LTI | LTV offline | SQP online | SQP p95 [ms] |
|---|---|---|---|---|---|---|
| radius_x0p4 | contact | 0.2644 | 0.1862 | 3.345 | 0.1609 | 4.896 |
| radius_x0p4 | no_contact | 3.087 | 0.1586 | 0.1859 | 0.1666 | 12.91 |
| radius_x0p55 | contact | 0.5014 | 0.4619 | 3.753 | 0.336 | 109.3 |
| radius_x0p55 | no_contact | 8.793 | 0.4501 | 0.4746 | 0.3794 | 20.45 |
| radius_x0p75 | contact | 0.6717 | 1.078 | 0.2261 | 0.1482 | 22.08 |
| radius_x0p75 | no_contact | 1.195 | 0.9584 | 0.2162 | 0.1966 | 12.29 |
| radius_x1 | contact | 0.7823 | 0.009211 | 0.009339 | 0.00974 | 1.354 |
| radius_x1 | no_contact | 0.02919 | 0.009555 | 0.009766 | 0.009846 | 0.886 |

Values are rms beam position error mm, averaged over initial conditions.


## V4 — the observer ceiling

No observer stage in this study.


## What would have falsified each claim

- **V1** — the two Jacobians agreeing to a fraction of a percent, with no row-space rotation, on every anatomy.
- **V2** — d_hat poorly explained by the configuration tracking error, or well explained but by a matrix unlike the measured Jacobian gap.
- **V3** — a flat penalty in engagement, with a bootstrap slope interval containing zero.
- **V4** — some filter setting bringing the contact-free controller within 20% of the contact-aware ceiling.


## Figures

- `contact_study_figures.png`
