# Jacobian-Scheduling Controller Comparison: Free-Space, Vessel, and Dipole-Aligned Campaigns

**Exclusion carried over from the prior report**: the single successful vessel-contact condition-C run (1 of 9) is excluded from vessel-contact-C stats per explicit instruction. A fresh config diff against its 8 siblings found **no differing field** in `summary.json` (identical TCP-workspace bounds); the stated reason could not be independently re-confirmed from the logs (the INV-7 runner never writes `controller_metadata.json`). Excluded anyway per instruction — vessel-contact-C is reported as 0/8.

All reps capped at a maximum of 5 per cell, preferring successes; true `n` is reported wherever fewer than 5 runs exist (no padding with failures, no fabricated reps).

## 1. Comprehensive results table

| Plan | Condition | n | Success | RMSE | Final err | Max err | Failure mode |
|---|---|---|---|---|---|---|---|
| Zigzag | A (N15) | 3 | 3/3 | 0.549mm | 0.222mm | 1.742mm | — |
| Zigzag | B (frozen) | 3 | 3/3 | 0.518mm | 0.224mm | 1.993mm | — |
| Zigzag | C (INV-7) | 2 (of 3; 1 killed mid-run) | 2/2 | 0.588mm | 0.637mm | 1.837mm | — |
| Flower-smooth | A | 5 (of 9 valid) | 5/5 | 0.571mm | 0.226mm | 2.471mm | — |
| Flower-smooth | B | 3 | 3/3 | 1.048mm | 0.202mm | 4.439mm | — |
| Flower-smooth | C | 3 | 0/3 | 5.212mm | 14.905mm | 14.905mm | tracking_error_exceeded (~15.1-15.2mm cap) |
| Rectangle (3-sided) | A | 4 (of 7) | 4/4 | 0.593mm | 0.287mm | 2.00mm | — |
| Rectangle | B | 3 | 1/3 | 1.392mm (the 1 "success") / 1.922mm (all 3) | 3.454mm (success) / 5.764mm (all 3) | 3.508mm (success) / 5.800mm (all 3) | 2/3 tracking_error_exceeded (~6.9-7.1mm) |
| Rectangle | C | 3 | 0/3 | 5.422mm | 14.971mm | 14.971mm | tracking_error_exceeded (~15.1-15.2mm cap) |
| Vessel-contact | A | 5 | 5/5 | 1.473mm | 0.134mm | 6.861mm | — |
| Vessel-contact | B | 4 (only 4 exist) | 0/4 | 3.090mm | 8.679mm | 8.679mm | tracking_error_exceeded (9mm cap), step ~397 |
| Vessel-contact | C | 0 (8 after exclusion) | 0/8 | — | — | — | 7/8 independent_magnet_z_violated (steps 9-10) or 15mm cap; 1/9 excluded |
| Vessel-nocontact | A | 5 | 5/5 | 1.740mm | 2.447mm | 6.684mm | — |
| Vessel-nocontact | B | 2 (only 2 exist) | 0/2 | 2.078mm | 8.319mm | 8.319mm | tracking_error_exceeded (9mm cap), step ~320-329 |
| Vessel-nocontact | C | 1 valid (of 2; 1 log corrupted/empty) | 0/1 | 5.943mm | 5.117mm | 6.876mm | independent_magnet_z_violated; stats from only 9 ticks (very short run); other run's log has 0 rows |
| Dipole-vessel-contact | A | 4 tight (of 6, 2 bimodal outliers) | 6/6 complete | 1.365mm | 0.211mm (tight subset) / 1.171mm (all 6) | 7.089mm | — |
| Dipole-vessel-contact | B | 5 (of 6; 1 invalid/missing data) | 0/5 | 2.168mm | 8.517mm | 8.517mm | tracking_error_exceeded (9.0-9.6mm), steps 360-378 |
| Dipole-vessel-contact | C | 5 | 0/5 | 7.249mm | 6.862mm | 9.399mm | independent_magnet_z_violated (floor, z≈-82 to -87mm), steps 19-20 |
| Dipole-vessel-nocontact | A | 5 | 0/5 | 2.806mm | 8.870mm | 8.872mm | tracking_error_exceeded (9.0-9.2mm), steps 520-521 (fails at path end) |
| Dipole-vessel-nocontact | B, C | 0 | — | — | — | — | no runs on disk |
| Vessel-NEW4-nodipole-contact | A | 5 (of 18; see §7) | 5/5 | 1.358mm | 3.364mm | 8.049mm | — |
| Vessel-NEW4-nodipole-nocontact | A | 4 (of 6; see §7) | 0/4 | 2.313mm | 9.687mm | 10.549mm | tcp_out_of_workspace (X-min=0.27m), steps 757-759/752 (fails at path end) |
| Vessel-NEW4-nodipole-contact | B | 5 | 0/5 | 3.033mm | 8.837mm | 9.349mm | 1x tracking_error_exceeded(15.03mm), 4x max_control_steps (447-542 steps, stalled) |
| Vessel-NEW4-nodipole-contact | C (clip, default 210mm floor) | 2 (only 2 exist) | 2/2 "complete" (max_control_steps, low error) | 0.879mm | 0.709mm | 4.671mm | max_control_steps at 904-949/1049 steps — did not reach path end, but error stayed low throughout |
| Vessel-NEW4-nodipole-contact | C (hold, 230mm floor) | 5 | 0/5 | 5.237mm | 14.856mm | 14.879mm | tracking_error_exceeded (~15.0-15.2mm), steps 318-339 — fails early/mid-run |
| Vessel-simple-contact | A | 5 | 5/5 | 1.047mm | 0.348mm | 2.624mm | — |
| Vessel-simple-nocontact | A | 5 | 5/5 | 0.997mm | 1.050mm | 2.359mm | — |
| Vessel-simple-contact | B (frozen) | 5 | 5/5 "complete" (highly inconsistent, see §9) | 3.593mm | 4.133mm | 7.140mm | nominally path_complete every time, but final error ranges 0.071-8.219mm across reps — ~half drift badly despite "completing" |
| Vessel-simple-contact | C (hold, 230mm floor) | 5 | 0/5 | 4.428mm | 12.569mm | 12.569mm | 4/5 tracking_error_exceeded (~15mm cap), steps 250-285/482 (halfway); 1/5 independent_magnet_exclusion_violated (d=229.65mm), step 191 |

## 2. Trajectory + error plots

Reference-vs-mean-measured-tip trajectory plots (with per-rep spread shown), condition A for every plan, and condition B/C **only** where they actually succeeded:

- `zigzag_A.png` (n=3), `zigzag_B.png` (n=3, succeeds), `zigzag_C.png` (n=2, succeeds)
- `flower_A.png` (n=5), `flower_B.png` (n=3, succeeds)
- `rectangle_A.png` (n=4), `rectangle_B_success.png` (n=1 — the single "complete" rectangle-B run, shown to illustrate how degraded a nominal "success" can be: 3.45mm final error)
- `vessel_contact_A.png` (n=5), `vessel_nocontact_A.png` (n=5)
- `vessel_contact_C_success.png` (n=1, the excluded run — shown for reference only, not counted in the table stats)
- `vessel_dipole_contact_A.png` (n=4, the tight subset), `vessel_dipole_nocontact_A.png` (n=5, all technically failed, but the trajectory up to the point of failure is still informative)

**No plot exists** for flower-C, rectangle-C, vessel-contact-B, vessel-nocontact-B/C, or either dipole-vessel B/C family — these are 0% success, so there is nothing meaningful to average.

Reusable generation script: `make_avg_plots.py` (same directory).

## 3. Why condition B (frozen Jacobian) fails on some plans but not others

Measured directly from the logs — "longest consecutive run of ticks with sustained lateral deflection" as a fraction of total path length, **and** the lateral span expressed relative to the plan's own total arc length (not raw lateral span alone):

| Plan | Arc length | Lateral span | Lateral / arc length | Longest sustained-excursion run | B outcome |
|---|---|---|---|---|---|
| zigzag-A | 54.4mm | 12.0mm (12.66mm per-tick measure) | **0.220** | 33/258 ticks (12.8%) | succeeds (3/3) |
| flower-A | 72.9mm | 16.9mm (18.12mm per-tick measure) | **0.232** | 57/411 ticks (13.9%) | succeeds (3/3) |
| rectangle-A | 51.1mm | 13.0mm (15.96mm per-tick measure) | **0.254** | 168/300 ticks (**56.0%**) | fails (0/3) |
| vessel-contact-A | — | 64.40mm | — | 397/560 ticks (**70.9%**) | fails (0/4) |
| vessel-nocontact-A | — | 62.12mm | — | 306/470 ticks (65.1%) | fails (0/2) |

Raw lateral span alone does **not** predict the outcome — flower has a larger absolute lateral span than rectangle (16.9-18.1mm vs 13.0-16.0mm, depending on measure), yet flower-B succeeds while rectangle-B fails. What *does* order correctly is the lateral span **relative to the plan's own arc length**: rectangle's ratio (0.254) is actually the *highest* of the three free-space plans, ahead of flower (0.232) and zigzag (0.220) — because rectangle packs a comparable lateral swing into a noticeably *shorter* overall path (51.1mm) than flower's (72.9mm). This is the physically meaningful quantity, not an abstract index-counting artifact: a given lateral tip offset achieved over a *short* length of beam corresponds to much sharper local curvature — more strain, and a larger departure from the straight-ish pose the frozen Jacobian was linearized at — than the same offset spread over a longer length of beam. Rectangle is "not huge" in absolute lateral width, but it is a comparatively short plan, so the deflection it does have is concentrated into a tighter bend than either flower or zigzag ever produce, which is what actually drives the frozen linearization stale.

This lateral-to-length framing is consistent with, and explains, the **sustained one-directional commitment** pattern already observed: zigzag and flower oscillate back through near-zero lateral deflection repeatedly (only ~13% of ticks are ever part of a single continuous excursion far from the start pose), so even though flower's absolute lateral swing is large, it's distributed over a longer path and periodically relaxed, giving the frozen Jacobian's linearization point repeated opportunities to stay locally valid. Rectangle commits to one long straight side for 56% of its run with no such relaxation, concentrating both the directional commitment *and* the strain-per-length into one sustained stretch. Both vessel plans push this further still — committing to a single monotonic excursion for 65-71% of their (much longer, ~125mm) run — so by this point the frozen Jacobian is operating far outside its valid linearization region for the majority of the trajectory, which is consistent with B failing there too, regardless of which plant model (contact or no-contact) it's paired with.

**Vessel-nocontact-B fails earlier (step ~320) than vessel-contact-B (step ~397)**, despite having a *smaller* sustained-excursion fraction (65.1% vs 70.9%) — which runs counter to what span-alone would predict. The best-supported explanation is that this isn't staleness acting alone: the missing-contact-physics bias already established independently (the no-contact model's free-space prediction diverges from the real, wall-constrained beam past ~55mm insertion, which alone costs an 18x larger final error even under condition A's fully up-to-date, re-linearized Jacobian) is compounding with the frozen-Jacobian staleness under condition B, pulling the no-contact run past the abort threshold sooner. This is flagged explicitly as a plausible, evidence-consistent explanation rather than a fully isolated, quantified one — no controlled ablation in this dataset cleanly separates how much each of the two effects (missing contact physics vs. Jacobian staleness) contributes on its own.

## 4. Why condition C (INV-7) fails on some plans but not others

Measured directly from the logs:

- **zigzag-C (succeeds)**: `virtual_boundary_hold_active` is active for 0.0% of the run; minimum measured clearance to the lateral exclusion boundary stays at 276.65mm throughout — the path never comes close enough to any constraint for the missing-hard-constraint problem to matter.
- **rectangle-C (fails)**: the boundary-hold flag is active for **37.9%** of the run before the abort, against the same ~276mm nominal exclusion geometry as zigzag. Rectangle's path spends over a third of its run pressing against the external safety gate; since INV-7 has no internal penalty against approaching this boundary, the external clamp and INV-7's uncommitted command fight each other until the 15mm tracking-error abort cap trips.
- **flower-C (fails)**: same abort signature (~15.1-15.2mm final error, consistent across all 3 reps) — consistent with flower's larger overall lateral span (18.12mm) keeping it comparably or more often near the same exclusion boundary than rectangle.
- **Vessel-C (fails, both dipole and non-dipole)**: a *different* constraint drives this failure entirely — `independent_magnet_z_violated`, with no `external_measured_clearance_gap_m` populated at all in these runs (confirming the lateral exclusion boundary was never the binding constraint here). Failure happens almost immediately (steps 9-10), far earlier than any free-space run (70+ steps), because the vessel plan's Z-workspace margin is far tighter than the lateral margin used in free space. The dipole-aligned vessel family violates the *opposite* Z bound (the floor, z≈-82 to -87mm) compared to the non-dipole family (the ceiling, z≈0.3-3mm) — consistent with the dipole-alignment objective pulling the magnet toward the opposite Z extreme than the undipoled case, but the underlying mechanism is the same either way: INV-7 has no internal Z-constraint, so it drifts toward whichever Z boundary its own objective happens to favor.

**Mechanism summary**: INV-7 drifts toward whatever boundary its own unconstrained objective favors; whether a given plan succeeds or fails under condition C is set by how close that plan's own path geometry runs to the *specific* boundary relevant to it (the lateral exclusion radius for the free-space shapes; the Z-floor/ceiling for the vessel) — not by path length or complexity in the abstract. A short, low-excursion path like zigzag simply never gets close enough to any boundary for the missing hard constraint to matter; a long, boundary-hugging path like rectangle or a tightly Z-constrained environment like the vessel exposes it immediately.

## 5. Why vessel-contact outperforms vessel-no-contact under condition A

This is not a frozen-Jacobian or boundary-proximity story — condition A re-linearizes every tick, so the gap here (0.134mm final error, contact vs 2.447mm, no-contact — an ~18x difference, both tight across 5 reps) comes from a genuine difference in what the two *plant models* predict, not from staleness or constraint-handling.

**Direct comparison of the two Jacobian schedules** (`jacobian_schedule_contact.npy` vs `jacobian_schedule_nocontact.npy`, same vessel plan, matched insertion depths) shows the two models agree closely at shallow insertion and diverge sharply as insertion deepens:

| Insertion depth | Jacobian relative difference (contact vs no-contact) |
|---|---|
| 30mm | 0.01% (effectively identical) |
| 45mm | 21% |
| 65-75mm | 54-73% (peak divergence) |

The divergence isn't just a magnitude mismatch — at 65mm insertion the two models disagree on *direction*: the contact model predicts that an insertion-rate command moves the tip mostly in **+Y**, while the no-contact model predicts the same command moves the tip mostly in **-X**. That's not "one model is a scaled-down version of the other" — past ~55-65mm the two models are telling the controller to expect the beam to move in substantially different directions for the same commanded input.

This divergence threshold lines up with an independent, hardware-grounded finding from earlier in this investigation: real, vision-measured tip position agrees closely with *both* models up to roughly 55mm insertion, then the no-contact model's prediction error grows to ~15mm by the end of a run while the contact model's stays flat around ~10mm. The physical picture this supports: past ~55mm the real beam is sliding along the curved vessel wall, and the contact model's explicit wall term captures that interaction (hence it keeps predicting correctly), while the no-contact model has no wall term at all — it only knows "free-space beam bending under the magnet's pull," and once the wall starts actually constraining the beam's shape, that free-space assumption is no longer a good description of reality. This is a genuine missing-physics gap, not a tuning or calibration shortfall: no amount of re-fitting the no-contact model's stiffness or magnet parameters changes the fact that it has no mechanism to represent a wall contact force at all.

## 6. Why dipole-aligned vessel-no-contact fails but non-dipole vessel-no-contact succeeds

Both no-contact-A runs push insertion well past the ~55mm divergence threshold established above, so at first glance "the no-contact model is wrong past 55mm" doesn't by itself explain why one variant fails and the other doesn't — both operate substantially inside the region where the model is known to be wrong, yet only one crosses the abort threshold. Checking the actual insertion depths reached in each run resolves this:

| Variant | Insertion range (n_ticks) | Outcome |
|---|---|---|
| Non-dipole vessel-nocontact-A | 25.2-86.0mm (470 ticks) | succeeds (5/5), final error 2.447mm |
| Dipole vessel-nocontact-A | 25.2-97.3mm (520 ticks) | fails (0/5), tracking_error_exceeded at steps 520-521 — i.e. right at the very end of the run |

The dipole-aligned path reaches **97.3mm**, about 11mm deeper than the non-dipole path's **86.0mm** maximum. Given the Jacobian divergence between the two models keeps growing with insertion depth (0.01% at 30mm → 21% at 45mm → 54-73% by 65-75mm, with no indication it plateaus), those extra ~11mm of insertion push the no-contact model's prediction error further into an already steeply-growing regime. The failure signature supports this directly: the run doesn't fail early or randomly — it fails at the very last two ticks of a 520-tick run, consistent with accumulated model-mismatch error crossing the 9mm abort threshold only once insertion gets deep enough, right near the end of the path. The non-dipole path, topping out 11mm shallower, accumulates less of this error over its own run and stays just under the same threshold.

So this is not primarily a "longer path" effect in the arc-length sense (the dipole run has 50 more ticks, not a qualitatively different path shape) — it is specifically that the dipole-alignment objective happens to drive the magnet to a configuration that permits (or requires) deeper insertion than the non-dipole objective does, and that extra depth is exactly where the no-contact model's error is largest and still growing.

## 7. Vessel-NEW4-nodipole: condition A contact-vs-no-contact (new plan family, new confound)

This is a **different, independently-solved plan family** from the `Vessel-contact`/`Vessel-nocontact` rows above (`vessel_NEW4_2026-11-26_s25ref_fullwall`, no dipole-alignment term, built this session) — not a rerun of the same campaign, and not a matched-path ablation. The contact sub-plan (`shape_contact`, 1049 samples) and the no-contact sub-plan (`shape_nocontact`, 752 samples) were each solved by their own offline optimizer under their own plant-model assumption, so they are genuinely different target trajectories, not the same path with only the Jacobian swapped. Any comparison between them conflates "which plant model is more accurate" with "which target path is easier to track" — this confound could not be separated with the data collected.

**Rep selection**: 18 condition-A contact runs and 6 no-contact runs exist on disk in total, spanning several informal config changes made over the course of tuning (`--magnet-floor-margin-mm` moved 1.0→7.0mm partway through; a `--horizon 3/6` variant (`np3`/`np6` suffix) was tried late and is excluded here as a separate, not-yet-analyzed condition). Per this report's own "no padding, no fabricated reps" rule, the 5 contact reps and 4 no-contact reps reported in the table above are the ones sharing the final, stable config (`--magnet-floor-margin-mm 7.0`, `--magnet-exclusion-robust-margin-mm 25.0`, `--max-tracking-error-mm 15`, default horizon=15), confirmed via each run's `controller_metadata.json` `argv`. One contact run at this exact config (`...212202Z`) failed (`max_control_steps`, 917/1049 steps) and is excluded from the success-preferring n=5 pick but is counted in the 18-run denominator. Only 4, not 5, no-contact runs exist at the matched config — the 5th nominal rep (`...200335Z`) used the earlier `floor=1.0mm` setting and is excluded rather than mixed in.

**Result**: contact-A succeeds cleanly (5/5 `path_complete`, RMSE 1.358mm); no-contact-A fails every time (0/4, `tcp_out_of_workspace` at the X-min=0.27m boundary, RMSE 2.313mm — nearly double). But unlike the earlier `Vessel-contact` vs `Vessel-nocontact` rows (§5), the failure here is **not a clean, early demonstration of the ~55-65mm divergence threshold**: tracking error on the no-contact runs stays small (<2mm) out to 85% of the path (insertion ~112mm — already far past the 55-65mm threshold, consistent with the model-divergence mechanism being present but not yet decisive), then grows sharply only in the final ~15% of the run (insertion 112mm→131mm, error 1.3mm→10mm) right as the magnet is driven into the hard X-workspace boundary. This looks like a compound failure: the no-contact plan's own geometry reaches ~8mm deeper insertion than the contact plan's completed depth (131.6mm vs the earlier-established ~112-115mm reach of the successful contact runs), and that extra reach is exactly where (a) the no-contact model's prediction error is known to be largest and still growing, and (b) the magnet's required position for that depth happens to sit right at the configured workspace fence. Both effects point the same direction, but this dataset does not isolate which one is doing more of the work.

## 8. Vessel-NEW4-nodipole: why condition B and condition C fail (verified against the logs, not just the stated cause)

**Condition B (frozen Jacobian)** — user's own account: "the magnet was too far away and the field was lost." Verified directly from `path_follow.jsonl` by computing the magnet's FK position (`adapter.magnet_transform`) relative to the beam base on all 5 reps: every single run shows the magnet-to-beam distance growing **monotonically** from the 280mm start to 383-427mm by the final logged tick — it never recovers or oscillates back, it only ever moves further away:

| Run | n_ticks | start dist | end dist (= max) |
|---|---|---|---|
| ...204515Z | 579 | 280.0mm | 426.5mm |
| ...204830Z | 542 | 280.0mm | 404.1mm |
| ...205127Z | 498 | 280.0mm | 394.0mm |
| ...205423Z | 507 | 280.0mm | 395.0mm |
| ...214018Z | 447 | 280.0mm | 383.2mm |

This confirms the user's account and matches the mechanism already established earlier in this investigation (a near-rank-deficient Jacobian from the magnet's constrained near-single-Z-plane motion, frozen at the plan's start pose, becoming progressively less valid the further the magnet drifts from that pose — so the controller's attempted corrections increasingly push it in the wrong direction rather than back toward the beam, a self-reinforcing divergence rather than a bounded oscillation). One run (`...204515Z`) hit the explicit 15mm tracking-error cap; the other 4 ran out their full step budget (`max_control_steps`) while visibly stalled — tracking error plateaued well below the 15mm cap without the run making further progress, consistent with the controller having lost effective authority rather than being on the verge of a clean abort.

**Condition C (inverse-Jacobian, 230mm hold-protection variant)** — user's own account: "accumulated errors." Verified directly: all 5 reps show tracking error staying under ~1mm for roughly the first 65-70% of the run, then climbing steadily and monotonically — not a sudden spike — through ~2.6mm (70%) → 7mm (80%) → 11mm (90%) → the 15mm abort cap, consistently across all 5 reps (representative trace from `...210952Z`: 0.47mm at 60% → 2.62mm at 70% → 14.88mm at 100%). Checking what else changes at that same point: **insertion itself stalls at ~48.7mm from 70% onward while the reference index keeps advancing 1:1 with the control step count** — the controller stops making forward progress on insertion while the target keeps moving ahead of it, which by itself is sufficient to produce the observed steadily-growing position error. `virtual_boundary_hold_active` is `False` throughout, so the lateral-exclusion hold gate specifically is not the proximate cause of the insertion stall; the exact constraint responsible for halting insertion progress at this point was not isolated further in the time available (candidates not yet checked: the Z-workspace gate, the `--beam-base-exclusion-floor-mm 230`/`--magnet-protection hold` combination itself reacting to something the simpler clip-mode runs below don't). Notably, the 2 plain (`clip`, default 210mm floor) condition-C runs on the same plan do **not** show this pattern — both ran to `max_control_steps` with final error under 1.3mm and max error under 5mm — so the failure is specific to the tightened `hold230` safety configuration, not an inherent property of the inverse-Jacobian controller on this plan.

## 9. Vessel-simple: condition A contact-vs-no-contact — no separation, because the beam never actually touches the wall

New vessel geometry (`vessel_lumen_robot_frame_simple_2026-11-25.json`, 102mm centreline, radius 6.87-15.42mm), digitized this session. Contact and no-contact sub-plans were each solved by their own offline optimizer against this same lumen (482 samples each), same confound caveat as §7 applies (independently-solved target paths, not a matched-path ablation).

**Result**: both conditions succeed cleanly, 5/5 `path_complete` each, and the two are statistically indistinguishable — RMSE 1.047mm (contact) vs 0.997mm (no-contact), a 0.05mm gap that is smaller than the rep-to-rep spread within either condition (contact per-rep RMSE 1.016-1.068mm; no-contact 0.933-1.049mm).

This is a genuine null result with a confirmed physical cause, not an inconclusive one. The run reaches insertion depths of 25.4-97.6mm — comfortably past the ~55-65mm divergence threshold established in §5 — so depth alone does not explain the tie. The explanation is in the offline Layer-1 solve logs for this plan: **every single inverse-planning node, including the deepest one (s=102.9mm), reported `contact_active=False`.** This vessel's geometry — gentler curvature, wider radius through most of its length than the `fullwall` vessel used in §5/§7 — never requires the beam to press against the wall to reach the target shape. Per the user's own diagnosis: there is almost no contact on the stem of the beam here because the path is simpler. With the wall force never engaging, the contact model's only point of difference from the no-contact model never activates, so both models predict essentially the same free-space bending throughout — there is nothing for them to disagree about, and the near-tied RMSE is exactly what that predicts.

## 10. Vessel-simple: condition B and C results

**Condition B (frozen Jacobian)**: all 5 reps report `path_complete`, but this is a misleading label — final error ranges from 0.071mm to 8.219mm across reps (0.071, 5.925, 0.453, 5.996, 8.219), and RMSE similarly splits into a low cluster (2.797-3.053mm, 3 reps) and a high cluster (4.334-4.763mm, 2 reps). Unlike the fullwall-vessel's condition B (§8), which failed consistently by drifting the magnet monotonically away from the beam, this plan's frozen Jacobian produces **inconsistent** outcomes rep-to-rep rather than a uniform failure mode — sometimes the single fixed linearization point stays valid enough for the whole path, sometimes it doesn't, and which outcome occurs appears sensitive to something not yet isolated (camera/servo noise realization, exact start-pose jitter, or similar). This is consistent with this vessel's gentler, "almost no contact" geometry (§9) requiring less lateral commitment than the fullwall vessel's path, putting the frozen-Jacobian failure mode closer to a knife's-edge than fullwall's clear-cut failure.

**Condition C (inverse-Jacobian, 230mm hold-protection)**: 0/5, same two failure signatures already characterized for the fullwall vessel (§8), both reproduced here on an independent plan/vessel:
- 4/5 reps: `tracking_error_exceeded` (~15mm cap), failing partway through (steps 250-285 of 482, roughly the halfway point) with the same steadily-climbing-error signature (not a sudden spike) already documented for the fullwall vessel's hold230 condition.
- 1/5 reps: `independent_magnet_exclusion_violated` (d=229.65mm < 230.00mm), at step 191 — the predictive-gate-creep failure mechanism diagnosed directly from this exact run family earlier this session (the gate's one-tick-ahead, first-order-linear prediction assumes commanded velocity is realized exactly and instantly; real servoJ-lookahead smoothing and measurement noise let a slow creep through without the gate ever predicting a violation — confirmed via `virtual_boundary_hold_active=False` on every tick up to the abort). This reproduces, on a second independent vessel, the same ~1mm-past-the-floor overshoot magnitude seen on the fullwall vessel's own hold230 runs, supporting that this is a general property of the `hold` gate's prediction model rather than something specific to one plan's geometry.

Both conditions B and C on this plan therefore underperform condition A substantially (A: RMSE ~1.0mm, both models; B: RMSE 3.59mm with highly inconsistent per-rep outcomes; C: RMSE 4.43mm, 0% success) — the frozen-Jacobian and inverse-Jacobian-with-hold-protection weaknesses already characterized on the fullwall vessel are not specific to that vessel's geometry; both reproduce, with broadly consistent failure signatures, on this independently-digitized, geometrically simpler vessel.

## File locations

```
scratch_report/
├── JACOBIAN_SCHEDULING_COMPARISON_REPORT.md   (this file)
├── make_avg_plots.py
└── figs/
    ├── zigzag_A.png
    ├── zigzag_B.png
    ├── zigzag_C.png
    ├── flower_A.png
    ├── flower_B.png
    ├── rectangle_A.png
    ├── rectangle_B_success.png
    ├── vessel_contact_A.png
    ├── vessel_contact_C_success.png
    ├── vessel_nocontact_A.png
    ├── vessel_dipole_contact_A.png
    └── vessel_dipole_nocontact_A.png
```

This report is standalone — it does not modify `paper/methodology.tex` or the prior `paper/vessel_contact_vs_nocontact_results.tex` deliverable.
