# Phase 4C Section 16 — Figures index

All in `figures/`. Figures 1-5 (Section 5, mechanical sensitivity) + 6-12
(this section) = 12 total, plus one animation.

1. `section5_fig1_beam_shapes.png` — beam shape vs insertion
2. `section5_fig2_lateral_bending_vs_insertion.png`
3. `section5_fig3_tip_sensitivity_vs_insertion.png`
4. `section5_fig4_magnet_tip_separation_vs_insertion.png`
5. `section5_fig5_nonlinearity_vs_insertion.png`
6. `section16_fig6_dataset_coverage.png` — full dataset's insertion-band coverage, 25-90mm
7. `section16_fig7_diversity_comparison.png` — physical-response (dipole-orientation) diversity, old vs new dataset (Section 7)
8. `section16_fig8_matched_conditions.png` — genuine observed tip-position differences, Section 8's B-E conditions
9. `section16_fig9_swl_coverage.png` — model_C error vs horizon, datasets S/W/L vs Model A, short/long partitions (Section 10/11's central result)
10. `section16_fig10_adaptive_memory.png` — error-vs-horizon, D15/D30 (sliding window) vs DP (persistent context), long partition (Section 12)
11. `section16_fig11_protocol_ab_rmse.png` — Protocol B RMSE @ h15, Model A vs model_B/C/D30 (Sections 13/14)
12. `section16_fig12_compute_cost.png` — per-tick compute cost, physics solve vs analytical vs learned models, log scale (Section 15)

`section16_animation_trajectory.gif` — one held-out long-insertion test
episode (episode_id 98), tip lateral (x,y) path over time: true vs
model_B(L)'s own rollout vs Model A's nominal-physics rollout, animated
tick by tick.

Script: `section16_figures.py` (reads only already-computed JSON/pickle
outputs — no new simulation or training).
