# Phase 4C Section 3 — Repairing the held-out reference cache bug

## Ground truth: rectangle A vs B identities

Established directly from each plan's own `.npz` (not from any prior document):

| reference | plan directory | sample count | insertion range (m) |
|---|---|---|---|
| **A** (`DEFAULT_PLAN_DIR`) | `rectangle_10x15mm_skipglobal_basecorrected_2026-11-03` | **213** | — |
| **B** (held-out) | `rectangle_13x19p5mm_3sided_from_L0_35mm_insmax70mm_2026-11-24` | **280** | 0.035–0.0564 (35.0–56.4mm) |

Phase 4B's `SECTION9_STRATIFIED_AND_RECTANGLE_B.json` had this **backwards** (it said A was 280 and B was 213) — corrected via an additive `_phase4c_section3_correction` key in that file, leaving the original (wrong) text in place as historical record, per the standing "never overwrite, only append" rule. The underlying *bug finding itself* (not the sample-count labels) was correct.

## The bug

`FreeSpaceMPCEnv.__init__` (`proper_research/learning/phase3a_sim/env.py`) called:

```python
self.schedule = build_jacobian_schedule(self.plan_dir, DEFAULT_SCHEDULE_CACHE)
```

passing the same hardcoded `DEFAULT_SCHEDULE_CACHE` path regardless of `plan_dir`. `replay_common.build_schedule()` (shared study infrastructure, not touched here) blindly trusts any file at the given cache path — `if cache_path and os.path.exists(cache_path): return np.load(cache_path)` — with no check that the cached array was ever built for the plan currently being loaded. Pointing `plan_dir` at reference B therefore returned reference A's cached (213,3,7) schedule, which the downstream controller then validated against B's 280-sample reference and rejected with an opaque shape-mismatch `ValueError`. Worse: if two references ever happened to share a sample count, this would have **silently** returned the wrong schedule with no error at all.

## The fix

Added (additively, nothing existing removed) to `phase3a_sim/analytical_predictor.py`:

- `_reference_content_hash()` — hashes the reference's own numeric arrays (robust to the plan directory being renamed/moved).
- `_calibration_provenance_tag()` — a cheap (no plant-bundle rebuild) git-commit + calibration-file-hash tag, to catch "the calibration code changed since this cache was built" without paying the ~90–150s rebuild cost on every cache-hit check.
- `build_jacobian_schedule_verified(plan_dir, cache_dir=...)` — computes a plan-specific cache path from the reference's content hash, and **rejects an on-disk cache outright — even one with the exactly-expected shape — unless its stored reference hash, sample count, insertion range, Jacobian dimensions, and calibration tag all match**, per the directive's explicit "reject incompatible caches even when two schedules happen to have identical dimensions." Writes to a new directory (`runs/phase4c_extended_dynamics_v1/schedule_cache/`), never to `DEFAULT_SCHEDULE_CACHE` or any other existing cache file.

`env.py`'s `__init__` now branches: `plan_dir == DEFAULT_PLAN_DIR` keeps the **exact original behavior and cache file**, unconditionally — this is the production-adjacent default path used by every existing Phase 3A/3F/4A/4B caller, and it is untouched. Any *other* `plan_dir` now uses `build_jacobian_schedule_verified()` instead.

Nothing in `proper_research/controllers/` (production MPC) or `proper_research/studies/mpc_ablations/replay_common.py` (shared study infrastructure) was modified, per Section 1's explicit constraint. Every existing cache file is preserved untouched.

## Verification

```
default plan_dir  : 213 samples, schedule (213, 3, 7), 2.1s   [unchanged behavior/cache]
rectangle B (cold): 280 samples, schedule (280, 3, 7), 132.7s [fresh build, no crash]
rectangle B (warm): 280 samples, schedule (280, 3, 7), 1.9s   [verified cache reuse]
```

Rectangle B is now technically usable (it was not, in Phase 4B). Its own held-out generalization evaluation is deliberately **not** run here — it is deferred to Phase 4C's Sections 9/14, with the new extended-range models, per the directive's own "do not inspect held-out tracking or prediction performance until the final model selection is frozen" instruction in this very section. Running it now, against Phase 4B's old 13–40mm-trained models, would also not be very meaningful: rectangle B's insertion range (35–56mm) is already a genuine out-of-envelope extrapolation test for those models, not the in-envelope interpolation test Phase 4C's own campaign is designed to produce.
