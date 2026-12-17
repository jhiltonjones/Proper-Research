# Phase 4C Section 4 — Validating the 25–90mm insertion envelope

Full numeric data: `SECTION4_ENVELOPE_VALIDATION.json`. Reproduce with
`python proper_research/learning/phase4c_extended_dynamics/scripts/section4_envelope_validation.py`.

## 1. Geometry: does extending insertion grow the magnetic material?

`effective_lengths(L_ins, L_tip_full=0.04, L_tip_min=0.01)` (`proper_research/simulation/magnetic_beam/kinematics.py:447`):

```
tip_len  = min(L_ins, 0.04)        # magnetic tip, CAPPED at 40mm
wire_len = max(L_ins - 0.04, 0.0)  # non-magnetic shaft, zero until L_ins>40mm
```

**For all of Phase 4A/4B's envelope (insertion ≤ 40mm), `wire_len` was exactly
zero** — the entire inserted beam was magnetic-tip material, and the
non-magnetic "wire" segment was never exercised. Phase 4C's 25–90mm
envelope is the first campaign to push past 40mm: `tip_len` **freezes at
exactly 40mm** rather than continuing to grow (confirmed by direct sweep —
`wire_segment_onset_mm = 41.0` at 1mm sweep resolution, i.e. onset is at
40mm as designed). This confirms the model does **not** accidentally
increase magnetic material volume merely because insertion increased — the
cap is explicit and already present in the production geometry code. Instead,
insertion beyond 40mm reveals an increasing length of passive, non-magnetic
shaft, consistent with a real instrument whose magnetic coating covers only
its distal ~40mm.

## 2. Bimaterial stiffness discontinuity (newly exercised territory)

`build_stiffness_profile()` (`model_factory_optimized.py`) assigns a genuine
step discontinuity in bending/torsional stiffness at arclength `s = wire_len`:

| section | r (m) | E (Pa) | EI (N·m²) | GJ (N·m²) |
|---|---|---|---|---|
| wire | 2.0e-4 | 5.0e7 | 6.28e-8 | — |
| tip  | 1.0e-3 | 1.0e6 | 7.85e-7 | — |

**EI_tip / EI_wire = 12.5×** — the magnetic tip material is the *stiffer* of
the two sections, not the more compliant one. Past 40mm insertion, an
increasing fraction of the beam is the 12.5×-more-compliant wire material,
sitting proximal to the stiffer tip. This step was never exercised in any
prior phase's dataset. Section 5's sensitivity study explicitly separates
this effect from pure insertion-length scaling.

## 3. Hardcoded limits

`ActuatorLimits` (production defaults): `insertion_min_m=-0.05`,
`insertion_max_m=0.20`. The requested 25–90mm research envelope sits well
inside this box; no production insertion ceiling is violated. The only
insertion-dependent cap found anywhere in the geometry code is
`L_tip_full=0.04m`, which caps `tip_len`, not `L_ins` itself — there is no
upper bound on `L_ins` in `effective_lengths`.

## 4. Numerical validity across 25–90mm (basic solve sweep)

One nominal-config solve (q=0, insertion-only) per 5mm band edge, 25→90mm
(14 values): **all 14 converged, 0 failures**, 3–6 L-BFGS-B iterations each,
68–127ms per solve (cost grows mildly with insertion, as expected from more
active nodes / larger energy landscape). No silent extrapolation, no solver
divergence anywhere in the envelope.

## 5. Mesh convergence: is N_nodes=10 still adequate at 90mm?

Compared the existing `N_nodes=10` model against an independently
constructed `N_nodes=20` model (same base frame, same `Kinv_fun`, same
`m_body`, same lumen/contact config — copied directly off the live production
model instance, nothing in production code modified) at low/moderate/high
insertion (25/55/90mm) × straight and bent-off-axis magnet configs (6 cases):

| L_ins | config | tip disagreement (mm) | N10 time (ms) | N20 time (ms) | cost ratio |
|---|---|---|---|---|---|
| 25mm | straight | 0.0003 | 62 | 177 | 2.9× |
| 25mm | bent | 0.0005 | 61 | 176 | 2.9× |
| 55mm | straight | 0.0025 | 123 | 295 | 2.4× |
| 55mm | bent | 0.0045 | 122 | 324 | 2.7× |
| 90mm | straight | 0.0027 | 122 | 308 | 2.5× |
| 90mm | bent | **0.0056** | 128 | 338 | 2.7× |

Worst-case disagreement across the entire envelope is **0.0056mm (5.6µm)** —
three orders of magnitude below the mm-scale errors this whole research
program measures prediction/adaptation accuracy in. **The existing 10-node
discretization remains adequate through 90mm**; doubling node count costs
~2.5–2.9× the solve time for no practically useful accuracy gain. No mesh
refinement is warranted for Section 6's dataset generation.

## Conclusion

The physical model is valid and numerically well-defined across the full
25–90mm research envelope: no hardcoded ceiling is violated, the solver
converges everywhere tested, and the fixed 10-node discretization resolves
the (newly-exercised, past 40mm) bimaterial stiffness step adequately. The
one qualitatively new regime — a 12.5×-stiffness-ratio step moving along the
beam as insertion grows past 40mm — is real, intentional (caps magnetic
material at a fixed 40mm tip), and is exactly the kind of mechanical
variability Section 5 is designed to characterize before any larger dataset
is generated.
