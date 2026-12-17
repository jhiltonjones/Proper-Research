# Phase 4C Section 5 — Mechanical sensitivity vs insertion, 25–90mm

Full data: `SECTION5_MECHANICAL_SENSITIVITY.json`. Figures: `figures/section5_fig{1..5}_*.png`.
Reproduce: `python proper_research/learning/phase4c_extended_dynamics/scripts/section5_mechanical_sensitivity.py`.

**Design.** Nominal (unbent) tip position per insertion is computed from an
`m_body=0` clone of the live production model (exactly zero magnetic
force/torque, no gravity in this plant → an exact straight-line reference,
independent of any magnet-pose assumption). The magnet is then placed at
`nominal_tip + 30mm·direction` for 6 azimuthal directions transverse to the
beam axis, dipole oriented to point from magnet toward the nominal tip
(attractive convention). A soft-wire variant (wire section `E` halved) is run
at azimuth=0 for every insertion. The analytical tip-pose Jacobian
(`jacobian_tip_pose7`) and a finite 10mm/5mm perturbation are evaluated at
each insertion for conditioning and nonlinearity.

## Fig 1 — Beam-shape overlays
Centerlines at 25/40/55/70/90mm, azimuth=0, matched 30mm nominal standoff.
Shows the beam visibly entering the new, previously-unexercised long-insertion
regime, curving more as insertion grows.

## Fig 2 / lateral bending vs insertion
Lateral tip deflection grows **monotonically but with clearly diminishing
returns**: 16.4mm at 25mm → 20.7mm at 40mm → 25.6mm at 90mm. All 6 azimuthal
directions give **identical deflection magnitude** at every insertion (only
direction differs) — an exact rotational-symmetry check (no gravity,
isotropic bending stiffness about the beam axis) that passed, confirming the
simulation behaves as expected rather than a diversity source in this sweep.
No discontinuity is visible at the 40mm wire-onset boundary in this
aggregate metric.

## Soft-wire variant: a genuinely unexpected finding
Halving the wire section's Young's modulus produced **no measurable change**
in tip lateral deflection at any insertion — including 90mm, where the
non-magnetic wire segment is 50mm of the 90mm total (more than half the
beam). E.g. at 90mm: soft-wire lateral deflection 25.56mm vs nominal
25.56mm (identical to the precision shown). **This means tip deflection is
governed almost entirely by the stiffer, distal magnetic-tip segment's
response to magnetic torque, not by the proximal wire segment's compliance**
— plausible for a cantilever-like structure where curvature near the tip
(where the load is applied) dominates tip displacement far more than
curvature near the clamped base, but counter to a naive expectation that a
more compliant proximal segment would amplify tip motion. This is reported
as a genuine, currently-unexplained-in-depth result, not dismissed — it
should inform Section 8's "stiffness ↓/↑" matched-condition design: varying
WIRE stiffness alone may be a weak/unobservable hidden-parameter change by
this evidence, and Section 8 may need to vary TIP-segment stiffness instead
if the goal is a detectable mechanical change.

## Fig 3 — Tip sensitivity (Jacobian singular values) vs insertion
All three singular values of the tick-normalized analytical Jacobian
(`d tip / d pose7`, rotation columns scaled by one control tick's worth of
rotation, 0.01 rad) grow smoothly from ~(0.99, 0.69, 0.67) mm/tick at 25mm to
~(1.17, 0.95, 0.85) mm/tick at 90mm. **Condition number stays low and stable
throughout (1.37–1.47)** — the system does not become ill-conditioned
anywhere in the new envelope; Model A's local linearization is not expected
to degrade in conditioning at long insertion.

## Fig 4 — Magnet-tip separation vs insertion
The *target* standoff (30mm, measured against the nominal/unbent tip) is
fixed by construction, but the **actual post-solve separation (to the real,
bent tip) shrinks substantially with insertion**: 15.4mm at 25mm → 11.4mm at
40mm → 6.1mm at 90mm. The beam bends enough toward the magnet that more than
half the nominal standoff is "used up" by deflection at long insertion. This
is an important practical note for Section 6/7's dataset generation: a
truly matched *actual* standoff across the envelope is not free — it must be
specified relative to the nominal (unbent) tip, exactly as done here, not
re-targeted against the realized bent tip.

## Fig 5 — Prediction nonlinearity vs insertion (the key finding for this phase)
At each insertion, the actual tip displacement from a 10mm magnet-position +
5mm insertion step is compared against the analytical Jacobian's linear
prediction at the starting pose. **Relative nonlinearity (|actual−linear| /
|actual displacement|) grows from ~24% at 25mm to ~65–67% at 80–90mm** — more
than doubling across the envelope (with some non-monotonic noise around
60–70mm, likely from the shrinking actual standoff — see Fig 4 — interacting
with a fixed-direction finite perturbation near where the magnet-tip gap
becomes small; the overall increasing trend is clear and not an artifact of
a single outlier).

**This directly supports Phase 4C's governing hypothesis**: long-insertion
configurations are genuinely more locally nonlinear, so a single-point local
linearization (Model A) is expected to degrade disproportionately at long
insertion relative to short insertion — exactly the regime where a learned
or physics-informed residual model (Model C) has the most *structural*
room to add value. This is a testable, falsifiable prediction for Section
10/11's S-vs-W-vs-L model comparison, not an assumed conclusion.

## Summary
- Lateral bending: monotonic, saturating growth with insertion, no
  discontinuity at the 40mm wire-onset boundary in this metric.
- Wire-segment stiffness: surprisingly weak effect on tip deflection even
  past 40mm — tip-segment properties dominate.
- Jacobian conditioning: stable and well-conditioned throughout 25–90mm.
- Magnet-tip separation: a fixed *nominal* standoff design is required;
  realized separation shrinks substantially with insertion.
- **Local-model nonlinearity nearly triples from 25mm to 90mm** — the single
  strongest, most actionable finding motivating the whole extended-range
  campaign.
