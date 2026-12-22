# Section 10 — rotation-isolation experiment

Script: `phase6_response_learning/scripts/section10_rotation_isolation.py`
Data: `runs/phase6_response_learning/section10_rotation_isolation.json`

This is the preferred next experiment per direct correction, run in place of immediately
widening every dimension of the existing dataset. It isolates three distinct, separately
testable failure modes rather than treating "insufficient coverage" as a single
undifferentiated explanation.

## Method

Insertion held fixed (47.5mm, same regime as the rest of Phase 6). **6 fixed magnet positions**
reused directly from existing, already-justified Section 3 base configurations (position is not
invented here) — 5 "familiar" (used for training) and 1 held out entirely for a transfer test.
At each position, the dipole orientation **only** is varied: 20 controlled, valid rotations
(random axis, magnitude uniform in 2–20°, composed via `scipy.spatial.transform.Rotation` onto
the position's own reference orientation — never perturbing unit-vector components directly,
so the fixed 500 A·m² dipole magnitude is preserved automatically), plus 1 unrotated reference
solve per position. 126 new nonlinear solves total (6 × 21), 20.5s wall time.

**Base configuration 37 was deliberately excluded from the 6 chosen positions.**
`SECTION8_OUTLIER_INVESTIGATION.md` already confirmed this specific configuration sits adjacent
to a genuine equilibrium bifurcation under joint-space perturbation; a first pass of this
experiment that included it found the same phenomenon recurring under pure rotation alone
(displacement up to 58.7mm at that position vs. 1.6–6.9mm mean at every other position) — a
different, already-documented phenomenon that would confound this experiment's specific
three-way read rather than inform it, so it was swapped out for a different position and the
experiment rerun.

Same architecture as the rest of Phase 6 (`_MLP`/`Normalizer`, unchanged), trained on
orientation variation at the 5 familiar positions (14 orientations/position + the reference =
75 points), with early stopping on 15 held-out-orientation validation points. Three evaluation
groups, kept separate so each failure mode below is read independently, all scored as full
displacement **vectors** relative to each position's own true reference tip (never cross-unit
sensitivities):

1. **Training-set fit itself** → tests failure to fit rotational response even locally.
2. **Held-out orientation, familiar position** (15 points) → tests failure to interpolate
   between orientations.
3. **Held-out position entirely** (21 points, all orientations) → tests failure to transfer
   that response between magnet positions.

## Results (3 seeds)

| Group | Vector displacement error (mm) | Direction cosine |
|---|---|---|
| Training fit | 0.12–0.14 | — |
| Interpolation (held-out orientation, familiar position) | 0.23–0.30 | **0.98–0.99** |
| Transfer (held-out position) | 42.7–43.9 | **−0.08 to −0.11** |

## Interpretation — the three failure modes, cleanly separated

- **Failure to fit rotational response locally: ruled out for this restricted problem.**
  Training error is small (0.12–0.14mm) given the natural displacement scale at these positions
  (1.6–6.9mm mean). The architecture and training procedure can represent this relationship
  once position is fixed.
- **Failure to interpolate between orientations at a familiar position: ruled out.**
  Direction cosine 0.98–0.99 on held-out orientations is close to the Jacobian's own
  near-exact local performance (Section 5) — the model generalizes smoothly across orientation
  change when it already knows the position.
- **Failure to transfer response between magnet positions: confirmed, and severe.** Vector
  error jumps roughly 150x from the interpolation group to the transfer group, and direction
  cosine goes from near-perfect positive correlation to slightly negative (anti-correlated) —
  not merely "larger error" but a qualitatively different, uninformative prediction at an unseen
  position.

This cleanly isolates the bottleneck specifically to **position coverage**, not orientation
coverage, not architecture capacity, and not interpolation ability — a sharper and more
specific conclusion than Section 5/7's earlier, less separable "insufficient configuration
coverage" hypothesis.

## Whether this justifies the controlled learning-curve experiment

Per the directive's own conditional ("if this succeeds, expand the number of base
configurations in a controlled learning curve... that would actually test whether coverage is
the limiting factor"): the local-fit and interpolation parts of this experiment succeeded
cleanly, and the one clear failure (transfer) is specific to position, which is exactly what a
position-coverage learning curve is designed to test directly — rather than merely asserting
sparsity is the cause. This justifies proceeding to Section 11 / task #222.

## Task status

Done (#221). Proceeding to #222: controlled learning curve (number of base configurations vs.
a fixed held-out evaluation set) to test whether coverage is actually the limiting factor,
rather than merely asserting it.
