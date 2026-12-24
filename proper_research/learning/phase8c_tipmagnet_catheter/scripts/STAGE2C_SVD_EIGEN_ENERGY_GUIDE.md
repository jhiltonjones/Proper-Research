# Stage 2C investigation guide: SVD / eigenvalues / energy equilibria

This explains `equilibrium_svd_eigen_analysis.py`: what it computes, where
every number in it physically comes from, and how to run and extend it to
plot and investigate the finite-tip-magnet catheter's equilibria yourself.

## 0. Where this file lives, and why it imports from another checkout

This script was written in a **git worktree**
(`.claude/worktrees/svd-eigen-energy-explorer/`), kept isolated so it can
never collide with files another concurrent Claude Code session is
actively editing in the main checkout
(`/Users/jackhilton-jones/Proper-Research`). That other session is doing
the actual Stage 2C model-building and training work (reference model,
dataset generation, surrogate training) and its files
(`reference_model.py`, `instrument_spec.py`, `common.py`, etc.) are
**uncommitted, in-progress work**, not yet part of git history.

Because this script only *reads* that model (it never edits it), and the
whole point is to investigate the **live, current** physics model rather
than a frozen snapshot, `equilibrium_svd_eigen_analysis.py` inserts the
main checkout's path onto `sys.path` at the top of the file:

```python
_ORIGINAL_REPO_ROOT = Path("/Users/jackhilton-jones/Proper-Research")
sys.path.insert(0, str(_ORIGINAL_REPO_ROOT))
```

So: run it from anywhere (the worktree or the main checkout) with plain
`python3 equilibrium_svd_eigen_analysis.py` — no `PYTHONPATH` juggling
needed. If/when the other session's work is committed and this script is
moved into the main checkout alongside it, delete that `sys.path` block;
the package-qualified imports below it will resolve on their own.

## 1. Where "the path" comes from — the full data flow

Everything in this analysis starts from a single 4-vector actuation input

```
a = [p_forward, p_lateral, alpha, L]
```

and ends at a reconstructed beam shape (the "path") plus three tip
points. The chain, in order, with the exact function and file for each
step:

| Step | What happens | Function | File |
|---|---|---|---|
| 1 | `a` -> external-magnet source position `r_src` and dipole orientation `m_src` | `a_to_p7` | `phase8_freespace_surrogate/scripts/common.py` |
| 2 | Solve for the equilibrium strain field `u*` that minimises total energy (elastic + tip-magnet, given that source) | `solve_equilibrium` | `phase8c_tipmagnet_catheter/scripts/reference_model.py` |
| 3 | Reconstruct the discrete beam centreline (node positions) from `u*` by the Cosserat integration recurrence — **this is literally "the path"** | `integrate_pq_single` | `phase8c_tipmagnet_catheter/scripts/reference_model.py` |
| 4 | Rigidly extend the shaft's last node/orientation to the magnet centre and the physically-measured tip | `tip_magnet_pose` | `phase8c_tipmagnet_catheter/scripts/reference_model.py` |

So a "path" (`p_nodes` in this script's output, `res.p_nodes` from
`solve_equilibrium`) is **not** measured or simulated independently of
`a` — it is the direct geometric consequence of whichever strain field
`u*` happens to minimise energy for that `a` and that external-magnet
pose. Different `a` -> different `r_src`/`m_src` -> different `u*` ->
different path. This is why the sweep configurations in this script are
specified as points in `a`-space, not as paths directly.

### 1a. Where `a`'s bounds come from

```
p_forward, p_lateral  <-  r in [180, 250] mm,  phi in [-5, +5] deg   (r,phi -> p_forward=r cos(phi), p_lateral=r sin(phi))
alpha                 <-  [-110, +110] deg      (dipole/magnet orientation angle about e_normal)
L                     <-  [25, 85] mm            (exposed flexible shaft length)
```

`R_MIN_M`/`R_MAX_M`/`L_MIN_M`/`L_MAX_M` are defined once, in
`common.py`, and re-imported here rather than re-typed — this script
does not redefine the domain independently. `PHI_MIN_DEG`/`MAX` and
`ALPHA_MIN_DEG`/`MAX` are the same bounds used throughout the Stage 2C
dataset generation and pilot scripts, reproduced as module constants
here (not imported from `pilot.py`, so this file has no runtime
dependency on that script's internal state).

Note `L` here means the **flexible shaft length only** — the rigid
magnet (3mm) and the zero-length rigid attachment are *always* fully
exposed in addition to `L` (see `instrument_spec.py`'s
`total_exposed_length_m`). This matters when comparing path lengths
across configurations.

### 1b. Why every path lies in one plane

All the beam paths this script plots are confined to the base frame's
XY plane (z held fixed). This is **not a simplification in the
plotting** — it is how the frame itself is built (`planar_frame` in
`common.py`): `e_normal = +Z`, `e_lateral = +Y`, and the actuation input
has no out-of-plane component. It is the direct explanation for the
striking fact (see Section 3) that the actuation Jacobian always has a
numerically-zero third singular value.

## 2. What "equilibrium" and "energy" mean here

The reference model's energy has exactly two terms (`total_energy` /
`energy_from_u_a` in `reference_model.py`):

```
E(u, a) = W_elastic(u)                 -- 0.5 * sum_i  u_i^T diag(GJ,EI,EI) u_i * ds   (quadratic, constant stiffness)
        + W_tip_magnet(u, a)           -- -m_tip_world(u) . B(magnet_centre(u), r_src(a), m_src(a))
```

`W_elastic` uses a **constant** stiffness `K = diag(GJ, EI, EI)` because,
unlike Stage 2B's composite tip/nitinol-wire instrument, this catheter's
shaft is uniform and nonmagnetic along its whole length — there is no
two-material blend to represent. `GJ`/`EI` come from `instrument_spec.py`'s
`ShaftSpec` (placeholder polymer properties, explicitly provisional — see
that file's own docstring).

`W_tip_magnet` is the interaction energy between the catheter's own rigid
tip magnet (fixed moment, fixed to the shaft's own solved tip
orientation — **not an independent degree of freedom**) and the external
steering magnet's dipole field, evaluated at the magnet's centre (not at
the shaft's last node — see `tip_magnet_pose`).

"Equilibrium" (`u*`) is the strain field that makes `dE/du = 0` — found
by `solve_equilibrium` via `torch.optim.LBFGS` minimising `E` directly
(not solving the stationarity condition by root-finding). Two numerical
details worth knowing before trusting a result:

- The raw problem is badly conditioned (energy ~1e-4, gradient ~1e-7), so
  the solver actually optimises over `z = u/30.0` with objective
  `E/1e-8` — the **same** nondimensionalisation convention this project's
  existing scipy solver already uses (`BeamModelConfig.u_scale`/
  `energy_scale`). Without it, LBFGS silently reports convergence while
  not actually moving from the warm start.
- `res.converged` is `grad_norm < 1e-6` (in the *physical*, not scaled,
  gradient) — always check it; this script does, and marks a config
  `converged=False` if the solve failed rather than silently returning a
  stale point.

## 3. The Jacobian, its SVD, and what the numbers mean

`J(a) = d(measured_tip)/da`, a 3x4 matrix, computed via the implicit
function theorem through the equilibrium condition:

```
du*/da = -H_uu^{-1} H_ua                          (H_uu = d^2E/du^2, H_ua = d^2E/du da, both at u*)
d(tip)/da = (d tip/du) @ (du*/da) + (d tip/da)|u   (chain rule; the second term only exists because L
                                                     also appears directly in the reconstruction, not
                                                     only through u*)
```

`implicit_tip_jacobian_a` solves the `H_uu x = rhs` linear system via
Hessian-vector products (double backward) + conjugate gradient, **not**
by forming the full dense Hessian — that was tried first and measured to
scale O(n_dof^2) (1.9s at N=20 -> 38s at N=80 per sample), too slow for
labelling thousands of dataset points. This analysis script does form the
**full dense Hessian** separately (`dense_hessian_uu`), on purpose —
interactive investigation of ~12 configurations only needs it a handful
of times, where the O(n_dof^2) cost is a non-issue, and the full matrix
is exactly what eigenvalue analysis (Section 4) needs.

`np.linalg.svd(J)` gives `U, S, Vt`:

- **`S` (singular values)** — the magnitude of tip-position response
  along each principal *combined* input direction. The largest singular
  value is the "most powerful" direction you can push `a` in to move the
  tip; the smallest is the least controllable/most redundant.
- **`Vt`** rows — which combination of `(p_forward, p_lateral, alpha, L)`
  produces each of those responses.
- **`U`** columns — which combination of `(x, y, z)` tip motion results.

**Observed, consistently, across every configuration tested:** the third
singular value is numerically zero (`~1e-15`-`1e-20`, i.e. floating-point
noise). This is the direct SVD-level signature of Section 1b: because
every equilibrium lies in one plane, tip motion is confined to that
plane too, so `J` has **rank <= 2** in its 3-row output space, structurally,
not as a numerical coincidence. If you extend this model to an
out-of-plane actuation domain later, expect that third singular value to
become genuinely nonzero and worth watching.

## 4. The two different "eigenvalues," and why they are kept separate

This script computes eigenvalues of three different matrices, because
they answer three different questions. Conflating them is the most
likely way to misread this script's output:

1. **`eig_H_uu` = eigenvalues of `H_uu` (`n_dof x n_dof`, symmetric).**
   This is the equilibrium's own local **stability/stiffness spectrum**.
   `u*` is a genuine local energy minimum only if **every** eigenvalue is
   positive; `min_eig_H_uu` is the stability margin (how close to a
   saddle/bifurcation the solve landed), directly analogous to the
   `lambda_min` vs `LAMBDA_AMBIGUOUS_BAND` branch-ambiguity check used
   elsewhere in this project for the (different) composite instrument.
   `condition_number_H_uu = max/min` tells you how numerically stiff the
   equilibrium is to perturb in different directions — large values mean
   some strain modes are *much* easier to excite than others.
2. **`eig_JJt` / `eig_JtJ` = eigenvalues of `J J^T` (3x3) / `J^T J`
   (4x4).** These are the **manipulability** matrices: their eigenvalues
   are exactly the squared singular values of `J` (padded with zeros
   where `J` is rank-deficient — see Section 3). This is the same
   information as `S` above, just in eigenvalue/quadratic-form, rather
   than singular-value, form — provided separately because the user
   explicitly asked for both singular values and eigenvalues, and because
   eigenvectors of `J^T J` (not computed by `np.linalg.svd` directly
   without also asking for `Vt`) are sometimes the more natural object to
   reason about for *input*-space sensitivity directions specifically.

`is_stable_minimum` in the JSON is computed **only** from (1), with a
threshold `STABILITY_TOL = 1e-8` chosen because it sits comfortably below
every `min_eig_H_uu` measured during this script's own test sweep
(`~1.5e-7` to `~2.1e-6`) while still being well above float64 noise
accumulated through the HVP/CG chain. Re-examine this threshold if you
sweep into genuinely different regions of the domain (e.g. very short
`L`) where the margin may be smaller.

## 5. The energy-equilibrium visualisation

`energy_scan_along_eigvec` perturbs `u*` along one eigenvector of
`H_uu` by an amplitude `t in [-0.5, 0.5]` (in the same strain units as
`u` itself) and re-evaluates `E` at each point, **without re-solving for
equilibrium** — this is a literal 1-D slice through the energy landscape
around the point the solver found, not a new equilibrium search. It is
the direct, visual check that the sign of an eigenvalue in Section 4(1)
actually corresponds to a true local minimum (a parabola opening upward)
rather than merely trusting the number. `main()` runs this for both the
softest and stiffest eigendirection, at both `worst_combo` (the most
demanding pilot configuration) and `short_L` (a mild one).

## 6. Running it / extending it

```bash
cd /Users/jackhilton-jones/Proper-Research   # or this worktree -- sys.path handles it either way
python3 proper_research/learning/phase8c_tipmagnet_catheter/scripts/equilibrium_svd_eigen_analysis.py
```

Outputs land in
`proper_research/learning/runs/phase8c_tipmagnet_catheter/svd_eigen_analysis/`:

- `named_configs_analysis.json` — every number this guide describes, per
  configuration (including `u_flat` and `p_nodes`, so you can re-derive
  anything, or warm-start a further solve, without re-running the sweep).
- `singular_values.png`, `hessian_spectrum.png`, `energy_per_config.png`,
  `beam_paths.png` — the four summary plots across all 12 named
  configurations.
- `energy_scan_{worst_combo,short_L}_{soft,stiff}.png` — the four 1-D
  energy-landscape slices from Section 5.

**To investigate your own configuration(s):** call
`analyze_configuration(name, a, frame=..., p0=..., q0=..., m_body=...,
m0_fixed=..., n_nodes=...)` directly (see `sweep_named_configs` for how
`frame`/`p0`/`q0`/`m0_fixed` are built once and reused) — it returns one
`ConfigAnalysis` with everything in this guide for that single point. For
a 1-D sweep with continuation (warm-starting each solve from the
previous one, so you stay on one equilibrium branch), use
`sweep_L_at_fixed(r_m, alpha_deg, phi_deg, n_points)` as a template for
sweeping any other single input the same way.

**Resolution:** this script defaults to `N_NODES_DEFAULT = 20`
(discretisation nodes), not the `N=40` the rest of Stage 2C settled on
for production dataset labelling (see the Stage 2C progress reports for
the mesh-convergence study behind that choice) — `N=20` keeps a ~12-point
sweep plus 12 full dense Hessians to well under a minute, appropriate for
interactive use. Pass `n_nodes=40` (or higher) to any function here to
cross-check a specific configuration at higher resolution; expect
roughly quadratic cost growth in the dense-Hessian/eigenvalue step as you
do.
