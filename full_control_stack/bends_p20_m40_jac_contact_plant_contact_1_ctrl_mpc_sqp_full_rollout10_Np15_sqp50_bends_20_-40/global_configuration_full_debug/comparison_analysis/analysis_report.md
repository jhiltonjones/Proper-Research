# Global configuration optimisation analysis

## What is being compared

- Inverse path nodes: **113**
- Global path nodes: **113**
- Global mode: **refine_complete**
- Dense validation samples: **112**
- Position tolerance: **0.5000 mm**
- Tangent tolerance: **80.0000 deg**
- The primary before/after smoothness comparison is **global seed -> global optimized** on the same node grid.

## Main result: geometric path quality

- Peak scaled first-derivative norm: `100.201` -> `100.201`  (**+0.00% lower-is-better improvement**).
- Peak scaled second-derivative norm: `73395.4` -> `73395.4`  (**+0.00% lower-is-better improvement**).
- Weighted first+second smoothing objective: `48.8143` -> `48.8143`  (**+0.00% improvement**).
- Scaled configuration path length: `2.69331` -> `2.69331`.

For time parameterisation, the second-derivative reduction is particularly important because `q_ddot = q''(s) s_dot^2 + q'(s) s_ddot`. A smoother geometric path can therefore permit a less restrictive speed profile, but this report does **not** claim a traversal-time improvement until the same time parameteriser is run on both paths.

## Tracking preservation

- Inverse max position error: **0.0113 mm**
- Global max position error: **0.0113 mm**
- Inverse max tangent error: **26.7814 deg**
- Global max tangent error: **26.7814 deg**
- Global node error-based feasible fraction: **100.00%**

Tracking error does not need to decrease for the global layer to be beneficial. Its purpose is to improve the configuration path while keeping the task inside the hard position/tangent tolerances.

## Global-solver status

- Optimizer success: **False**
- Globally feasible: **True**
- Dense validation feasible: **True**
- Termination: `hard_constraints_and_dense_validation_satisfied`
- Reported normalized hard-constraint violation: `3.5930813879758716e-11`

## Seed consistency

- Matching inverse/global-seed coordinates: **113 / 113** global nodes
- Maximum scaled seed-vs-inverse mismatch on matching coordinates: **0.000**

A near-zero mismatch confirms that the plotted 'before' path is the inverse path actually consumed by the global layer. In recovery/refinement cases with added nodes, not every global coordinate necessarily has an exact inverse counterpart.

## Head-exclusion warning

The saved inverse output includes source-magnet/lumen exclusion distances and margins. The global output does not contain an equivalent authoritative constraint field. This analysis therefore reconstructs a polyline from saved desired positions and computes an **approximate output-only** global magnet-to-centreline distance.
- Exclusion radius from inverse output: **120.000 mm**
- Inverse saved minimum margin: **-0.000 mm**
- Approximate global minimum margin: **-0.000 mm**
- Reconstruction self-check on inverse distances, max absolute error: **0.000 mm**

Treat the approximate global margin as a screening diagnostic only. If exclusion must remain a hard physical constraint after smoothing, the authoritative solution is to enforce/re-evaluate that constraint inside the global layer using the original lumen geometry.

## Dense between-node validation

- Samples: **112**
- Maximum normalized task score: **0.33545** (<= 1 is within both tolerances)
- Dense feasible fraction: **100.00%**
- Minimum position margin: **0.4854 mm**
- Minimum tangent margin: **53.1643 deg**

## Files

- `summary_metrics.csv`: headline before/after metrics and percentage changes.
- `per_coordinate_metrics.csv`: q1..q6 and insertion step/derivative metrics.
- `analysis_metrics.json`: full machine-readable results.
- `configuration_before_after.png`: direct seed/global configuration comparison.
- `smoothness_before_after.png`: first/second derivative and adjacent-step comparison.
- `tracking_constraints.png`: position/tangent errors plus head-exclusion diagnostic.
- `tip_path_comparison.png`: desired, inverse achieved, and global achieved tip paths.
- `global_change_from_seed.png`: where the global optimiser moved each configuration coordinate.
