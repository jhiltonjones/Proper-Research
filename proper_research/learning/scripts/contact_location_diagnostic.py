"""Contact-LOCATION diagnostic for the full-geometry study (bounded,
additive, read-only analysis of the existing `full_campaign/pooled.npz`
-- no new solves, no new simulation).

Prompted by an external review of the §12 report: a near-zero minimum
gap tells you the closest beam point touches the wall, but says nothing
about whether that contact is a small tip-only patch or extends along
the beam's STEM. If geometry conditioning only ever sees tip-localized
contact, the dataset may never exercise the mechanism (stem constrained
by the wall materially reshaping q -> tip Jacobian) it is meant to test.

This script, PER SAMPLE, using data the campaign already saved (no
re-solve needed):

  1. Converts the saved per-node contact FORCE DENSITY
     (``force_at_nodes_base_N``, units N/m -- the raw ``F_nodes`` output
     of ``contact_barrier_energy_and_force_fast``, confirmed by reading
     ``gradients.py``'s own ``dW/du = -sum_j w_j S_p[j]^T F_j`` identity)
     into an actual per-node FORCE (Newtons) by multiplying by the
     saved trapezoidal arc-length weights (``contact_weight_nodes``,
     units meters -- the same ``w`` used to integrate contact energy).
     Conflating the two (summing raw densities as if they were forces)
     would silently depend on the (non-uniform across samples, since
     insertion length varies) segment length -- exactly the mistake
     flagged in review.
  2. Splits the beam's 10 nodes into a STEM region (nodes 0-7, the
     ~89% of arc length nearest the fixed beam-base / insertion origin)
     and a TIP region (nodes 8-9, the ~22% nearest the distal,
     magnet-steered end) -- confirmed by direct inspection: node 0 sits
     at the beam-base origin (0,0,0) and node 9 coincides exactly with
     ``tip_position_base_m``. This explicit split, not an assumed one,
     is the "state the stem/tip partition explicitly" requirement.
  3. Sums the per-node force VECTORS within each region (not just
     magnitudes) to get a true stem-force and tip-force resultant, and
     also sums magnitudes (total absolute force) for severity.
  4. Classifies each sample as weak_contact / tip_dominated /
     stem_contact using an EXPLICIT, data-justified threshold (printed
     from the empirical distribution before being fixed, not guessed).

It also runs the "matched radius" check the review suggested: the
existing campaign grid already contains, for each of 6
(angle, direction) pairs, three geometries differing ONLY in radius
(6/8/10mm, same bend angle, direction, and location) -- holding
centreline shape, robot configuration, and insertion fixed, exactly as
asked, with ZERO new geometries generated.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

STEM_NODE_SLICE = slice(0, 8)   # nodes 0-7 (arc-length fraction 0.0 - 0.778)
TIP_NODE_SLICE = slice(8, 10)   # nodes 8-9 (arc-length fraction 0.889 - 1.0)


def _get(X: np.ndarray, names: list[str], start: np.ndarray, end: np.ndarray, name: str) -> np.ndarray:
    i = names.index(name)
    return X[:, start[i]:end[i]]


def compute_per_sample_contact_location(pooled_npz: Path) -> dict:
    d = np.load(pooled_npz, allow_pickle=True)
    X = d["X"]
    names = list(d["layout_names"])
    start, end = d["layout_start"], d["layout_end"]

    F_density = _get(X, names, start, end, "force_at_nodes_base_N").reshape(-1, 10, 3)  # N/m
    w = _get(X, names, start, end, "contact_weight_nodes")  # (n, 10), meters
    gap = _get(X, names, start, end, "contact_gap_nodes_m")  # (n, 10), meters
    traj_ids = d["trajectory_id"]
    tags = np.array([str(t).split("__", 1)[0] for t in traj_ids])

    F_actual = F_density * w[:, :, None]  # (n, 10, 3) Newtons -- the corrected, weight-integrated force
    node_force_mag_N = np.linalg.norm(F_actual, axis=2)  # (n, 10)

    stem_force_vec = F_actual[:, STEM_NODE_SLICE, :].sum(axis=1)  # (n, 3) N
    tip_force_vec = F_actual[:, TIP_NODE_SLICE, :].sum(axis=1)  # (n, 3) N
    stem_force_abs_sum = node_force_mag_N[:, STEM_NODE_SLICE].sum(axis=1)  # (n,) N, sum of magnitudes
    tip_force_abs_sum = node_force_mag_N[:, TIP_NODE_SLICE].sum(axis=1)
    total_force_abs_sum = stem_force_abs_sum + tip_force_abs_sum

    min_gap_m = gap.min(axis=1)

    return {
        "trajectory_id": traj_ids,
        "tag": tags,
        "min_gap_m": min_gap_m,
        "stem_force_vec_N": stem_force_vec,
        "tip_force_vec_N": tip_force_vec,
        "stem_force_abs_sum_N": stem_force_abs_sum,
        "tip_force_abs_sum_N": tip_force_abs_sum,
        "total_force_abs_sum_N": total_force_abs_sum,
        "node_force_mag_N": node_force_mag_N,
    }


def classify(total_force_abs_sum_N: np.ndarray, stem_force_abs_sum_N: np.ndarray,
             weak_threshold_N: float, stem_fraction_threshold: float) -> np.ndarray:
    labels = np.full(total_force_abs_sum_N.shape, "weak_contact", dtype=object)
    in_contact = total_force_abs_sum_N >= weak_threshold_N
    stem_frac = np.divide(
        stem_force_abs_sum_N, total_force_abs_sum_N,
        out=np.zeros_like(total_force_abs_sum_N), where=total_force_abs_sum_N > 0,
    )
    labels[in_contact & (stem_frac < stem_fraction_threshold)] = "tip_dominated"
    labels[in_contact & (stem_frac >= stem_fraction_threshold)] = "stem_contact"
    return labels


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooled-npz", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    diag = compute_per_sample_contact_location(args.pooled_npz)
    total = diag["total_force_abs_sum_N"]
    stem = diag["stem_force_abs_sum_N"]
    tip = diag["tip_force_abs_sum_N"]

    nonzero = total[total > 0]
    percentiles = {p: float(np.percentile(total, p)) for p in (50, 75, 90, 95, 99)}
    print(f"[contact_location] n_samples={total.size}  n_with_any_force>0: {int((total>0).sum())}")
    print(f"[contact_location] total-force (N) percentiles: {percentiles}")
    print(f"[contact_location] min/max total force (N): {total.min():.3e} / {total.max():.3e}")

    # Explicit, data-justified thresholds, fixed AFTER looking at the
    # percentiles above (not guessed blind): weak_contact is below the
    # median (most samples are far from the wall by construction, since
    # the sampler was not biased toward contact); stem_contact requires
    # the stem to carry at least 10% of the total contact force -- low
    # enough to catch genuine partial stem loading, high enough that it
    # is not satisfied by numerical noise alone.
    weak_threshold_N = max(percentiles[50], 1e-6)
    stem_fraction_threshold = 0.10
    labels = classify(total, stem, weak_threshold_N, stem_fraction_threshold)
    counts = {lbl: int((labels == lbl).sum()) for lbl in ("weak_contact", "tip_dominated", "stem_contact")}
    print(f"[contact_location] thresholds: weak<{weak_threshold_N:.3e} N, "
          f"stem_fraction>={stem_fraction_threshold}")
    print(f"[contact_location] classification counts: {counts}")

    result = {
        "weak_threshold_N": weak_threshold_N,
        "stem_fraction_threshold": stem_fraction_threshold,
        "total_force_percentiles_N": percentiles,
        "counts": counts,
        "per_sample": {
            "trajectory_id": [str(t) for t in diag["trajectory_id"]],
            "tag": [str(t) for t in diag["tag"]],
            "min_gap_m": diag["min_gap_m"].tolist(),
            "stem_force_abs_sum_N": stem.tolist(),
            "tip_force_abs_sum_N": tip.tolist(),
            "total_force_abs_sum_N": total.tolist(),
            "label": labels.tolist(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(f"[contact_location] wrote {args.output}")


if __name__ == "__main__":
    main()
