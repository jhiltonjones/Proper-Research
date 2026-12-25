"""Are a few charges on the end faces of the two tip magnets enough, also where the inner magnet slides into the outer ring?

    python3 check_tip_magnets.py [workers]             about 1 minute on 4 workers; DUAL_CATHETER_RING=paper checks the rings of the paper

dual_catheter_analytic.py puts 12 or 24 charges on the inner magnet and 32 or 40 on the outer one. Here the beam is solved again with 192 and 480 of
them, which is exact to 0.01 % of the push as long as no two faces touch, and with one dipole for each magnet instead.

1. The push between the magnets on a common axis.
2. The beam at random poses of the external magnet in strong fields, for every distance between the tips.
3. The closed loops of dual_catheter_multisolution_study.py, if there are any: steps with the tips close to each other.

The first two go to tip_magnets.npz in the study's folder, for the figure of plot_dual_catheter_multisolution.py.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")                              # one thread per worker

import json
import sys
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

import dual_catheter_analytic as an
import dual_catheter_multisolution_mpc as ms
import dual_catheter_multisolution_study as study
import instrument_spec_dual as spec
from dual_catheter_configurations import tip_stiffness
from dual_catheter_head_map import SCENE, to_world

MODEL, SPECS = an.Configuration, (spec.INNER_MAGNET, spec.OUTER_MAGNET)
GAPS_MM = np.array([g for g in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.9, 4.1, 6.0, 10.0) if g > 1e3 * spec.CLOSEST_TIPS_M])
                                                         # L_inner - L_outer: the back end of the inner magnet is this far ahead of that of the outer one
NEAR_MM = 1e3 * an.CLOSE_M


def many(magnet, ring, circles, points) -> an.TipMagnet:
    return replace(magnet, faces=(an.end_faces(ring, circles, points),) * 2)


class Exact(MODEL):
    magnets = many(an.INNER, SPECS[0], 4, 24), many(an.OUTER, SPECS[1], 5, 48)


class Dipoles(MODEL):
    """Each tip magnet is a point dipole for the other one."""

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        at, other = an.INNER.node, an.OUTER.node
        self.loads[2] = an.Load(at, self.centre[at], self.moment[at], self.centre[at] - self.centre[other], self.moment[other], other)


def solve(kind, L_inner, gap_m, r, m, u=None) -> an.Solution | None:
    an.Configuration = kind                                                # what an.solve builds
    try:
        solution = an.solve(L_inner, L_inner - gap_m, r, m, SCENE.p0, SCENE.q0, u, max_iter=100)
    finally:
        an.Configuration = MODEL
    return solution if solution.converged else None


def compare(L_inner, gap_m, r, m, u=None) -> tuple | None:
    """The stiffness ratio with the exact magnets; that of the model, how far the model's tip is off (mm) and its tip stiffness (%); the first two
    also with dipoles. None if the model's shape is not one that the MPC would allow."""
    a = solve(MODEL, L_inner, gap_m, r, m, u)
    if a is None or a.stiffness_ratio < ms.MIN_RATIO:
        return None
    b, c = (solve(kind, L_inner, gap_m, r, m, a.configuration.u) for kind in (Exact, Dipoles))
    if b is None:
        return (np.nan,) * 6
    off = lambda s: 1e3 * np.linalg.norm(s.configuration.tips[0] - b.configuration.tips[0])
    return (b.stiffness_ratio, a.stiffness_ratio, off(a), 100.0 * abs(tip_stiffness(a.configuration) / tip_stiffness(b.configuration) - 1.0),
            *((c.stiffness_ratio, off(c)) if c else (np.nan, np.nan)))


# ---------------------------------------------------------------------------
# The three checks
# ---------------------------------------------------------------------------
def push(magnets, distance_m, close) -> float:
    """Of the outer magnet on the inner one (N), whose centre is this far ahead of it on the same axis."""
    return float(an.Pair(distance_m * an.AXIAL, np.eye(3), np.zeros(3), np.eye(3), close, magnets).F @ an.AXIAL)


def pushes() -> np.ndarray:
    """Prints them for GAPS_MM. Returns more: the gap (mm) and the push (mN) with the exact magnets, in the model and with dipoles."""
    fine = many(an.INNER, SPECS[0], 9, 96), many(an.OUTER, SPECS[1], 9, 96)
    ahead = 1e3 * (0.5 * an.INNER.length_m - 0.5 * an.OUTER.length_m)      # of the centres, for the same L_inner and L_outer
    dipoles = lambda d: float(an.dipole_field(d * an.AXIAL, an.OUTER.moment_body)[1] @ an.INNER.moment_body @ an.AXIAL)
    model = lambda d: push(MODEL.magnets, d, int(1e3 * d - ahead < NEAR_MM))
    print("1. Push on the inner magnet, on a common axis")
    for d in 1e-3 * (GAPS_MM + ahead):
        print(f"   gap {1e3 * d - ahead:5.2f} mm, {1e3 * d:5.2f} mm between the centres: {1e3 * push(fine, d, 0):8.2f} mN; model {1e3 * model(d):8.2f}, "
              f"with 192 and 480 charges {1e3 * push(Exact.magnets, d, 0):8.2f}, two dipoles {1e3 * dipoles(d):8.2f}")
    more = np.arange(max(0.3, 1e3 * spec.CLOSEST_TIPS_M + 0.05), 10.0, 0.05)
    return np.column_stack([more, 1e3 * np.array([(push(Exact.magnets, d, 0), model(d), dipoles(d)) for d in 1e-3 * (more + ahead)])])


def random_pose(seed) -> list[tuple]:
    """The external magnet 60 to 120 mm from the tip, on any side and turned any way."""
    rng = np.random.default_rng(seed)
    place, dipole = (x / np.linalg.norm(x) for x in rng.normal(size=(2, 3)))
    L_inner, rows = rng.uniform(0.06, 0.11), []
    r = to_world(np.array([L_inner, 0.0, 0.0])) + rng.uniform(0.06, 0.12) * place
    for mm in GAPS_MM:
        row = compare(L_inner, 1e-3 * mm, r, SCENE.moment * dipole)
        if row is not None:
            rows.append((mm, *row))
    return rows


def run_close_up(file) -> list[tuple]:
    """Of each run in a file: up to 8 steps with the tips close to each other, and those with 0.9 and 1.5 mm between them."""
    data, rows = json.loads(file.read_text()), []
    for controller, run in data.get("runs", {}).items():
        if "failed" in run:
            continue
        z = np.array(run["z"])
        gap = 1e3 * (z[:, 6] - z[:, 7])
        near = np.flatnonzero((gap < NEAR_MM) & (gap > 1e3 * spec.CLOSEST_TIPS_M))
        if not len(near):
            continue
        for i in sorted({*near[np.linspace(0, len(near) - 1, min(8, len(near))).astype(int)], *(near[np.argmin(np.abs(gap[near] - x))] for x in (0.9, 1.5))}):
            beam = ms.Beam(z[i // 48 * 48], np.array(run["u"][i // 48]))   # one shape in 48 is stored
            for new in z[i // 48 * 48 + 1:i + 1]:
                beam.move(new, i)
            T = ms.magnet(z[i][:6])
            row = compare(z[i, 6], z[i, 6] - z[i, 7], T[0][:3, 3], T[1], beam.u)
            if row is not None:
                rows.append((controller, data["path"], gap[i], *row))
    return rows


def summary(x) -> str:
    """Of rows as from `compare`."""
    unsolved, x = int(np.isnan(x[:, 0]).sum()), x[~np.isnan(x[:, 0])]
    dipoles = x[~np.isnan(x[:, 5]), 5]
    return (f"lowest ratio {x[:, 0].min():.2f}; the model's is off by {np.abs(x[:, 1] - x[:, 0]).max():.3f} at most, its tip by {np.median(x[:, 2]):.3f} mm "
            f"(median) and {x[:, 2].max():.3f} mm (most), its tip stiffness by {x[:, 3].max():.1f} %; with dipoles "
            + (f"the tip by {np.median(dipoles):.3f} and {dipoles.max():.2f} mm" if len(dipoles) else "no stable shape")
            + (f"; {unsolved} not solved" if unsolved else ""))


def main() -> None:
    curves = pushes()
    with get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        rows = np.array([row for some in pool.imap_unordered(random_pose, range(60)) for row in some], float)
        print("2. The beam at 60 random poses, against the exact magnets")
        for mm in GAPS_MM:
            x = rows[rows[:, 0] == mm]
            if len(x):
                print(f"   gap {mm:5.2f} mm ({len(x)}): {summary(x[:, 1:])}")
        np.savez(study.FOLDER / "tip_magnets.npz", push=curves, poses=rows)
        files = sorted((study.FOLDER / "compare").glob("*.json"))
        rows = [row for some in pool.imap_unordered(run_close_up, files) for row in some]
    print(f"3. {len(files)} files of closed loops, steps with less than {NEAR_MM:.0f} mm between the tips")
    for controller in ms.CONTROLLERS:
        x = np.array([row[2:] for row in rows if row[0] == controller], float).reshape(-1, 7)
        print(f"   {controller}: " + (f"{len(x)} steps on {len({row[1] for row in rows if row[0] == controller})} paths, closest {x[:, 0].min():.2f} mm; {summary(x[:, 1:])}" if len(x) else "none"))


if __name__ == "__main__":
    main()
