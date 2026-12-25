"""Does the project's contact model, simulation/magnetic_beam/contact.py, work, and is it the best way to simulate the vessel wall?

    python3 check_lumen_contact.py [workers]          about 3 minutes on 5 workers; plot_dual_catheter_multisolution.py draws the results

1. On its own: the nearest point of the centre line against a search over the whole line, and the force against the slope of the energy.
2. In the two-catheter beam, against a rigid wall, at poses of the closed loop that touch the vessel: other wall laws, and points further
   apart on the beam.
3. In the single-catheter model, on two stored plans of the rig: the 10 nodes of the plans against finer beams, and solves from a straight
   beam against solves from the shape at the pose before, as the plans are made.
4. Measuring instead of simulating: how well the shape of the beam in a camera image tells how hard the wall pushes.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")                              # one thread per worker

import contextlib
import csv
import io
import json
import pickle
import sys
import tempfile
import time
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

import dual_catheter_adaptive as ad
import dual_catheter_analytic as an
import dual_catheter_lumen_contact as lc
import dual_catheter_multisolution_mpc as ms
import dual_catheter_multisolution_study as study
from dual_catheter_head_map import AXES, to_world

from proper_research.simulation.magnetic_beam.contact import ContactParams, LumenQuery, contact_barrier_energy_and_force_fast, contact_energy_from_p

PLANS = Path("/Users/jackhilton-jones/Proper-Research/plans")
SINGLE = {"24 November": "vessel_NEW_2026-11-24_contact_checkpointed", "25 November": "vessel_NEW3_2026-11-25_s25start_contact_checkpointed"}
NODES = (10, 19, 37, 73)                                 # each beam has twice the segments of the one before, and starts from its shape
TOUCHING = {"24 November": (57, 70, 84, 97, 111, 124, 131, 138), "25 November": (143, 148, 152, 157)}      # poses of the plans


# ---------------------------------------------------------------------------
# 1. The model on its own
# ---------------------------------------------------------------------------
def alone(per_vessel=2000) -> dict:
    rng, contact = np.random.default_rng(0), ContactParams(window=10)
    energy = lambda x, lumen: contact_barrier_energy_and_force_fast(x.T, lumen, r_beam=contact.r_beam, k_contact=contact.k, window=contact.window,
                                                                    smooth=contact.smooth, smooth_eps=contact.smooth_eps)
    missed, force_error = 0.0, []
    for path in study.PATHS.values():
        C = to_world(ad.vessel(path))
        lumen = LumenQuery(C, np.linspace(6e-3, 4e-3, len(C)))              # a vessel that gets narrower
        x = C[rng.integers(0, len(C), per_vessel)] + 3e-3 * rng.normal(size=(per_vessel, 3))
        missed = max(missed, np.abs(lumen.closest_many_with_gradients(x, window=10)[0] - lumen.closest_many_with_gradients(x, window=None)[0]).max())
        i, part = rng.integers(20, len(C) - 20, per_vessel), rng.uniform(0.02, 0.98, per_vessel)            # points at the wall, between two kinks
        out = np.cross(C[i + 1] - C[i], rng.normal(size=(per_vessel, 3)))
        out /= np.linalg.norm(out, axis=1)[:, None]
        x = C[i] + part[:, None] * (C[i + 1] - C[i]) + (lumen.R[i] - 1e-3 + rng.uniform(-6e-5, 1e-4, per_vessel))[:, None] * out
        force, step = energy(x, lumen)[1], 1e-9
        slope = np.array([(energy(x + step * e, lumen)[0] - energy(x - step * e, lumen)[0]) / (2 * step) for e in np.eye(3)])
        size = np.linalg.norm(force, axis=0)
        force_error += list((np.linalg.norm(force + slope, axis=0) / size)[size > 0.1])
    return {"nearest point off by, mm": 1e3 * missed, "force off by, relative": float(max(force_error))}


# ---------------------------------------------------------------------------
# 2. Against a rigid wall, in the two-catheter beam
# ---------------------------------------------------------------------------
class Springs(ad.Walls):
    """A plain spring at every point that touches, on a smooth centre line: the walls of the MPC's model."""

    def __init__(self, line, radius_m, k):
        super().__init__(line, radius_m)
        self.k = k

    def push(self, points, s):
        gap, out, bend = self.outside(points)
        deep, nn = np.maximum(gap, 0.0), out[:, :, None] * out[:, None, :]
        return 0.5 * self.k * deep @ deep, -self.k * deep[:, None] * out, -self.k * ((gap > 0)[:, None, None] * nn + deep[:, None, None] * bend)


class Rigid(ad.Walls):
    """A wall that nothing enters (augmented Lagrangian): `held` is the force on each point, which `settle` below raises until that is so."""
    MARGIN = 4e-4                                        # `outside` only looks at points beyond the radius, so it gets a smaller one

    def __init__(self, line, radius_m, held=None):
        super().__init__(line, radius_m - self.MARGIN)
        self.k, self.held = 300.0, np.zeros(len(ad.POINT_NODE)) if held is None else held

    def push(self, points, s):
        gap, out, bend = self.outside(points)
        self.gap = np.where(np.any(out != 0.0, axis=1), gap, -1.0) - self.MARGIN
        f, nn = np.maximum(self.held + self.k * self.gap, 0.0), out[:, :, None] * out[:, None, :]
        return np.sum(f**2 - self.held**2) / (2 * self.k), -f[:, None] * out, -(self.k * (f > 0)[:, None, None] * nn + f[:, None, None] * bend)


def variant(smooth_eps=1e-5, every=1):
    """contact.py with another smoothing, or with only every n-th point of the beam."""
    walls = type("Variant", (lc.LumenWalls,), {})
    walls.contact = [replace(c, smooth_eps=smooth_eps) for c in lc.LumenWalls.contact]
    walls.points = [np.unique(np.r_[tube[:-1][every - 1::every], tube[-1]]) for tube in lc.LumenWalls.points]
    return walls


LAWS = {"contact.py": variant(), "contact.py, smooth_eps = 1 µm": variant(1e-6), "springs of 60 N/m (the MPC's model)": lambda *a: Springs(*a, 60.0),
        "springs of 600 N/m": lambda *a: Springs(*a, 600.0)}
SPACING = {every: variant(every=every) for every in (1, 2, 4, 8)}
NOMINAL, START = ad.Truth(), ad.turned_start(np.zeros(2), np.zeros(2))


def settle(z, u, walls):
    T, m, _, _ = ms.magnet(z[:6])
    theta = np.r_[T[:3, 3], m, z[6:]]
    return ad.relax(lambda s: lc.LumenShape(s, NOMINAL, theta, START, walls), u)


def settle_rigid(z, u, line, radius_m):
    walls = Rigid(line, radius_m)
    for n in range(60):
        cfg = settle(z, u, walls)
        if cfg is None:
            return None
        u, held = cfg.u.reshape(-1), np.maximum(walls.held + walls.k * walls.gap, 0.0)
        change, walls.held = np.abs(held - walls.held).max(), held
        if walls.gap.max() < 2e-8 and change < 1e-7:
            return cfg, float(held.sum())
        walls.k = min(2.0 * walls.k, 3e4) if n % 4 == 3 else walls.k
    return None


def against_rigid(job) -> dict | None:
    """How far off the tip is (mm) with every law and spacing; None if the beam would not touch a rigid wall there."""
    file, i = job
    data = json.loads(Path(file).read_text())
    run, line = data["run"], ad.vessel(study.PATHS[data["path"]])
    z, u, radius = np.array(run["z"][48 * i]), np.array(run["u"][i]), 1e-3 * run["truth"]["wall_mm"]
    start = settle(z, u, Springs(line, radius, 60.0))
    rigid = None if start is None else settle_rigid(z, start.u.reshape(-1), line, radius)
    if rigid is None or rigid[1] < 5e-5:
        return None
    out = {"push_mN": 1e3 * rigid[1], "point_mm": 1e3 * float(np.mean(start.h)) / ad.PARTS}
    for name, walls in {**LAWS, **SPACING}.items():
        cfg = settle(z, start.u.reshape(-1), walls(line, radius))
        out[name] = np.nan if cfg is None else 1e3 * float(np.linalg.norm(cfg.tips[0] - rigid[0].tips[0]))
    return out


# ---------------------------------------------------------------------------
# 3. In the single-catheter model
# ---------------------------------------------------------------------------
def stored(plan):
    folder = PLANS / SINGLE[plan] / "vessel_lumen"
    rows = list(csv.DictReader(open(folder / "offline_inverse_configuration" / "inverse_configuration_path.csv")))
    pose = np.array([[float(r[k]) for k in (*(f"magnet_pose_{a}" for a in ("x", "y", "z", "rx", "ry", "rz")), "insertion_m")] for r in rows])
    vessel = np.load(folder / "vessel_centreline.npz")
    return pose, np.array([[float(r[f"tip_{a}"]) for a in "xyz"] for r in rows]), vessel["lumen_C"], vessel["lumen_R"]


def along(p, n=20):
    """Points on the beam between its nodes: in this model it is straight from one node to the next."""
    part = np.arange(n * (p.shape[1] - 1) + 1) / n
    return np.column_stack([np.interp(part, np.arange(p.shape[1]), x) for x in p])


def single(job) -> dict:
    """One pose of a plan with the model that made the plan, and with finer beams."""
    from proper_research.planning.planning_context import build_planning_context
    from proper_research.simulation.magnetic_beam.solver_optimized import solve_quasistatic_insertion_optimized
    plan, i, wall = job
    pose, tip, C, R = stored(plan)
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        model = build_planning_context(run_root=Path(folder))[1].models["contact" if wall else "no_contact"]
    lumen, planned, rng = LumenQuery(C, R), model.beam, np.random.default_rng(0)
    model.lumen_query = lumen if wall else None

    def solve(p7, u, **finer):
        model.beam = replace(planned, **finer)
        return solve_quasistatic_insertion_optimized(model.build_problem(p7), u0_flat=u, options=model.beam, result_detail="full")

    straight = [solve(pose[i] + 1e-9 * rng.normal(size=7), None).tip for _ in range(4)]      # the same pose, but for rounding errors
    beam, out = None, {}
    for j in range(i - 6, i + 1):                                          # each from the shape before, as the plan was made
        beam = solve(pose[j], beam and beam.u_flat_opt)
    for nodes in NODES:
        if nodes != planned.N_nodes:
            beam = solve(pose[i], np.repeat(beam.u_seg.reshape(-1, 3), 2, axis=0).reshape(-1), N_nodes=nodes, maxiter=1500, optimizer_ftol=1e-13,
                         optimizer_gtol=1e-7, fallback_to_continuation=False)
        line, push = along(beam.p), 0.0
        distance, radius, *_ = lumen.closest_many_with_gradients(line, window=None)
        if wall:
            _, _, F, _, w = contact_energy_from_p(beam.p, s=np.linspace(0.0, pose[i, 6], nodes), lumen_query=lumen, contact=model.contact_cfg.params,
                                                  return_force=True)
            push = 1e3 * float(w @ np.linalg.norm(F, axis=0))
        out[nodes] = {"tip": beam.tip, "line": line, "nodes": beam.p.T, "push_mN": push, "from_plan_mm": 1e3 * float(np.linalg.norm(beam.tip - tip[i])),
                      "through_mm": 1e3 * float((distance - radius).max() + ContactParams().r_beam)}
    apart = 1e3 * max(float(np.linalg.norm(a - b)) for a in straight for b in straight)
    return {"plan": plan, "pose": i, "wall": wall, "length_mm": 1e3 * pose[i, 6], "beams": out, "straight_apart_mm": apart}


# ---------------------------------------------------------------------------
# 4. The push of the wall, read from the shape of the beam
# ---------------------------------------------------------------------------
class Given:
    """Forces that are given (N, on each point), instead of a wall."""

    def __init__(self, forces):
        self.forces = forces

    def push(self, points, s):
        return -float(np.sum(self.forces * points)), self.forces.copy(), np.zeros((len(points), 3, 3))


def push_from_shape(seen, view, near, out, theta, u, noise_m, rounds=12) -> np.ndarray:
    """The push (N, never negative) on each point of the beam that explains best where its 24 nodes and its tip were `seen` (25, 2 or 3 axes `view`).
    Only the points `near` the wall can be pushed, against their direction `out` of the vessel. What it knows of the beam is the nominal model."""
    push, marks = np.zeros(len(ad.POINT_NODE)), lambda c: np.vstack([c.p[1:], c.tips[:1]])
    settled = lambda push, u: ad.relax(lambda s: lc.LumenShape(s, NOMINAL, theta, START, Given(-push[:, None] * out)), u)
    beam, node = settled(push, u), np.r_[1:an.N_SEG + 1, an.N_SEG]
    moves = lambda c, x, ahead: (-an.skew(x[:, None] - c.p[None, 1:]) @ c.W * ahead[:, :, None, None]).transpose(0, 2, 1, 3).reshape(len(x), 3, -1)
    for _ in range(rounds):
        by_push = -np.einsum("ij,ijk->ik", out[near], moves(beam, beam.points[near], lc.AHEAD_OF[near]))   # generalised force per newton of each push
        shift = moves(beam, marks(beam), node[:, None] > np.arange(an.N_SEG)) @ np.linalg.solve(beam.hessian(), by_push.T)
        A, miss = (view @ shift).reshape(-1, len(near)), (seen - marks(beam) @ view.T).reshape(-1)
        A, b = 1e-3 * A / noise_m, (miss + A @ push[near]) / noise_m                                       # in mN, and in units of the noise
        better = np.zeros_like(push)
        better[near] = 1e-3 * nnls(np.vstack([A, 0.02 * np.eye(len(near))]), np.r_[b, np.zeros(len(near))])[0]
        for part in 0.5 ** np.arange(10):                                  # never so far that the slopes mean nothing
            trial = push + part * (better - push)
            shape = settled(trial, beam.u.reshape(-1))
            if shape is not None and np.linalg.norm(shape.tips[0] - beam.tips[0]) < 0.02:
                break
        else:
            break
        change, push, beam = np.abs(trial - push).max(), trial, shape
        if change < 1e-6:
            break
    return push


SURE, UNSURE = "beam known exactly", "stiffness +10 %, magnet -10 %, friction 0.2"
CAMERA = {"3D": np.asarray(AXES), "from above": np.asarray(AXES)[:2]}


def measured(job) -> dict | None:
    """The true push of the walls of contact.py, and the one read from the shape with 0.25 mm of noise, half a pixel of the rig's camera (mN)."""
    file, i, camera, known = job
    data, noise_m = json.loads(Path(file).read_text()), 2.5e-4
    run, line = data["run"], ad.vessel(study.PATHS[data["path"]])
    z, u, radius = np.array(run["z"][48 * i]), np.array(run["u"][i]), 1e-3 * run["truth"]["wall_mm"]
    truth, magnet = (NOMINAL, 1.0) if known == SURE else (ad.Truth(stiffness=(1.1, 1.1), friction=0.2), 0.9)
    T, m, _, _ = ms.magnet(z[:6])
    theta, walls, real = np.r_[T[:3, 3], m, z[6:]], lc.LumenWalls(line, radius), None
    for feed in np.linspace(-2e-3, 0.0, 9):                                # fed forward, so that friction pulls back
        there = np.r_[theta[:3], magnet * m, z[6:] + feed]
        real = ad.relax(lambda s: lc.LumenShape(s, truth, there, START, walls, real), u if real is None else real.u.reshape(-1))
        if real is None:
            return None
    if real.pushed_by.sum() < 2e-4:
        return None
    rng, view, MARGIN = np.random.default_rng(i), CAMERA[camera], 1.5e-3
    seen = np.vstack([real.p[1:], real.tips[:1]]) @ view.T + noise_m * rng.normal(size=(an.N_SEG + 1, len(view)))
    gap, out, _ = ad.Walls(line, radius - MARGIN).outside(real.points + noise_m * rng.normal(size=real.points.shape))
    near = np.flatnonzero(np.any(out != 0.0, axis=1) & (gap - MARGIN > -2e-4 - 2 * noise_m))                # may touch, as far as the image tells
    if not len(near):
        return None
    push = push_from_shape(seen, view, near, out, theta, real.u.reshape(-1), noise_m)
    return {"camera": camera, "known": known, "true_mN": 1e3 * float(real.pushed_by.sum()), "read_mN": 1e3 * float(push.sum())}


# ---------------------------------------------------------------------------
def main() -> None:
    workers, clock = int(sys.argv[1]) if len(sys.argv) > 1 else 8, time.time()
    results = {"alone": alone()}
    print(f"[{time.time() - clock:.0f} s]", results["alone"])
    jobs = []
    for file in sorted((study.FOLDER / "adapt").glob("*vessel known parameters + offset.json")):
        push = json.loads(file.read_text())["run"]["wall_mN"][::48]
        jobs += [(str(file), i) for i in range(1, 6) if push[i] > 0.1]
    with get_context("spawn").Pool(workers) as pool:
        reading = pool.map_async(measured, [(*job, camera, known) for camera in CAMERA for known in (SURE, UNSURE) for job in jobs], chunksize=2)
        waiting = pool.map_async(single, [(plan, i, wall) for plan, poses in TOUCHING.items() for i in poses for wall in (True, False)], chunksize=1)
        results["rigid"] = [r for r in pool.map(against_rigid, jobs, chunksize=1) if r]
        results["single"], results["measured"] = waiting.get(), [r for r in reading.get() if r]

    mm = lambda x: f"{np.nanmedian(x):.3f} (median), {np.nanmax(x):.3f} (most)"
    print(f"[{time.time() - clock:.0f} s] two-catheter beam, {len(results['rigid'])} poses that touch the vessel: tip against a rigid wall, mm")
    point = np.mean([r["point_mm"] for r in results["rigid"]])
    for name in (*LAWS, *SPACING):
        print(f"    {name if isinstance(name, str) else f'contact.py, a point every {name * point:.1f} mm':42s} {mm([r[name] for r in results['rigid']])}")
    for wall in (True, False):
        rows = [r["beams"] for r in results["single"] if r["wall"] == wall]
        print(f"single-catheter model {'with' if wall else 'without'} the wall, {len(rows)} poses: tip against {NODES[-1]} nodes, mm")
        for n in NODES[:-1]:
            print(f"    {n} nodes: {mm([1e3 * np.linalg.norm(b[n]['tip'] - b[NODES[-1]]['tip']) for b in rows])}"
                  + (f", through the wall by up to {max(b[n]['through_mm'] for b in rows):.2f}" if wall else ""))
    pickle.dump(results, open(study.FOLDER / "wall_script.pkl", "wb"))
    planned = [r["beams"][NODES[0]]["from_plan_mm"] for r in results["single"] if r["wall"]]
    apart = [r["straight_apart_mm"] for r in results["single"] if r["wall"]]
    print(f"    with {NODES[0]} nodes the stored tips come back within {max(planned):.2f} mm. From a straight beam, one and the same pose gives tips more "
          f"than 1 mm apart in {sum(a > 1.0 for a in apart)} of {len(apart)} cases with the wall (up to {max(apart):.1f} mm), and up to "
          f"{max(r['straight_apart_mm'] for r in results['single'] if not r['wall']):.2f} mm apart without it")
    print("push of the wall, read from the shape of the beam in an image with 0.25 mm of noise")
    for camera in CAMERA:
        for known in (SURE, UNSURE):
            true, read = np.array([(r["true_mN"], r["read_mN"]) for r in results["measured"] if (r["camera"], r["known"]) == (camera, known)]).T
            print(f"    camera {camera}, {known}: {len(true)} poses, {np.median(true):.2f} mN (median), off by {100 * np.median(abs(read / true - 1)):.0f} % "
                  f"(median), {np.quantile(abs(read - true), 0.9):.2f} mN (90 %)")


if __name__ == "__main__":
    main()
