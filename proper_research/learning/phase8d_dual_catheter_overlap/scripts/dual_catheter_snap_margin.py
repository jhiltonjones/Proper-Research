"""How far is a pose from a snap, in millimetres and degrees of the external magnet?

The stiffness ratio says how much of the beam's own stiffness is left, but not how far away a snap is. Close to a snap it falls like the root
of the distance, ratio^2 = c (x_snap - x). So the slope of the ratio, which the model gives without another solve, tells the distance:

    x_snap - x = ratio / (2 |d ratio / dx|),        x: a turn of the dipole, or a shift of the magnet, in the direction where the ratio falls fastest.

A straight line through the ratio would give twice as much. Power networks use the same question, the distance to the closest saddle-node
bifurcation, as their margin to a collapse of the voltage (Dobson and Lu, IEEE Trans. Power Systems 8, 1993).

Run: python3 dual_catheter_snap_margin.py [poses] [push] [closer] [runs] [stop] [workers]     without names: all five
    poses   the estimate against the distance found by following the beam, for poses of the stored maps; and whether the magnet can be taken away
    push    how hard the tip can be pushed before it snaps, and whether the tip stiffness says the same
    closer  how close the magnet could come before the tip snaps onto it, as if the head were not there
    runs    how close the controllers of dual_catheter_multisolution_study.py came to a snap
    stop    whether the robot could take the magnet away in an emergency, at any moment of the runs of the multi-solution MPC
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

import dual_catheter_multisolution_mpc as ms
import dual_catheter_multisolution_study as st
import dual_catheter_paths as paths
from dual_catheter_head_map import AXES, to_local
from dual_catheter_two_sheets import stored_poses
from instrument_spec_dual import SETUP

FAR_TURN, FAR_SHIFT = np.radians(90), 0.060              # not looked for a snap further away than this
JUMP = 2.5e-3                                            # m: a tip that moves by more than this, however small the step, has snapped


def across(dipole) -> np.ndarray:
    """Two directions across the dipole (2, 3)."""
    return np.linalg.svd(dipole[None])[2][1:]


def steepest(shape) -> tuple[np.ndarray, np.ndarray]:
    """The axis (3,) of the turn, and the direction (3,) of the shift, that lower the first stiffness ratio fastest."""
    slope, d = shape.d_ratios.reshape(2, 8)[0], shape.theta[3:6]
    turn = across(d).T @ -(across(d) @ slope[3:6])
    return np.cross(d, turn) / np.linalg.norm(np.cross(d, turn)), -slope[:3] / np.linalg.norm(slope[:3])


def estimate(shape) -> tuple[float, float]:
    """Least turn (rad) and least shift (m) of the magnet to a snap, from the slopes of both ratios."""
    slopes, size = shape.d_ratios.reshape(2, 8), np.linalg.norm(shape.theta[3:6])
    turn = [r / (2 * size * np.linalg.norm(across(shape.theta[3:6]) @ s[3:6])) for r, s in zip(shape.ratios, slopes)]
    return min(turn), min(r / (2 * np.linalg.norm(s[:3])) for r, s in zip(shape.ratios, slopes))


def follow(theta_at, u, far, step) -> float:
    """Follows the beam along the inputs theta_at(x) from x = 0 to `far`. Returns where it snaps, or `far`."""
    shape = paths.fast.solve(paths.MODEL, theta_at(0.0), u)
    x, u, tip = 0.0, shape.u.copy(), shape.tips[0].copy()
    while x < far:
        new = paths.fast.solve(paths.MODEL, theta_at(min(far, x + step)), u, ratios=False)
        if new is None or np.linalg.norm(new.tips[0] - tip) > JUMP:
            step *= 0.5
            if step < 2e-4 * far:
                return x
            continue
        x, u, tip = min(far, x + step), new.u.copy(), new.tips[0].copy()
        step = min(1.5 * step, far / 8)
    return far


def turned(theta, axis):
    return lambda x: np.r_[theta[:3], Rotation.from_rotvec(x * axis).apply(theta[3:6]), theta[6:]]


def shifted(theta, way):
    return lambda x: np.r_[theta[:3] + x * way, theta[3:]]


_WAYS = np.random.default_rng(0).normal(size=(24, 3))
WAYS = _WAYS / np.linalg.norm(_WAYS, axis=1)[:, None]


def followed(shape, turns=12, shifts=24) -> tuple[float, float]:
    """The same two distances, found by following the beam: along the steepest direction, and along many others."""
    theta, u, (axis, way) = shape.theta, shape.u, steepest(shape)
    axes = [axis, *(np.cos(b) * across(theta[3:6])[0] + np.sin(b) * across(theta[3:6])[1] for b in np.linspace(0, 2 * np.pi, turns, endpoint=False))]
    return (min(follow(turned(theta, a), u, FAR_TURN, np.radians(2)) for a in axes),
            min(follow(shifted(theta, w), u, FAR_SHIFT, 1e-3) for w in [way, *WAYS[:shifts]]))


def way_off(theta, u) -> list[bool]:
    """Does the beam snap when the magnet is taken 0.4 m away: straight from the middle of the head, or straight up? Or when its field fades?"""
    out = to_local(theta[:3]) - paths.HEAD.centre
    out = out / np.linalg.norm(out) @ AXES
    fading = lambda x: np.r_[theta[:3], (1.0 - 0.999999 * x) * theta[3:6], theta[6:]]
    return [follow(shifted(theta, way), u, 0.4, 1e-3) < 0.4 for way in (out, AXES[2])] + [follow(fading, u, 1.0, 0.01) < 1.0]


# ---------------------------------------------------------------------------
# The three studies
# ---------------------------------------------------------------------------
def some_poses(names, each, rng) -> list[tuple]:
    """Poses of the stored maps, as many that attract the tip as that repel it: (theta, strains, path)."""
    jobs = []
    for name in names:
        p = stored_poses(name)
        for wanted in (p["a"] > 0.5, p["a"] < -0.5):
            for i in rng.permutation(np.flatnonzero(wanted))[:each]:
                jobs.append((paths.theta_of(p["position"][i], p["dipole"][i], p["L_inner"][i], p["L_outer"][i]), p["u"][i].astype(float), name))
    return jobs


def _look_at_pose(job) -> tuple:
    shape = paths.fast.solve(paths.MODEL, job[0], job[1])
    shape.add_slopes()
    return shape.alignment, shape.ratios[0], shape.tip_stiffness, *estimate(shape), *followed(shape), *way_off(job[0], job[1])


def study_poses(pool) -> dict:
    x = np.array(pool.map(_look_at_pose, some_poses(st.PATHS, 40, np.random.default_rng(2)), chunksize=4), float)
    a, ratio, k, turn_1, shift_1, turn, shift, out, up, fade = x.T
    turn_1, turn, shift_1, shift = np.degrees(turn_1), np.degrees(turn), 1e3 * shift_1, 1e3 * shift
    print(f"{len(x)} poses of the {len(st.PATHS)} maps. Least error of the magnet that makes the tip snap (found by following the beam):")
    for low, high in ((0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.8), (0.8, 2.0)):
        w = (ratio >= low) & (ratio < high)
        print(f"   ratio {low:.1f} to {high:.1f}: {w.sum():3d} poses, {100 * np.mean(a[w] < 0):3.0f} % repel; closest {turn[w].min():5.1f} deg, {shift[w].min():5.1f} mm; "
              f"below 5 deg {100 * np.mean(turn[w] < 5):3.0f} %, below 5 mm {100 * np.mean(shift[w] < 5):3.0f} %")
    for name, mine, true, far, unit in (("turn", turn_1, turn, 90.0, "deg"), ("shift", shift_1, shift, 60.0, "mm")):
        w, near = true < 0.999 * far, true < 10
        print(f"   {name}: {w.sum()} poses snap within {far:.0f} {unit}. Estimate / true distance: median {np.median(mine[w] / true[w]):.2f}, below 10 {unit} {np.median(mine[near] / true[near]):.2f}. "
              f"Order of the poses: estimate {spearmanr(mine[w], true[w])[0]:.2f}, ratio {spearmanr(ratio[w], true[w])[0]:.2f}, k {spearmanr(k[w], true[w])[0]:.2f}")
    for name, w in (("attract", a > 0), ("repel", a < 0)):
        print(f"   {name}: of {w.sum()} poses, {int(out[w].sum())} snap when the magnet is taken straight away from the head, {int(up[w].sum())} straight up, {int(fade[w].sum())} when the field fades")
    return dict(alignment=a.tolist(), ratio=ratio.tolist(), k=k.tolist(), turn_estimate=turn_1.tolist(), turn=turn.tolist(), shift_estimate=shift_1.tolist(), shift=shift.tolist())


def _push(job) -> tuple:
    """The least force on the tip that moves it by 15 mm or makes it snap, over ten directions, with the beam of from_scratch/: (alignment, ratio, k,
    force, whether it snapped)."""
    sys.path.append(str(Path(__file__).resolve().parents[1] / "from_scratch"))
    import step06_beam as beam
    from step05_loads import Load
    from step07_solve import solve
    from step09_stability import alignment, tip_stiffness
    if not hasattr(beam.Beam, "plain"):
        beam.Beam.plain, beam.Beam.force = beam.Beam.__init__, None

        def with_force(self, u, theta, model=beam.NOMINAL):
            self.plain(u, theta, model)
            if beam.Beam.force is not None:
                F = beam.Beam.force
                self.loads.append(Load("push", beam.N, 0.0, self.tips[0], F=F, energy=-float(F @ self.tips[0])))
        beam.Beam.__init__ = with_force
    theta, u, _ = job
    model = beam.Model(weight=SETUP.weight)
    start = solve(theta, u, model)
    (k, weak), sides, least = tip_stiffness(start), across(start.t[-1]), (np.inf, False)
    for e in [weak, -weak, *(np.cos(b) * sides[0] + np.sin(b) * sides[1] for b in np.linspace(0, 2 * np.pi, 8, endpoint=False))]:
        force, more, now, snapped = 0.0, 0.3e-3 * k, start, None
        while snapped is None:
            beam.Beam.force = (force + more) * e
            new = solve(theta, now.u, model)
            moved = np.inf if new is None or new.ratios[0] <= 0 else np.linalg.norm(new.tips[0] - now.tips[0])
            if moved > 1.2e-3:                                             # too much at once, or a snap
                more *= 0.5
                snapped = True if more < 0.004 * max(force, 1e-3 * k) else None
                continue
            force, now, more = force + more, new, more * (1.6 if moved < 0.4e-3 else 1.0)
            snapped = False if np.linalg.norm(now.tips[0] - start.tips[0]) > 0.015 else None
        beam.Beam.force = None
        least = min(least, (force, snapped))
    return alignment(start), start.ratios[0], k, *least


def study_push(pool) -> dict:
    names = [*st.PATHS][:4] + ["random 2", "random 9"]
    a, ratio, k, force, snapped = np.array(pool.map(_push, some_poses(names, 25, np.random.default_rng(1)), chunksize=1), float).T
    print(f"{len(a)} poses: a sideways push makes the tip snap within 15 mm in {int(snapped[a > 0].sum())} of {np.sum(a > 0)} that attract it and in {int(snapped[a < 0].sum())} of "
          f"{np.sum(a < 0)} that repel it (largest ratio of these {ratio[snapped > 0].max():.2f}). Least force: {1e3 * force.min():.3f} to {1e3 * force.max():.2f} mN. "
          f"Order of the poses by k and by this force: {spearmanr(k, force)[0]:.2f}, by the ratio {spearmanr(ratio, force)[0]:.2f}")
    return dict(alignment=a.tolist(), ratio=ratio.tolist(), k=k.tolist(), force=force.tolist(), snapped=snapped.tolist())


def _come_closer(job) -> tuple:
    """(alignment, distance of magnet and tip, distance of the magnet from there at which the tip snaps, or nan if it does not before 30 mm)."""
    theta, u, _ = job
    shape = paths.fast.solve(paths.MODEL, theta, u)
    way = shape.tips[0] - theta[:3]
    distance = np.linalg.norm(way)
    x = follow(shifted(theta, way / distance), u, distance - 0.030, 1e-3)
    return shape.alignment, distance, distance - x if x < distance - 0.030 else np.nan


def last_poses() -> list[tuple]:
    """Where the runs of the multi-solution MPC end."""
    jobs = []
    for file in sorted((st.FOLDER / "compare").glob("*.json")):
        run = json.loads(file.read_text())["runs"]["multi-solution MPC"]
        if "failed" in run:
            continue
        T, m, _, _ = ms.magnet(np.array(run["z"][-1][:6]))
        jobs.append((np.r_[T[:3, 3], m, run["z"][-1][6:8]], None, file.stem))
    return jobs


def study_closer(pool) -> dict:
    x = 1e3 * np.array(pool.map(_come_closer, some_poses(st.PATHS, 20, np.random.default_rng(3)), chunksize=4))
    last, out = 1e3 * np.array(pool.map(_come_closer, last_poses(), chunksize=4)), {}
    for name, some in (("poses that attract", x[x[:, 0] > 0]), ("poses that repel", x[x[:, 0] < 0]), ("last poses of the runs", last)):
        snaps = np.isfinite(some[:, 2])
        print(f"{len(some)} {name}: the magnet is {some[:, 1].min():.0f} to {some[:, 1].max():.0f} mm from the tip. If it came straight to the tip, up to 30 mm, the tip would snap in {snaps.sum()}"
              + (f", at {np.nanmin(some[:, 2]):.0f} to {np.nanmax(some[:, 2]):.0f} mm, the first after {np.min((some[:, 1] - some[:, 2])[snaps]):.1f} mm" if snaps.any() else ""))
        out[name] = some.tolist()
    return out


def shapes_along(data, run, every):
    """(step, shape) every so many steps of a stored run, and at its end. The beam slides from shape to shape, as it did in the run."""
    start = data["start"] if isinstance(data["start"], str) else tuple(data["start"])
    _, u = ms.start_state(st.problem(data["path"])[1], st.start_pose(data["path"], start))
    for n, z in enumerate(np.array(run["z"])):
        T, m, _, _ = ms.magnet(z[:6])
        shape = paths.fast.solve(paths.MODEL, np.r_[T[:3, 3], m, z[6:8]], u)
        if shape is None or not shape.add_slopes():
            return
        u = shape.u.copy()
        if n % every == 0 or n == len(run["z"]) - 1:
            yield n, shape


def _along_run(name) -> tuple:
    """For every controller, (step, least turn, least shift) every 20 steps along its stored run."""
    data = json.loads((st.FOLDER / "compare" / f"{name}.json").read_text())
    out = {controller: [(n, float(np.degrees(turn)), float(1e3 * shift)) for n, shape in shapes_along(data, run, 20) for turn, shift in [followed(shape, turns=8, shifts=20)]]
           for controller, run in data["runs"].items() if "failed" not in run}
    return name, data["alignment_start"] < 0, out


def study_runs(pool) -> dict:
    rows = pool.map(_along_run, sorted(f.stem for f in (st.FOLDER / "compare").glob("*.json")), chunksize=1)
    for label, repelled in (("starts in repulsion", True), ("other starts", False)):
        some = [r for r in rows if r[1] == repelled]
        print(f"{len(some)} {label}: runs in which an error of the magnet below 3, 5 and 10 mm would have made the tip snap; and at the end below 10 mm")
        for controller in ms.CONTROLLERS if some else ():
            done = [r[2][controller] for r in some if controller in r[2]]
            least, last = np.array([min(x[2] for x in rows) for rows in done]), np.array([rows[-1][2] for rows in done])
            print(f"   {controller:20s} {np.sum(least < 3):3d} {np.sum(least < 5):3d} {np.sum(least < 10):3d};  {np.sum(last < 10):3d}")
    return {name: dict(repelled=repelled, runs=out) for name, repelled, out in rows}


def _taken_away(name) -> tuple:
    """Once a second along the stored run of the multi-solution MPC: (step, stiffness ratio, and the three answers of way_off)."""
    data = json.loads((st.FOLDER / "compare" / f"{name}.json").read_text())
    return name, [(n, float(shape.ratios[0]), *map(bool, way_off(shape.theta, shape.u))) for n, shape in shapes_along(data, data["runs"]["multi-solution MPC"], 10)]


def study_stop(pool) -> dict:
    runs = dict(pool.map(_taken_away, sorted(f.stem for f in (st.FOLDER / "compare").glob("*.json")), chunksize=1))
    for label, x in (("poses along the runs", np.array([row for rows in runs.values() for row in rows])), ("last poses", np.array([rows[-1] for rows in runs.values()]))):
        out, up, fade = x[:, 2:].astype(int).sum(axis=0)
        print(f"{len(x)} {label} ({len(runs)} runs): the tip snaps when the magnet is taken straight away from the middle of the head in {out}, straight up in {up}, when its field fades in {fade}")
    return runs


def main() -> None:
    studies = dict(poses=study_poses, push=study_push, closer=study_closer, runs=study_runs, stop=study_stop)
    wanted, folder = [w for w in sys.argv[1:] if w in studies] or list(studies), st.FOLDER / "margins"
    folder.mkdir(parents=True, exist_ok=True)
    with Pool(next((int(a) for a in sys.argv[1:] if a.isdigit()), 12)) as pool:
        for name in wanted:
            clock = time.perf_counter()
            (folder / f"{name}.json").write_text(json.dumps(studies[name](pool)))
            print(f"({name}: {time.perf_counter() - clock:.0f} s)\n")


if __name__ == "__main__":
    main()
