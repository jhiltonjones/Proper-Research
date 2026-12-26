"""Why one solution is safe and another snaps: the energy of the beam along predicted and driven paths.

For one magnet pose and one pair of lengths, the energy of the two-catheter beam has one or several minima: the stable shapes.
Between two of them lies a ridge, and its lowest point is a saddle: there the beam is balanced, but falls to either side.
Where a stable shape meets a saddle it ends, and the tip snaps to another shape.

    predictions   Every solution that the multi-solution MPC can choose from at the start, worked out in full: its cost, the
                  width of its energy well along the whole path, and what bending and magnets add to the tip's stiffness.
    snaps         All stable shapes and saddles along a path that was really driven, up to a snap and past it.
    strength      What a stronger magnet does to the final pose of each solution: it stiffens an attracted tip and softens a
                  repelled one.

Run after `dual_catheter_multisolution_study.py compare`:
    python3 dual_catheter_equilibria.py [workers]       about 2 minutes on 6 workers; writes runs/.../multisolution/equilibria.json
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import dual_catheter_analytic as an
import dual_catheter_fast as fast
import dual_catheter_multisolution_mpc as ms
import dual_catheter_multisolution_study as study
import dual_catheter_paths as paths
from dual_catheter_head_map import to_local
from instrument_spec_dual import SETUP

# Path and start of the predictions that the figures show, and path, start and controller of the runs.
PREDICTED = (("side branch", ("any", 0)), ("S-bend", ("any", 0))) if SETUP.weight else (("down", ("any", 1)), ("side branch", "stiffest"))
DRIVEN = tuple((*(("random 11", ("any", 3)) if SETUP.weight else PREDICTED[0]), controller) for controller in ("inverse Jacobian", "multi-solution MPC"))
STAGES = 24                                              # places along a plan at which the energy well is worked out
STRENGTHS = np.r_[np.arange(0.0, 2.0, 0.1), np.arange(2.0, 6.01, 0.25)]       # of the external magnet, 1 is the real one
SAME_TIP_M = 1e-4                                        # two shapes with tips and strains closer than this are one
SAME_STRAIN = 1e-2                                       # of the largest strain


# ---------------------------------------------------------------------------
# All equilibria for one state of the robot
# ---------------------------------------------------------------------------
class Beam:
    """The beam for one state z = [joints, lengths] of the robot."""

    def __init__(self, z):
        T, m, _, _ = ms.magnet(z[:6])
        self.z, self.theta, self.r, self.m = np.asarray(z), np.r_[T[:3, 3], m, z[6:]], T[:3, 3], m
        self.p0, self.R0 = np.array(paths.MODEL.p0), np.array(paths.MODEL.R0)
        self.scale = 1.0 / np.sqrt((an.DH_DL @ self.z[6:])[:, None] * an.K_SEG).reshape(-1)

    def at(self, u) -> an.Configuration:
        return an.Configuration(u, self.z[6], self.z[7], self.r, self.m, self.p0, self.R0)

    def modes(self, cfg):
        """Eigenvalues, all 1 for a beam without magnets, and eigenvectors of the scaled Hessian."""
        return np.linalg.eigh(self.scale[:, None] * cfg.hessian() * self.scale)

    def stable(self, u):
        return fast.solve(paths.MODEL, self.theta, u)

    def saddle(self, u, max_iter=60, max_step=10.0):
        """The saddle reached from u by climbing along the softest mode and going down along all others; None if none is reached."""
        for _ in range(max_iter):
            cfg = self.at(u)
            lam, V = self.modes(cfg)
            along = -(V.T @ (self.scale * cfg.gradient())) / np.maximum(np.abs(lam), 1e-6)
            along[0] = -along[0]
            step = self.scale * (V @ along)
            size = np.abs(step).max()
            u = cfg.u.reshape(-1) + step * min(1.0, max_step / size)
            if size < 1e-7:
                cfg = self.at(u)
                lam, V = self.modes(cfg)
                return (cfg, lam, V) if lam[0] < 0 < lam[1] else None
        return None


def equilibria(z, own, known_stable=(), known_saddles=(), n_random=60, seed=0) -> dict:
    """All stable shapes and saddles found for state z; the first shape is the one with strains `own`. Shapes known from the neighbouring
    place on the path are tried first, then `n_random` random bends."""
    beam, rng, shapes, saddles = Beam(z), np.random.default_rng(seed), [], []

    def same(a, b):
        return np.linalg.norm(a[0] - b[0]) < SAME_TIP_M and np.abs(a[1] - b[1]).max() < SAME_STRAIN * max(1.0, np.abs(a[1]).max())

    def add(shape):
        if shape is None:
            return None
        entry = (shape.tips[0].copy(), shape.u.copy(), shape.energy, shape.tip_stiffness)
        found = next((i for i, old in enumerate(shapes) if same(old, entry)), None)
        if found is None:
            shapes.append(entry)
            found = len(shapes) - 1
        return found

    if add(beam.stable(own)) is None:
        raise RuntimeError("there is no stable shape here")
    for u in known_stable:
        add(beam.stable(u))
    for _ in range(n_random):
        u = np.zeros((an.N_SEG, 3))
        u[:, np.abs(an.AXIAL) < 0.5] = rng.uniform(-30, 30, 2) + rng.normal(size=(an.N_SEG, 2)) * 8.0
        add(beam.stable(u.reshape(-1)))

    _, V = beam.modes(beam.at(shapes[0][1]))
    guesses = [*known_saddles]
    guesses += [shapes[0][1] + sign * size * beam.scale * V[:, mode] for mode in (0, 1) for sign in (1, -1) for size in (0.03, 0.1, 0.25)]
    guesses += [a[1] + f * (b[1] - a[1]) for i, a in enumerate(shapes) for b in shapes[i + 1:] for f in (0.25, 0.5, 0.75)]
    for guess in guesses:
        found = beam.saddle(guess)
        if found is None:
            continue
        cfg, _, V = found
        entry = (cfg.tips[0].copy(), cfg.u.reshape(-1).copy(), cfg.energy())
        if not any(same(old, entry) for old in saddles):
            push = beam.scale * V[:, 0]                                    # the two shapes the beam falls into
            saddles.append((*entry, [add(beam.stable(entry[1] + sign * push * min(0.02, 0.5 / np.abs(push).max()))) for sign in (1, -1)]))
    return {"shapes": shapes, "saddles": saddles}


def describe(found) -> dict:
    """What the figures need, with energies in uJ above the first shape. The barrier is the lowest saddle next to that shape."""
    shapes, saddles = found["shapes"], found["saddles"]
    mm, uJ = lambda tip: (1e3 * to_local(tip)).tolist(), lambda e: 1e6 * (e - shapes[0][2])
    exits = [(uJ(e), next(i for i in ends if i)) for _, _, e, ends in saddles if 0 in ends and any(ends)]
    barrier, other = min(exits, default=(None, None))
    return {"stable": [{"tip_mm": mm(t), "energy_uJ": uJ(e), "k": k} for t, _, e, k in shapes],
            "saddles": [{"tip_mm": mm(t), "energy_uJ": uJ(e), "between": ends} for t, _, e, ends in saddles],
            "barrier_uJ": barrier, "jump_mm": None if other is None else 1e3 * float(np.linalg.norm(shapes[other][0] - shapes[0][0]))}


# ---------------------------------------------------------------------------
# The three parts
# ---------------------------------------------------------------------------
def predict(job):
    """One predicted path, worked out in full: along the map's route to one kind of final pose or, for kind None, what the MPC finds from its
    start alone, even if that loses the tip. The MPC itself stops early on plans that stay far more expensive than the best one."""
    name, start, kind = job
    first = study.first_plans(name, start)
    _, routes, values, task = study.problem(name, first.wait)
    z0, u0 = first.z0, first.u0
    if kind is None:
        branch = ms.local_plan(z0, u0, task)
    else:
        found = ms.look_up(routes, values, 0, z0, ms.solve_stage((z0, u0, task.head, None)).a)
        if kind not in found:
            return None
        branch = ms.make_branch(paths.KINDS[kind], routes, found[kind][1], 0, z0, u0, np.zeros(8), task, ms.PLAN_ITERATIONS)
    if branch is None or kind is not None and not ms.follows(branch, task):
        return None
    return {"path": name, "start": start, **ms.summary(branch), "z": [s.z for s in branch.stages], "u": [s.u for s in branch.stages]}


def different(plans) -> list[dict]:
    """The cheapest of the plans that end alike, cheapest first."""
    kept = []
    for p in sorted(plans, key=lambda p: p["cost"]):
        if not any(np.linalg.norm(np.subtract(p["magnet_mm"][-1], q["magnet_mm"][-1])) < 20 and abs(p["alignment"][-1] - q["alignment"][-1]) < 0.3 for q in kept):
            kept.append(p)
    return kept


def follow_plan(plan) -> dict:
    """The energy well, the parts of the stiffness and all equilibria along a plan, and the effect of the magnet's strength at its end."""
    steps, z, u = plan["steps"], plan.pop("z"), plan.pop("u")
    places, stable, saddles = [], [], []
    for i in np.unique(np.linspace(0, len(steps) - 1, STAGES).astype(int)):
        found = equilibria(z[i], u[i], stable, saddles, seed=int(i))
        stable, saddles = [s[1] for s in found["shapes"]], [s[1] for s in found["saddles"]]
        well = ms.mb.energy_well(z[i], u[i])
        parts = ms.mb.stiffness_parts(Beam(z[i]).at(u[i]))[1]
        places.append({"step": steps[i], "push_mm": well["push_mm"], "energy_uJ": np.sum(well["energy_uJ"], axis=1), "direction": well["direction"],
                       "stiffness_parts": parts, **describe(found)})
    return {**plan, "places": places, "strength": strength(z[-1], u[-1])}


def strength(z, u) -> list[dict]:
    """The shape at the final pose, followed while the external magnet gets stronger or weaker, until it ends."""
    beam, out = Beam(z), {}
    for way in (STRENGTHS[STRENGTHS >= 1.0], STRENGTHS[STRENGTHS <= 1.0][::-1]):
        shape, before = beam.stable(u), 1.0
        for s in way:
            for f in np.linspace(before, s, 11)[1:] if s != before else [s]:
                new = fast.solve(paths.MODEL, np.r_[beam.r, f * beam.m, beam.z[6:]], shape.u)
                if new is None or np.linalg.norm(new.tips[0] - shape.tips[0]) > 0.003:
                    out[f] = {"strength": f, "snaps": True}
                    break
                shape = new
            else:
                out[s], before = {"strength": s, "k": shape.tip_stiffness, "ratio": shape.ratios[0], "tip_mm": 1e3 * to_local(shape.tips[0])}, s
                continue
            break
    return [out[s] for s in sorted(out)]


def read_run(name, start, controller) -> dict:
    return json.loads((study.FOLDER / "compare" / f"{study.label(name, start)}.json").read_text())["runs"][controller]


def follow_run(job) -> dict:
    """All equilibria along a path that a controller really drove. The beam is moved again as in the simulation to get its strains."""
    name, start, controller, first, last = job
    run = read_run(name, start, controller)
    z, (_, u0) = np.array(run["z"]), ms.start_state(study.problem(name)[1], study.start_pose(name, start))
    beam, places, stable, saddles = ms.Beam(z[0], u0), [], [], []
    snaps = sorted(s["step"] for s in run["snaps"])
    close_up = range(snaps[0] - 14, snaps[0] + 3) if snaps else ()        # every step around the first snap, one in four elsewhere
    for now in range(last + 1):
        if now >= first and (now % 4 == 0 or now in close_up):
            found = equilibria(z[now], beam.u, stable, saddles, n_random=40, seed=now)
            stable, saddles = [s[1] for s in found["shapes"]], [s[1] for s in found["saddles"]]
            places.append({"step": now, **describe(found)})
        if now < last:
            beam.move(z[now + 1], now)
    return {"path": name, "start": start, "controller": controller, "snaps": run["snaps"], "tip_mm": run["tip_mm"], "k": run["k"], "places": places}


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    clock = time.time()
    with Pool(workers) as pool:
        plans = [p for p in pool.imap_unordered(predict, [(*e, kind) for e in PREDICTED for kind in (None, *range(6))]) if p]
        print(f"[{time.time() - clock:.0f} s] {len(plans)} plans")
        chosen = [p for name, _ in PREDICTED for p in different([p for p in plans if p["path"] == name])]
        chosen = pool.map(follow_plan, chosen, chunksize=1)
        pieces = []
        for name, start, controller in DRIVEN:
            cuts = np.linspace(0, len(read_run(name, start, controller)["z"]) - 1, workers + 1).astype(int)
            pieces += [(name, start, controller, int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:])]
        driven = pool.map(follow_run, pieces, chunksize=1)
    runs = {}
    for part in driven:                                                    # the pieces of one run, put together again
        whole = runs.setdefault((part["path"], part["controller"]), {**part, "places": {}})
        whole["places"] |= {p["step"]: p for p in part["places"]}
    runs = [{**r, "places": [r["places"][s] for s in sorted(r["places"])]} for r in runs.values()]
    study.save(study.FOLDER / "equilibria.json", {"predictions": chosen, "runs": runs})
    for p in chosen:
        print(f"{p['path']:12s} {p['name']:16s} cost {p['cost']:6.2f}  tip stiffness {1e3 * p['k'][0]:.1f} -> {1e3 * p['k'][-1]:.1f} mN/m, "
              f"at most {max(len(e['stable']) for e in p['places'])} stable shapes; magnet twice as strong: "
              f"{next((round(1e3 * s['k'], 1) for s in p['strength'] if abs(s['strength'] - 2) < 1e-9 and 'k' in s), 'snaps')}")
    for r in runs:
        print(f"{r['path']:12s} {r['controller']:20s} {len(r['snaps'])} snaps, at most {max(len(e['stable']) for e in r['places'])} stable shapes")
    print(f"[{time.time() - clock:.0f} s] in {study.FOLDER / 'equilibria.json'}")


if __name__ == "__main__":
    main()
