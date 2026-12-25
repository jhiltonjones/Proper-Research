"""Runs the simulation studies behind MULTISOLUTION_PAPER_PLAN.md.

compare   The five controllers of dual_catheter_multisolution_mpc.py, with a perfect model. 4 designed and 16 random paths, each from
          the stiffest pose at the start from which the map has a route to the end, and from poses drawn at random: two of
          every kind on the designed paths, two of any kind on the random ones. Every start that is drawn is run and reported.
restarts  From the same starts, plans from random first guesses instead of the map: 20 for each start, with the same SQP.
weights   From the starts in repulsion, the first plans when stability counts four times less or more than usual.
adapt     The multi-solution MPC on beams that are not the one in its model, with the five levels of learning of
          dual_catheter_adaptive.py, with and without the vessel walls in its model:
              designed    four paths, with each kind of error alone and all together;
              random      12 random paths, each with its own errors drawn at random;
              softer      a real beam 20 % softer than the model, starting in repulsion, where a snap is near.
          Every level is also replayed on one and the same run, to compare how well each predicts.

Run: python3 dual_catheter_multisolution_study.py compare restarts weights adapt [workers]
Every run is stored as soon as it is done, and is not repeated: a study that was stopped goes on where it was. Delete the
folder runs/.../multisolution/<study> to start again.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib
import json
import pickle
import sys
import tempfile
import time
import traceback
from dataclasses import replace
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import dual_catheter_adaptive as ad
import dual_catheter_multisolution_mpc as ms
import dual_catheter_paths as paths
from dual_catheter_configurations import OUT_DIR
from instrument_spec_dual import RING

FOLDER = OUT_DIR.parent / "multisolution"
RANDOM_PATHS = 16
PATHS = {p.name: p for p in (*paths.DESIGNED, *(paths.random_path(i) for i in range(RANDOM_PATHS)))}
RADII_MM = (22.0, 18.0, 15.0, 12.0, 10.0, 8.5, 7.0, 6.0, 5.0)             # of the vessels: each path gets the narrowest one that the catheters can follow,
WALL_MARGIN_MM = 1.5                                     # and this much more, because the image can be wrong by about as much
LEVELS = tuple(ad.ADAPTATIONS)
USUAL_WEIGHT = ms.STABILITY_WEIGHT
TIPS_APART_M = 0.015                                     # at the start of the runs with an unknown beam, whose groin may lose 5 mm of feed


def _version(*files) -> str:
    return hashlib.sha256(b"".join(Path(__file__).with_name(f"dual_catheter_{f}").read_bytes() for f in files) + RING.encode()).hexdigest()[:10]


# Maps and first plans take minutes and can always be made again, so they are kept with the temporary files until the code changes.
CACHE = Path(tempfile.gettempdir()) / f"dual_catheter_study_{os.getuid()}"
MAP_VERSION = _version("paths.py", "analytic.py", "fast.py", "fast.c")
PLAN_VERSION = _version("paths.py", "analytic.py", "fast.py", "fast.c", "multisolution_mpc.py", "adaptive.py")


# ---------------------------------------------------------------------------
# What a run needs: the map of its path, a start pose, and first plans
# ---------------------------------------------------------------------------
def _cached(name, make):
    file = CACHE / f"{name}.pkl"
    if not file.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        fresh = file.with_suffix(f".{os.getpid()}")
        fresh.write_bytes(pickle.dumps(make()))
        fresh.replace(file)
    return pickle.loads(file.read_bytes())


def make_map(name) -> None:
    def make():
        poses = paths.build_map(PATHS[name])
        return poses, np.array([ms.arm_angles(p, d) for p, d in zip(poses["position"], poses["dipole"])])
    _cached(f"map {name} {MAP_VERSION}", make)


@lru_cache(maxsize=1)
def problem(name):
    """Path, map with routes, cost-to-go for every kind of final pose, and task."""
    path = PATHS[name]
    routes = paths.RouteMap(path, *_cached(f"map {name} {MAP_VERSION}", None))
    return path, routes, {kind: routes.value(kind, ms.mb.END_WEIGHT) for kind in range(len(paths.KINDS))}, ms.make_task(path)


def start_pose(name, start) -> int | None:
    """`start` is "stiffest" (of the poses with a route to the end, if there are any), or (kind, n) for the n-th random pose of a kind, or
    ("any", n) for a random pose of a random kind. With "apart" behind it, only poses count in which the inner tip is at least TIPS_APART_M
    ahead of the outer one."""
    _, routes, values, _ = problem(name)
    start = (start,) if isinstance(start, str) else start
    there = routes.slice == 0
    if "apart" in start:
        there &= routes.L_inner - routes.L_outer >= TIPS_APART_M
    if start[0] == "stiffest":
        leads = there & np.isfinite(np.min([V[0] for V in values.values()], axis=0))
        return int(np.argmax(np.where(leads if leads.any() else there, routes.k, 0.0)))
    kind, n = start[:2]
    rng = np.random.default_rng([list(PATHS).index(name), 6 if kind == "any" else kind, n])
    kinds = np.unique(routes.kind[there])
    options = np.flatnonzero(there & (routes.kind == (rng.choice(kinds) if kind == "any" else kind)))
    return int(rng.choice(options)) if len(options) else None


def pack(branch) -> tuple:
    return branch.name, branch.times, [(s.z, s.u) for s in branch.stages]


def unpack(plan, z0, task):
    name, times, stages = plan
    branch = ms.Branch(None, times, [ms.evaluate((z, u, task.head, None)) for z, u in stages])
    branch.name = name
    branch.cost, branch.parts = ms.mb.cost_of(branch.stages, branch.times, 0, z0, np.zeros(8), task) if all(branch.stages) else (np.inf, {})
    return branch


def first_plans(name, start):
    """Start state, the plans and the local one, made without walls, the costs on the map, and the seconds it took."""
    path, routes, values, task = problem(name)
    z0, u0 = ms.start_state(routes, start_pose(name, start))
    ms.BELIEF = ms.Belief(paths.MODEL)

    def make():
        clock = time.perf_counter()
        local = ms.local_plan(z0, u0, task)
        plans, costs = ms.first_plans(routes, values, z0, u0, task, local)
        return [pack(b) for b in plans], pack(local), costs, time.perf_counter() - clock

    plans, local, costs, seconds = _cached(f"plans {name} {start_pose(name, start)} {PLAN_VERSION}", make)
    return z0, u0, [unpack(p, z0, task) for p in plans], unpack(local, z0, task), costs, seconds


def vessel_plans(name, start):
    """Radius (mm) of the vessel for this path and this start, and the plans inside it: WALL_MARGIN_MM wider than the narrowest one in which there
    is a plan. The vessel closes in steps around the plans; where that fails, it closes at once around earlier ones, the last ones first."""
    path, _, _, task = problem(name)

    def make():
        z0, u0, free, *_ = first_plans(name, start)
        known = [free]                                                     # the plans in wider vessels, the narrowest last

        def inside(radius):
            return next((plans for old in reversed(known) if (plans := ad.in_vessel(old, path, radius, z0, u0, task))), [])

        for radius in RADII_MM:
            plans = inside(radius)
            if not plans:
                break
            known.append(plans)
        for radius in reversed(RADII_MM[:len(known) - 1]):                 # in one case there is none that much wider
            plans = inside(radius + WALL_MARGIN_MM)
            if plans:
                return radius + WALL_MARGIN_MM, [pack(b) for b in plans]
        raise RuntimeError(f"{name}: no plan in any vessel")

    return _cached(f"vessel {name} {start_pose(name, start)} {WALL_MARGIN_MM} {PLAN_VERSION}", make)


def describe_start(name, start) -> dict:
    routes, i = problem(name)[1], start_pose(name, start)
    last = (routes.slice == len(routes.slices) - 1) & (routes.ratio >= paths.MIN_RATIO)
    return {"path": name, "start": start, "kind": paths.KINDS[routes.kind[i]], "k_start": routes.k[i], "alignment_start": routes.a[i],
            "ratio_start": routes.ratio[i], "magnet_start_mm": 1e3 * routes.position[i], "k_best_end": routes.k[last].max(),
            "poses_on_map": len(routes.k)}


# ---------------------------------------------------------------------------
# The runs
# ---------------------------------------------------------------------------
KEEP = ("z", "tip_mm", "error_mm", "k", "stiffness_ratio", "alignment", "wall_mN", "magnet_mm", "dipole", "snaps", "events", "history", "cut",
        "path_steps", "seconds_per_step", "belief", "estimates", "truth")


def kept(log) -> dict:
    """What goes into the file: everything but the shapes, of which one in 48 steps is enough to draw."""
    return {**{key: log[key] for key in KEEP if key in log}, "beam_mm": log["beam_mm"][::48], "u": log["u"][::48]}


def save(file: Path, data) -> None:
    plain = lambda x: x.tolist() if isinstance(x, (np.ndarray, np.generic)) else str(x)
    short = json.loads(json.dumps(data, default=plain), parse_float=lambda s: float(f"{float(s):.7g}"))
    file.parent.mkdir(parents=True, exist_ok=True)
    fresh = file.with_suffix(".part")
    fresh.write_text(json.dumps(short))
    fresh.replace(file)


def attempt(run):
    """A run, or what went wrong in it: a beam without any stable shape counts as a failure of the controller, not of the study."""
    try:
        return kept(run())
    except Exception:
        ms.BELIEF = ms.Belief(paths.MODEL)
        return {"failed": traceback.format_exc()[-600:]}


def label(*parts) -> str:
    return " ".join(str(p) for p in parts).replace("(", "").replace(")", "").replace("'", "").replace(",", "")


def compare(job) -> str:
    name, start = job
    file = FOLDER / "compare" / f"{label(name, start)}.json"
    if file.exists():
        return f"{file.stem}: there already"
    _, routes, values, task = problem(name)
    if start_pose(name, start) is None:
        save(file, {"path": name, "start": start, "none": "there is no such pose at the start of this path"})
        return f"{file.stem}: no such pose"
    z0, u0, plans, local, costs, seconds = first_plans(name, start)
    runs = {c: attempt(lambda: ms.simulate(ms.make_controller(c, task, z0, u0, routes, values, plans, local), task, ms.Beam(z0, u0))) for c in ms.CONTROLLERS}
    save(file, {**describe_start(name, start), "plans": {b.name: b.cost for b in plans}, "local_plan": local.cost, "map_costs": costs,
                "planning_seconds": seconds, "runs": runs})
    return f"{file.stem}: " + ", ".join(f"{c} {one_line(r)}" for c, r in runs.items())


RESTARTS = 20                                            # they take about as long as the plans from the map


def random_guess(rng, path, task, z0, u0) -> ms.Branch | None:
    """The magnet goes round the head to a random place near it and turns to a random direction, while the inner catheter is fed along
    the path and the outer one to a random length. None if the arm or the beam cannot do that."""
    def between(a, b, part):
        """The direction that far on the way from a to b."""
        angle = np.arccos(np.clip(a @ b, -1.0, 1.0))
        return a if angle < 1e-6 else (np.sin((1.0 - part) * angle) * a + np.sin(part * angle) * b) / np.sin(angle)

    reach = ms.SEMI_AXES + paths.HEAD.clearance + 0.005
    T, m, _, _ = ms.magnet(z0[:6])
    place = (ms.to_local(T[:3, 3]) - ms.CENTRE) / reach
    height, dipole = np.linalg.norm(place), ms.AXES @ m / np.linalg.norm(m)
    while True:
        goal, turned = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 3)))
        end = ms.CENTRE + reach * goal
        if end[2] > paths.LOWEST_M and np.linalg.norm(end) > ms.mpc.R_KEEPOUT_M:
            break
    outer = rng.uniform(ms.Z_MIN[7], min(ms.Z_MAX[7], z0[6] + path.length - 0.005))
    times, q, Z = task.stage_times(0), z0[:6], []
    for step in np.minimum(times, path.steps):
        part = step / path.steps
        q = ms.joints_near(q, ms.CENTRE + reach * between(place / height, goal, part) * (height + (1.0 - height) * part), between(dipole, turned, part))
        if q is None:
            return None
        Z.append(np.r_[q, z0[6] + path.travelled[step], z0[7] + part * (outer - z0[7])])
    stages, u = [], u0
    for z in ms.mb.within_speed(np.clip(Z, ms.Z_MIN, ms.Z_MAX), z0, np.diff(np.r_[0, times]).astype(float)):
        stages.append(ms.evaluate((z, u, task.head, None)))
        u = u if stages[-1] is None else stages[-1].u
    solved = np.array([s is not None for s in stages])
    return ms.Branch(None, times[solved], [s for s in stages if s is not None]) if solved[-1] else None


def restarts(job) -> str:
    name, start = job
    file = FOLDER / "restarts" / f"{label(name, start)}.json"
    if file.exists():
        return f"{file.stem}: there already"
    path, _, _, task = problem(name)
    if start_pose(name, start) is None:
        return f"{file.stem}: no such pose"
    z0, u0, plans, local, _, seconds = first_plans(name, start)
    rng, found, usual = np.random.default_rng(0), [], local.cost if ms.usable(local) else np.inf
    for _ in range(RESTARTS):
        clock, cost = time.process_time(), np.inf
        guess = random_guess(rng, path, task, z0, u0)
        if guess is not None:
            plan = ms.settle(guess, 0, z0, u0, np.zeros(8), task, ms.PLAN_ITERATIONS, min([usual, *(f["cost"] for f in found)]))
            cost = plan.cost if ms.usable(plan) else np.inf
        found.append({"cost": cost, "seconds": time.process_time() - clock})
    save(file, {**describe_start(name, start), "map": plans[0].cost if ms.usable(plans[0]) else np.inf, "local_plan": usual, "map_seconds": seconds, "restarts": found})
    return f"{file.stem}: map {plans[0].cost:.2f}, local {usual:.2f}, best restart {min(f['cost'] for f in found):.2f}"


WEIGHTS = (0.25, 4.0)                                    # of stability in the cost, times the usual one


def set_stability_weight(factor) -> None:
    for module in (paths.hm, ms.mb, ms):
        module.STABILITY_WEIGHT = factor * USUAL_WEIGHT
    problem.cache_clear()                                                  # the routes contain it too


def weights(job) -> str:
    name, start, factor = job
    file = FOLDER / "weights" / f"{label(name, start, factor)}.json"
    if file.exists():
        return f"{file.stem}: there already"
    i = start_pose(name, start)
    if i is None or "repel" not in paths.KINDS[problem(name)[1].kind[i]]:
        return f"{file.stem}: no start in repulsion"
    usual = first_plans(name, start)[2][0]
    set_stability_weight(factor)
    try:
        _, routes, values, task = problem(name)
        z0, u0 = ms.start_state(routes, i)
        new = ms.first_plans(routes, values, z0, u0, task)[0][0]
    finally:
        set_stability_weight(1.0)
    ends = {which: {"k": np.exp(b.stages[-1].log_k), "alignment": b.stages[-1].a, "usable": ms.usable(b), "name": b.name}
            for which, b in (("usual", usual), ("new", new))}
    save(file, {**describe_start(name, start), "factor": factor, **ends, "same": ms.same_solution(usual, new)})
    return f"{file.stem}: tip held with {1e3 * ends['new']['k']:.0f} instead of {1e3 * ends['usual']['k']:.0f} mN/m at the end"


def one_line(run) -> str:
    if "failed" in run:
        return "failed"
    return f"{1e3 * run['k'][-1]:.0f} mN/m, {max(run['error_mm'][ms.SETTLED:]):.2f} mm, {len(run['snaps'])} snaps"


def random_truth(n) -> ad.Truth:
    """Errors of every sort at once, drawn by a fixed rule."""
    rng = np.random.default_rng(500 + n)
    return ad.Truth(stiffness=tuple(np.exp(np.clip(rng.normal(0, 0.15, 2), -0.3, 0.3))), magnet=rng.uniform(0.92, 1.08), turn_deg=tuple(rng.uniform(-3, 3, 2)),
                    shift_mm=tuple(rng.uniform(-1, 1, 2)), slack_mm=rng.uniform(0, 5), feed_gain=rng.uniform(0.8, 1.0),
                    wall_mm=rng.uniform(-0.7, 0.7), wall_shift_mm=tuple(rng.uniform(-0.7, 0.7, 2)), friction=rng.uniform(0.05, 0.3))


PARAMETERS = dict(stiffness=(1.25, 0.85), magnet=0.9, turn_deg=(3.0, -2.0), shift_mm=(1.0, -1.0))
FEED = dict(slack_mm=4.0, feed_gain=0.85)
WALLS = dict(wall_mm=-0.5, wall_shift_mm=(0.7, -0.4), friction=0.2)      # here, `wall_mm` is the error of the radius on the image
TRUTHS = {"parameters": ad.Truth(**PARAMETERS), "feed": ad.Truth(**FEED), "walls": ad.Truth(**WALLS), "all errors": ad.Truth(**PARAMETERS, **FEED, **WALLS),
          "softer": ad.Truth(stiffness=(0.8, 0.8)), **{f"random {n}": random_truth(n) for n in range(12)}}


APART = ("stiffest", "apart")


def adapt_cases() -> list[tuple]:
    """(set, path, start, truth, whether the vessel is in the controller's model)."""
    both = lambda truth: (False, True) if TRUTHS[truth].wall_mm is not None else (False,)
    designed = [("designed", p.name, APART, t, known) for p in paths.DESIGNED for t in ("parameters", "feed", "walls", "all errors") for known in both(t)]
    drawn = [("random", f"random {n}", APART, f"random {n}", known) for n in range(12) for known in (False, True)]
    softer = [("softer", p.name, (kind, 0, "apart"), "softer", False) for p in paths.DESIGNED for kind in (3, 4, 5)]
    return designed + drawn + softer


def adapt_file(case, level) -> Path:
    group, name, start, truth, known = case
    return FOLDER / "adapt" / f"{label(group, name, start, truth, 'vessel known' if known else 'free model', level)}.json"


def set_up(case):
    """What the controller starts from: its model, the start state and its plans; and what the beam is really like."""
    _, name, start, truth, known = case
    path, truth = PATHS[name], TRUTHS[truth]
    z0, u0, plans, *_ = first_plans(name, start)
    radius, inside = vessel_plans(name, start) if truth.wall_mm is not None else (None, None)
    base = ad.assumed(path, radius if known else None)
    if known:
        ms.BELIEF = ms.Belief(base)
        plans = [unpack(p, z0, problem(name)[3]) for p in inside]
        ms.BELIEF = ms.Belief(paths.MODEL)
    return base, z0, u0, plans, truth if radius is None else replace(truth, wall_mm=radius + truth.wall_mm)


def adapt(job) -> str:
    case, level = job
    group, name, start, truth, known = case
    file = adapt_file(case, level)
    if file.exists():
        return f"{file.stem}: there already"
    path, routes, values, task = problem(name)
    if start_pose(name, start) is None:
        return f"{file.stem}: no such pose"
    base, z0, u0, plans, real = set_up(case)
    run = attempt(lambda: ad.simulate(level, real, path, task, z0, u0, routes, values, plans, base))
    save(file, {**describe_start(name, start), "set": group, "truth_name": truth, "vessel_known": known, "level": level, "run": run})
    return f"{file.stem}: {one_line(run)}"


def replay(case) -> str:
    """Every level on the run that "parameters + offset" controlled."""
    group, name, start, truth, known = case
    file, source = adapt_file(case, "replay"), adapt_file(case, "parameters + offset")
    if file.exists() or not source.exists():
        return f"{file.stem}: " + ("there already" if file.exists() else "no run")
    run = json.loads(source.read_text())["run"]
    if "failed" in run:
        return f"{file.stem}: its run failed"
    base, z0, u0, _, real = set_up(case)
    save(file, {"path": name, "set": group, "truth_name": truth, "vessel_known": known, "ahead": ad.AHEAD,
                "levels": {level: ad.replay(level, run, real, PATHS[name], base, z0, u0) for level in LEVELS}})
    return f"{file.stem}: done"


def prepare(job) -> str:
    name, start, walls = job
    if start_pose(name, start) is None:
        return f"{label(name, start)}: no such pose"
    first_plans(name, start)
    return f"plans for {label(name, start)}" + (f", inside a vessel of {vessel_plans(name, start)[0]:g} mm" if walls else "")


# ---------------------------------------------------------------------------
def main() -> None:
    chosen = [a for a in sys.argv[1:] if not a.isdigit()] or ["compare", "restarts", "weights", "adapt"]
    workers = next((int(a) for a in sys.argv[1:] if a.isdigit()), max(1, (os.cpu_count() or 2) - 2))
    clock = time.time()

    def run(what, jobs):
        with Pool(workers) as pool:                                        # a new pool, so that no worker keeps the map of another path
            for n, line in enumerate(pool.imap_unordered(what, jobs, chunksize=1), 1):
                print(f"[{time.time() - clock:5.0f} s, {n}/{len(jobs)}] {line}", flush=True)

    run(make_map_job, list(PATHS))
    jobs = [(p.name, s) for p in paths.DESIGNED for s in ("stiffest", *((kind, n) for n in range(2) for kind in range(6)))]
    jobs += [(f"random {i}", s) for i in range(RANDOM_PATHS) for s in ("stiffest", ("any", 0), ("any", 1))]
    if "compare" in chosen:
        run(compare, jobs)
    if "restarts" in chosen:
        run(restarts, jobs)
    if "weights" in chosen:
        run(weights, [(*job, factor) for job in jobs for factor in WEIGHTS])
    if "adapt" in chosen:
        cases = adapt_cases()
        run(prepare, sorted({(name, start, truth != "softer") for _, name, start, truth, _ in cases}, key=str))
        run(adapt, [(case, level) for case in cases for level in LEVELS])
        run(replay, cases)
    print(f"Results are in {FOLDER}")


def make_map_job(name) -> str:
    make_map(name)
    return f"map of {name}: {len(problem(name)[1].k)} poses that the robot can reach"


if __name__ == "__main__":
    main()
