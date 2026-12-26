"""Is one plan enough for the MPC, or should it keep several? And can it find better plans while the robot moves, with the map or with random
configurations?

several  From all starts of `compare` (dual_catheter_multisolution_study.py), and with the same wait, the MPC keeps up to four plans that end in
         different ways. It brings them up to date while the robot moves, looks for new ones on the map, and changes to the cheapest.
wait     Would the other controllers with stability have been as good if they could wait? From the starts in which our tip waits, the linear MPC with
         stability and the one-start MPC with the same wait.
way      Search on the way. From the starts in repulsion, the MPC sets off with the plan that it finds without the map. A second core makes one
         candidate after the other into a plan, and a plan can be used only after the time that it took to compute. The candidates are
             random   a random place of the magnet round the head and a random direction of its dipole (the idea of random configurations)
             formula  a random place, with the direction that pulls there from the closed form of dual_catheter_two_sheets.py
             map      the cheapest way on the map from where the robot will be then
wrong    Several plans with a wrong model: the 60 cases of `adapt` (wrong beam and magnet, slack, vessel walls).
table    All of this next to the runs with one plan.

Run: python3 dual_catheter_route_search.py [several] [wait] [way] [wrong] [table] [workers]
Every run is stored as soon as it is done, and is not repeated.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

import dual_catheter_adaptive as ad
import dual_catheter_multisolution_mpc as ms
import dual_catheter_multisolution_study as st
import dual_catheter_paths as paths
from dual_catheter_head_map import AXES, to_local
from dual_catheter_paths import NaturalShape

OUT, mb = st.FOLDER / "search", ms.mb
SOURCES = ("random", "formula", "map")
WAITING = "stable linear MPC", "one-start MPC"             # the controllers of `wait`
LEAD = 48                                                # steps ahead of the robot from which a candidate starts
LEARNS, WRONG_LOST_MM = "parameters + offset", 5.0       # what the MPC learns in `wrong`, and the error from which that study calls the tip lost
FIRM, LOST_MM = 0.9, 1.0                                 # as in the paper: within 10 % of the firmest final pose; and lost above this error or after a snap


# ---------------------------------------------------------------------------
# From a rough motion to a plan
# ---------------------------------------------------------------------------
def exact(Z, strains, times, now, z, task) -> ms.Branch | None:
    """A rough motion as a branch: at each stage the dipole and the inner length are corrected so that the tip is on its path, as far as the speed
    limits allow it."""
    goals, last, better = to_local(task.reference(times)), strains[0], []
    for n, stage in enumerate(Z):
        T, m, _, _ = ms.magnet(stage[:6])
        place, d = to_local(T[:3, 3]), AXES @ m / np.linalg.norm(m)
        for u in (strains[n], last):
            if (pose := paths.hold_tip(place, d, stage[6], stage[7], u, goals[n], 12)) is not None:
                break
        q = None if pose is None else ms.joints_near(stage[:6], place, pose[0])
        if q is not None:
            stage, last = np.r_[q, pose[1], stage[7]], pose[2].u
            strains[n] = last
        better.append(stage)
    Z = mb.within_speed(np.clip(better, ms.Z_MIN, ms.Z_MAX), z, np.diff(np.r_[now, times]).astype(float))
    stages = [ms.evaluate((s, u, task.head, None)) for s, u in zip(Z, strains)]
    solved = np.array([s is not None for s in stages])
    return ms.Branch(None, times[solved], [s for s in stages if s is not None]) if solved[-1] else None


def improved(branch, now, z, u, v_prev, task, best=np.inf, other=None) -> ms.Branch | None:
    """The branch after SQP, if it is a plan within the limits. Its name tells the kind of its last pose."""
    if branch is None:
        return None
    branch = ms.settle(branch, now, z, u, v_prev, task, ms.PLAN_ITERATIONS, best)
    if not ms.usable(branch, other):
        return None
    end = branch.stages[-1]
    branch.name = paths.KINDS[int(paths.kind_of(to_local(end.pose[:3, 3]), end.a))]
    return branch


def from_map(routes, values, now, z, u, a, v_prev, task, best, other) -> ms.Branch | None:
    """The cheapest way on the map as a plan."""
    for _, route in list(ms.look_up(routes, values, now, z, a).values())[:1]:
        motion, strains = ms.along_route(routes, route, now, z, u)
        times = task.stage_times(now)
        pick = np.minimum(times - now, len(motion) - 1)
        return improved(exact(np.clip(motion[pick], ms.Z_MIN, ms.Z_MAX), strains[pick].copy(), times, now, z, task), now, z, u, v_prev, task, best, other)
    return None


def between(a, b, part) -> np.ndarray:
    """The direction that far on the way from a to b."""
    angle = np.arccos(np.clip(a @ b, -1.0, 1.0))
    return a if angle < 1e-6 else (np.sin((1.0 - part) * angle) * a + np.sin(part * angle) * b) / np.sin(angle)


def random_way(rng, path, task, now, z, u, closed_form) -> ms.Branch | None:
    """As ms.random_guess, but from any time on. With `closed_form` the last dipole is the one that pulls from there, and the motion is made exact."""
    reach, target = ms.SEMI_AXES + ms.HEAD.clearance + 0.005, path.point([path.length])[0]
    T, m, _, _ = ms.magnet(z[:6])
    place, dipole = (to_local(T[:3, 3]) - ms.CENTRE) / reach, AXES @ m / np.linalg.norm(m)
    height = np.linalg.norm(place)
    while True:
        goal, turned = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 3)))
        end = ms.CENTRE + reach * goal
        if end[2] > ms.LOWEST_M and np.linalg.norm(end) > ms.mpc.R_KEEPOUT_M:
            break
    outer = rng.uniform(ms.Z_MIN[7], min(ms.Z_MAX[7], np.linalg.norm(target) - 0.005))
    if closed_form:
        ways, share, _, _ = NaturalShape(target, outer).two_ways(end)
        if share[0] >= 1.0:                                                # the magnet is too weak there
            return None
        turned = ways[0, 0]
    times, q, Z = task.stage_times(now), z[:6], []
    for step in np.minimum(times, path.steps):
        part = (step - now) / (path.steps - now)
        q = ms.joints_near(q, ms.CENTRE + reach * between(place / height, goal, part) * (height + (1.0 - height) * part), between(dipole, turned, part))
        if q is None:
            return None
        Z.append(np.r_[q, z[6] + path.travelled[step] - path.travelled[now], z[7] + part * (outer - z[7])])
    Z, stages = mb.within_speed(np.clip(Z, ms.Z_MIN, ms.Z_MAX), z, np.diff(np.r_[now, times]).astype(float)), []
    for stage in Z:
        stages.append(ms.evaluate((stage, u, task.head, None)))
        u = u if stages[-1] is None else stages[-1].u
    solved = np.array([s is not None for s in stages])
    if closed_form:
        return exact(Z, [u if s is None else s.u for s in stages], times, now, z, task)
    return ms.Branch(None, times[solved], [s for s in stages if s is not None]) if solved[-1] else None


# ---------------------------------------------------------------------------
# The studies
# ---------------------------------------------------------------------------
class Searcher(ms.NonlinearController):
    """The MPC with a second core that makes one candidate after the other into a plan while the robot moves."""

    def __init__(self, source, path, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.source, self.path, self.rng, self.free, self.tried, self.made = source, path, np.random.default_rng(0), 0, 0, 0

    def new_branches(self, now, z, u, others) -> list:
        start = now + LEAD
        if now < self.free or start >= self.task.path_steps:
            return []
        known, Z = np.r_[now, self.active.times], np.vstack([z, [s.z for s in self.active.stages]])
        ahead = np.array([np.interp(start, known, column) for column in Z.T])                       # where the robot will be when the plan is ready
        nearest = self.active.stages[int(np.argmin(np.abs(self.active.times - start)))]
        here, clock = ms.evaluate((ahead, nearest.start, self.task.head, None)), time.process_time()
        if here is None:
            return []
        rest = self.v_prev, self.task, self.active.cost, self.active
        if self.source == "map":
            plan = from_map(self.routes, self.values, start, ahead, here.u, here.a, *rest)
        else:
            plan = improved(random_way(self.rng, self.path, self.task, start, ahead, here.u, self.source == "formula"), start, ahead, here.u, *rest)
        self.free = now + int(np.ceil((time.process_time() - clock) / 0.1))
        self.tried, self.made = self.tried + 1, self.made + (plan is not None)
        if plan is not None:
            self.waiting.append((max(start, self.free), plan))
        return []


def starts() -> list[dict]:
    return [json.loads(f.read_text()) | {"name": f.stem} for f in sorted((st.FOLDER / "compare").glob("*.json"))]


def start_of(data):
    return data["start"] if isinstance(data["start"], str) else tuple(data["start"])


def run_several(name) -> str:
    file, data = OUT / "several" / f"{name}.json", json.loads((st.FOLDER / "compare" / f"{name}.json").read_text())
    if file.exists() or data["plan"] is None:
        return ""
    s, plans = st.first_plans(data["path"], start_of(data)), st.several_plans(data["path"], start_of(data))
    _, routes, values, task = st.problem(data["path"], s.wait)
    run = st.attempt(lambda: ms.simulate(ms.NonlinearController(task, s.z0, s.u0, plans, routes, values), task, ms.Beam(s.z0, s.u0)))
    st.save(file, dict(name=name, plans={p.name: p.cost for p in plans}, run=run))
    return f"{name}: {len(plans)} plans, " + st.one_line(run)


def run_wait(job) -> str:
    name, controller = job
    file, data = OUT / "wait" / f"{controller} {name}.json", json.loads((st.FOLDER / "compare" / f"{name}.json").read_text())
    if file.exists():
        return ""
    s = st.first_plans(data["path"], start_of(data))
    path = replace(st.PATHS[data["path"]], wait=s.wait)
    task = ms.make_task(path)
    plan = ms.local_plan(s.z0, s.u0, task) if controller == "one-start MPC" else None
    run = st.attempt(lambda: ms.simulate(ms.make_controller(controller, task, s.z0, s.u0, plan), task, ms.Beam(s.z0, s.u0)))
    st.save(file, dict(name=name, controller=controller, wait=s.wait, run=run))
    return f"{name}, {controller} after {0.1 * s.wait:.1f} s: " + st.one_line(run)


def run_way(job) -> str:
    name, source = job
    file, data = OUT / "way" / f"{source} {name}.json", json.loads((st.FOLDER / "compare" / f"{name}.json").read_text())
    if file.exists():
        return ""
    s, (path, routes, values, task) = st.first_plans(data["path"], start_of(data)), st.problem(data["path"])
    controller = Searcher(source, path, task, s.z0, s.u0, [s.local], routes, values)
    run = st.attempt(lambda: ms.simulate(controller, task, ms.Beam(s.z0, s.u0)))
    st.save(file, dict(name=name, source=source, tried=controller.tried, made=controller.made, run=run))
    return f"{name}, {source}: {controller.made} plans from {controller.tried} candidates, " + st.one_line(run)


def run_wrong(case) -> str:
    file = OUT / "wrong" / st.adapt_file(case, LEARNS).name
    if file.exists():
        return ""
    _, name, start, truth, known = case
    path, base, z0, u0, _, real = st.set_up(case)
    _, routes, values, task = st.problem(name, path.wait)
    plans = st.several_plans(name, start)
    if known:
        ms.BELIEF = ms.Belief(base)
        plans = [st.unpack(p, z0, task) for p in st.vessel_plans(name, start)[1]]
        ms.BELIEF = ms.Belief(paths.MODEL)
    run = st.attempt(lambda: ad.simulate(LEARNS, real, path, task, z0, u0, plans, base, routes, values))
    st.save(file, dict(name=file.stem, vessel=st.TRUTHS[truth].wall_mm is not None, plans=len(plans), run=run))
    return f"{file.stem}: {len(plans)} plans, " + st.one_line(run)


def table_wrong() -> None:
    files = sorted((OUT / "wrong").glob("*.json"))
    pairs = [(json.loads(f.read_text()), json.loads((st.FOLDER / "adapt" / f.name).read_text())["run"]) for f in files]
    failed = sum("failed" in run or "failed" in more["run"] for more, run in pairs)
    print(f"{len(pairs)} cases with a wrong model ({failed} without a result), one plan against several and the map on the way")
    for label, vessel in (("without a vessel", False), ("in a vessel", True)):
        some = [(run, more["run"]) for more, run in pairs if more["vessel"] == vessel and "failed" not in run and "failed" not in more["run"]]
        for name, runs in (("one plan", [r[0] for r in some]), ("several", [r[1] for r in some])):
            error = np.array([max(r["error_mm"][ms.SETTLED:]) for r in runs])
            print(f"   {label:17s} {name:10s} {len(runs)} runs, lost {np.sum(error > WRONG_LOST_MM)}, largest error {error.max():.2f} mm (median {np.median(error):.2f}), runs with a snap "
                  f"{sum(bool(r['snaps']) for r in runs)}, with a change of plan {sum(bool(r['events']) for r in runs)}")
        ratio = np.array([one["k"][-1] / max(more["k"][-1], 1e-9) for one, more in some if max(one["k"][-1], more["k"][-1]) > 1e-4])
        print(f"   {label:17s} last tip stiffness, one plan / several: median {np.median(ratio):.2f}, over 10 % softer in {np.sum(ratio < 0.9)}, over 10 % firmer in {np.sum(ratio > 1.1)} of {len(ratio)}")


def outcome(run, best) -> tuple[bool, bool, float]:
    """Whether the tip is lost, whether it is held firmly at the end, and the last stiffness over that of the firmest pose there."""
    if "failed" in run:
        return True, False, 0.0
    lost = len(run["snaps"]) > 0 or max(run["error_mm"][ms.SETTLED:]) > LOST_MM
    return lost, not lost and run["k"][-1] >= FIRM * best, run["k"][-1] / best


def table() -> None:
    data, read = starts(), lambda *parts: json.loads(OUT.joinpath(*parts).read_text()) if OUT.joinpath(*parts).exists() else None
    best = {d["name"]: max([r["k"][-1] for r in d["runs"].values() if "failed" not in r and not outcome(r, 1.0)[0]], default=d["k_best_end"]) for d in data}
    for label, some in (("starts in repulsion", [d for d in data if d["alignment_start"] < 0]), ("other starts", [d for d in data if d["alignment_start"] >= 0])):
        print(f"{len(some)} {label}")
        if not some:
            continue
        methods, extra = {"the plan made without the map": [d["runs"]["one-start MPC"] for d in some]}, {}
        for source in SOURCES:
            files = [f for d in some if (f := read("way", f"{source} {d['name']}.json"))]
            if files:
                methods[f"the same, {source} on the way"] = [f["run"] for f in files]
                extra[f"the same, {source} on the way"] = f"; {sum(f['made'] for f in files)} plans from {sum(f['tried'] for f in files)} candidates"
        methods["one plan"] = [d["runs"]["multi-solution MPC"] for d in some]
        waits = [0.1 * d["wait"] for d in some if d["wait"]]
        extra["one plan"] = f"; the tip waits in {len(waits)}" + (f", {min(waits):.1f} to {max(waits):.1f} s" if waits else "")
        files = [read("several", f"{d['name']}.json") for d in some]
        if any(files):
            methods["several plans"] = [f["run"] if f else {"failed": "no plan"} for f in files]
            extra["several plans"] = f"; {np.mean([len(f['plans']) for f in files if f]):.1f} plans at the start (mean)"
        for c in WAITING:
            files = [f for d in some if (f := read("wait", f"{c} {d['name']}.json"))]
            if files:
                there = {f["name"]: f["run"] for f in files}
                methods[f"{c}, may wait"] = [there.get(d["name"], d["runs"][c]) for d in some]
        for method, runs in methods.items():
            result = [outcome(r, best[d["name"]]) for r, d in zip(runs, some)]
            last = np.array([r[2] for r in result])
            print(f"   {method:32s} firm at the end {sum(r[1] for r in result):2d}, lost {sum(r[0] for r in result):2d}, last k / best: median {np.median(last):.2f}, least {last.min():.2f}; "
                  f"changes of plan in {sum(bool(r.get('events')) for r in runs)} runs{extra.get(method, '')}")


def main() -> None:
    workers, clock = next((int(a) for a in sys.argv[1:] if a.isdigit()), 12), time.perf_counter()
    data = starts()
    jobs = {"several": (run_several, [d["name"] for d in data]), "wait": (run_wait, [(d["name"], c) for d in data if d["wait"] for c in WAITING]),
            "way": (run_way, [(d["name"], source) for d in data if d["alignment_start"] < 0 for source in SOURCES]), "wrong": (run_wrong, st.adapt_cases())}
    with Pool(workers) as pool:
        for part in [a for a in sys.argv[1:] if a in jobs]:
            run, some = jobs[part]
            [print(f"[{time.perf_counter() - clock:.0f} s] {text}", flush=True) for text in pool.imap_unordered(run, some) if text]
    if "table" in sys.argv:
        table()
        if any((OUT / "wrong").glob("*.json")):
            table_wrong()


if __name__ == "__main__":
    main()
