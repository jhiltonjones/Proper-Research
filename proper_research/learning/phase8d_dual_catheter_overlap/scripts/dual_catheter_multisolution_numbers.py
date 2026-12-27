"""The numbers in the paper and in the guides, worked out from the results of the studies.

    python3 dual_catheter_multisolution_numbers.py [comparison unseen restarts weights tuned snaps learning elsewhere checks contact]

comparison   how often each controller loses the tip, and how firmly the tip is held at the end
unseen       the same for the starts that had not been used when the controller was made
restarts     random first guesses instead of the map
weights      stability counts four times less or more
tuned        stability counts more for the linear MPC that knows about it
snaps        what a stronger magnet does, and what comes before a snap
learning     what each level of learning brings
elsewhere    predictions at poses where the robot has never been
checks       the closed loops again with the model in Python, and the limits of the robot (1 minute)
contact      the learning with contact.py as the real wall, and the Jacobian in contact

Without a name it goes through all of them. It only reads the results; DUAL_CATHETER_SETUP chooses the magnet and the weight. Errors count from
step `SETTLED` (1.6 s) on, because the tip of a beam that is not the modelled one can start several mm off its path.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from scipy.stats import binomtest, wilcoxon

import dual_catheter_analytic as an
import dual_catheter_fast as fast
import dual_catheter_head_map as hm
import dual_catheter_multibranch_mpc as mb
from dual_catheter_multisolution_mpc import ALONG_TOOL, CONTROLLERS, LOCAL, LOWEST_M, REGRASP, SETTLED, STEP_LIMIT
from dual_catheter_multisolution_study import FOLDER, LEVELS

ONE_START, OURS = CONTROLLERS[-2:]
BEST_LEVEL = "parameters + offset"
LOST_MM, FAR_MM = 1.0, 5.0                               # from here on the tip counts as lost: with a perfect model, and with a beam that differs from it
CLOSE_M = 0.003 - 1e-5                                   # tips closer than 3 mm
TOUCHES_MN = 0.05                                        # push of the walls from which the beam counts as touching them
GROUPS = "no vessel", "vessel not in the model", "vessel in the model"


# ---------------------------------------------------------------------------
# What all parts need
# ---------------------------------------------------------------------------
def results(study) -> dict:
    return {f.stem: json.loads(f.read_text()) for f in sorted((FOLDER / study).glob("*.json"))}


def errors(run, until=None) -> np.ndarray:
    return np.array(run["error_mm"][SETTLED:until])


def moving(run) -> float:
    """Tip error (rms, mm) until the path ends; a large number if the run could not be finished."""
    return 30.0 if "failed" in run else float(np.sqrt(np.mean(errors(run, run["path_steps"]) ** 2)))


def snapped(run) -> bool:
    """A jump in the first step does not count: there, a beam that is not the modelled one takes its own shape."""
    return "failed" not in run and any(s["step"] > 0 for s in run["snaps"])


def lowest(run) -> float:
    return min(run["stiffness_ratio"][SETTLED:])


def spread(values, shares=(50, 95, 100), digits=0) -> str:
    return " / ".join(f"{x:.{digits}f}" for x in np.percentile(np.asarray(values, float), shares))


def names(some) -> str:
    return ", ".join(some) or "none"


def compared(a, b) -> str:
    """In how many pairs b is smaller than a, and how likely that is by chance."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    chance = wilcoxon(np.log(a), np.log(b)).pvalue
    return f"smaller in {np.sum(b < a)} of {len(a)}, by {100 * (1 - np.median(b / a)):.0f} % (median), p = {chance:.2g}"


# ---------------------------------------------------------------------------
# Five controllers and a perfect model
# ---------------------------------------------------------------------------
def lost(run) -> bool:
    return "failed" in run or snapped(run) or errors(run).max() > LOST_MM


def closed_up(run) -> bool:
    """Whether the outer catheter is right behind the inner tip when that leaves its path. The beam can hardly bend then."""
    before = run["z"][SETTLED + int(np.argmax(errors(run) > LOST_MM)) - 1]
    return lost(run) and before[6] - before[7] < CLOSE_M


def firmest(data) -> dict:
    """The firmest end pose on each path that any controller reached."""
    best = defaultdict(float)
    for d in data.values():
        for run in d["runs"].values():
            if not lost(run):
                best[d["path"]] = max(best[d["path"]], run["k"][-1])
    return best


def turning(run, wait) -> tuple[float, float, float]:
    """When the field on the inner tip magnet last changes its sign: distance of the two tips and of the magnet from the head (mm). And the largest tip
    error while the tip waits."""
    t = int(np.flatnonzero(np.diff(np.sign(run["alignment"])))[-1]) + 1
    away = fast.head_distance(np.array(hm.HEAD.centre), np.array(hm.HEAD.semi_axes), 1e-3 * np.array(run["magnet_mm"][t]))[0]
    return 1e3 * (run["z"][t][6] - run["z"][t][7]), 1e3 * away, max(run["error_mm"][:wait])


def comparison(study="compare") -> None:
    data = results(study)
    controllers = [c for c in CONTROLLERS if c in next(iter(data.values()))["runs"]]
    best, pushed = firmest(data), [name for name, d in data.items() if d["alignment_start"] < 0]
    poses, waits = [d["poses_on_map"] for d in data.values()], {n: 0.1 * d["wait"] for n, d in data.items() if d["wait"]}
    print(f"{len(data)} starts on {len(best)} paths, {len(pushed)} of them with the tip repelled; {min(poses)} to {max(poses)} poses on a map")
    print(f"  {OURS}: the tip waits in {len(waits)}" + (f", {min(waits.values()):.1f} to {max(waits.values()):.1f} s" if waits else "") + f"; no plan at all in "
          f"{sum(d['plan'] is None for d in data.values())}; planning takes {spread([d['planning_seconds'] for d in data.values()], digits=1)} s, for the local plan alone "
          f"{spread([d['local_seconds'] for d in data.values()], digits=1)} s")
    from_map = [{plan: c for plan, c in d["costs"].items() if plan not in (LOCAL, REGRASP)} for d in data.values()]
    local, mapped = np.array([d["costs"].get(LOCAL, np.inf) for d in data.values()]), np.array([min(some.values(), default=np.inf) for some in from_map])
    both, regrasped = np.isfinite(local) & np.isfinite(mapped), [d for d in data.values() if d["plan"] == REGRASP]
    print(f"  its plan is the local one in {sum(d['plan'] == LOCAL for d in data.values())}, one from the map in {sum(d['plan'] in some for d, some in zip(data.values(), from_map))}, a regrasp in "
          f"{len(regrasped)} ({sum(len(d['costs']) == 1 for d in regrasped)} of them without any other plan). Usable: both of the first two in {both.sum()}, only the local one in "
          f"{np.sum(np.isfinite(local) & ~both)}, only that from the map in {np.sum(np.isfinite(mapped) & ~both)}. Where both are, the one from the map costs over 2 % less in "
          f"{np.sum(mapped[both] < 0.98 * local[both])}, over 2 % more in {np.sum(local[both] < 0.98 * mapped[both])}, over 10 % less in {np.sum(mapped[both] < 0.9 * local[both])}")
    if regrasped:
        turned = sorted((turning(d["runs"][OURS], d["wait"]) for d in regrasped), key=lambda t: t[1])
        print(f"  regrasps: when the field on the inner tip magnet changes its sign, the tips are {min(t[0] for t in turned):.1f} to {max(t[0] for t in turned):.1f} mm apart and the magnet is "
              f"{', '.join(f'{t[1]:.0f}' for t in turned)} mm from the head; tip error while waiting up to {max(t[2] for t in turned):.3f} mm")
    runs = {c: {name: d["runs"][c] for name, d in data.items()} for c in controllers}
    share = lambda name, run: 0.0 if lost(run) else run["k"][-1] / best[data[name]["path"]]             # of the firmest end pose
    for c, some in runs.items():
        done = [r for r in some.values() if "failed" not in r]
        gaps = np.concatenate([np.array(r["z"])[:, 6] - np.array(r["z"])[:, 7] for r in done])
        seconds, held = np.concatenate([r["seconds_per_step"]["main"] for r in done]), {n: r for n, r in some.items() if not lost(r)}
        print(f"  {c:20s} lost or snapped {sum(map(lost, some.values())):2d} (snapped {sum(map(snapped, done))}; pushed at the start {sum(lost(some[n]) for n in pushed)}; "
              f"starts where the tip has to wait {sum(lost(some[n]) for n in waits)}) | within 10 % of the firmest {sum(share(n, r) >= 0.9 for n, r in some.items()):2d} "
              f"(pushed at the start {sum(share(n, some[n]) >= 0.9 for n in pushed)}) | from push to pull {sum(not lost(some[n]) and some[n]['alignment'][-1] > 0.5 for n in pushed):2d}")
        print(f"  {'':20s} last tip stiffness of the others: median {1e3 * np.median([r['k'][-1] for r in held.values()]):.0f} mN/m, {100 * np.median([share(n, r) for n, r in held.items()]):.0f} % "
              f"of the firmest; tip error {np.mean([errors(r).mean() for r in held.values()]):.3f} mm (mean), largest of a run {spread([errors(r).max() for r in held.values()], digits=2)} mm; "
              f"lowest ratio on the way {np.min([lowest(r) for r in held.values()]):.2f}, median {np.median([lowest(r) for r in held.values()]):.2f}")
        stuck = [r for r in done if closed_up(r)]
        print(f"  {'':20s} tips closer than 3 mm {100 * np.mean(gaps < CLOSE_M):.1f} % of the time; lost there {len(stuck)}, of them still off at the end "
              f"{sum(r['error_mm'][-1] > LOST_MM for r in stuck)} | step {spread(1e3 * seconds)} ms")

    ours = runs[OURS]
    for c in controllers[:-1]:
        both = [n for n in data if not lost(ours[n]) and not lost(runs[c][n])]
        gain = np.array([ours[n]["k"][-1] / runs[c][n]["k"][-1] for n in both])
        only = sum(lost(runs[c][n]) and not lost(ours[n]) for n in data), sum(lost(ours[n]) and not lost(runs[c][n]) for n in data)
        chance = f" (p = {binomtest(only[0], sum(only)).pvalue:.1g})" if sum(only) else ""
        print(f"  against {c}: only that one loses the tip in {only[0]}, only ours in {only[1]}{chance}. Where none does ({len(both)}), ours ends firmer by a factor of {np.median(gain):.2f} "
              f"(median), over 10 % firmer in {np.sum(gain > 1.1)}, softer in {np.sum(gain < 0.9)}. The tip lost or held over 10 % softer than by ours on "
              f"{len({data[n]['path'] for n in data if lost(runs[c][n]) > lost(ours[n]) or (n in both and ours[n]['k'][-1] > 1.1 * runs[c][n]['k'][-1])})} paths, the other way round on "
              f"{len({data[n]['path'] for n in data if lost(runs[c][n]) < lost(ours[n]) or (n in both and ours[n]['k'][-1] < 0.9 * runs[c][n]['k'][-1])})}")
    soft = {n: share(n, r) for n, r in ours.items() if share(n, r) < 0.9}
    print("  ours, not within 10 % of the firmest on its path: " + names(f"{n} ({'lost' if x == 0 else f'{x:.2f} of it'})" for n, x in soft.items()))
    ends = defaultdict(list)                                               # tip stiffness and alignment of all poses that hold the tip at the end
    for some in runs.values():
        for n, r in some.items():
            if "failed" not in r and max(r["error_mm"][-40:]) < 0.2:
                ends[data[n]["path"]].append((r["k"][-1], r["alignment"][-1]))
    times = np.array([max(some)[0] / min(some)[0] for some in ends.values()])
    print(f"  firmest against softest pose that holds the tip at the end of the same path: {np.median(times):.0f} times (median), over 10 times on "
          f"{np.sum(times > 10)} paths; lowest alignment of a firmest one {min(max(some)[1] for some in ends.values()):.2f}")


def restarts() -> None:
    data = {n: d for n, d in results("restarts").items() if np.isfinite(d["ours"])}
    ours, mapped, local = (np.array([float(d[key]) for d in data.values()]) for key in ("ours", "map", "local_plan"))
    costs = np.array([[r["cost"] for r in d["restarts"]] for d in data.values()], float)
    guessed = costs.min(axis=1)
    best, gain = np.minimum(ours, guessed), {n: 100 * (1 - b / u) for n, b, u in zip(data, guessed, ours) if b < 0.98 * u}
    print(f"{len(data)} starts, the best of {costs.shape[1]} random guesses against the plan of the multi-solution MPC:\n"
          f"  over 10 % more expensive in {np.sum(guessed > 1.1 * ours)} (no plan at all in {np.sum(~np.isfinite(guessed))}); over 2 % cheaper in {len(gain)}: " + names(f"{n} ({x:.0f} %)" for n, x in gain.items()))
    print(f"  over 10 % more expensive than the cheapest of all: the local plan alone in {np.sum(local > 1.1 * best)}, the one from the map alone in {np.sum(mapped > 1.1 * best)}, the best guess alone in "
          f"{np.sum(guessed > 1.1 * best)}, ours in {np.sum(ours > 1.1 * best)}; {100 * np.mean(np.isfinite(costs)):.0f} % of the guesses lead to a plan; the guesses take "
          f"{spread([sum(r['seconds'] for r in d['restarts']) for d in data.values()])} s, the plan of the MPC {spread([d['seconds'][1] for d in data.values()], digits=1)} s, the local plan "
          f"{spread([d['seconds'][0] for d in data.values()], digits=1)} s")


def weights() -> None:
    data = results("weights").values()
    for factor in sorted({d["factor"] for d in data}):
        some = [d for d in data if d["factor"] == factor]
        both, same = [d for d in some if d["usual"] and d["new"]], sum(d["same"] for d in some)
        change = np.array([d["new"]["k"] / d["usual"]["k"] for d in both])
        softer = [d for d, x in zip(both, change) if x < 0.9]
        print(f"stability counts {factor:g} times as much: the plan ends like the usual one in {same} of {len(some)} starts (no plan in {sum(not d['new'] for d in some)}, with the usual weight in "
              f"{sum(not d['usual'] for d in some)}); last tip stiffness, new / usual: {spread(change, (0, 50, 100), 2)}; over 10 % softer in {len(softer)}: "
              + names(f"{d['path']} {d['start']} {1e3 * d['usual']['k']:.0f} -> {1e3 * d['new']['k']:.0f} mN/m" for d in softer))


# ---------------------------------------------------------------------------
def tuned() -> None:
    data, runs = results("compare"), defaultdict(dict)
    best = firmest(data)
    for name, d in results("tuned").items():
        runs[d["factor"]][name.rsplit(" ", 1)[0]] = d["run"]
    runs[1.0] = {name: d["runs"]["stable linear MPC"] for name, d in data.items()}
    for factor, some in sorted(runs.items()):
        share = [0.0 if lost(r) else r["k"][-1] / best[data[n]["path"]] for n, r in some.items()]
        print(f"  stability counts {factor:4g} times as much, {len(some)} runs: lost or snapped {sum(map(lost, some.values()))} | within 10 % of the firmest {np.sum(np.array(share) >= 0.9)} | "
              f"tip error of the others {np.mean([errors(r).mean() for r in some.values() if not lost(r)]):.3f} mm (mean), largest of a run {spread([errors(r).max() for r in some.values() if not lost(r)], digits=2)} mm")
    share = {n: max(0.0 if n not in some or lost(some[n]) else some[n]["k"][-1] / best[data[n]["path"]] for some in runs.values()) for n in data}
    print(f"  with the best of these weights chosen for every single run afterwards: lost {sum(x == 0 for x in share.values())} | within 10 % of the firmest {sum(x >= 0.9 for x in share.values())}")


# ---------------------------------------------------------------------------
# Energies
# ---------------------------------------------------------------------------
def snaps() -> None:
    data = json.loads((FOLDER / "equilibria.json").read_text())
    most = lambda places: max(len(e["stable"]) for e in places)
    print("Plans from the start: cost | tip stiffness at the start and the end, mN/m | with a magnet 0, 1, 2 and 3 times as strong | stable shapes")
    for p in data["predictions"]:
        k = {round(s["strength"], 2): f"{1e3 * s['k']:.1f}" if "k" in s else "snaps" for s in p["strength"]}
        print(f"  {p['path']:12s} {p['name']:16s} {p['cost']:6.2f} | {1e3 * p['k'][0]:.1f} -> {1e3 * p['k'][-1]:.1f} | "
              + ", ".join(k.get(float(n), "-") for n in range(4)) + f" | {most(p['places'])}")
    for r in data["runs"]:
        print(f"{r['path']}, {r['controller']}: {len(r['snaps'])} snaps, at most {most(r['places'])} stable shapes")
        if not r["snaps"]:
            continue
        first = min(r["snaps"], key=lambda s: s["step"])
        before = [e for e in r["places"] if first["step"] - 14 <= e["step"] <= first["step"]]
        one = max((e["step"] for e in before if len(e["stable"]) == 1), default=None)
        print(f"  first snap in step {first['step']}, over {first['jump_mm']:.0f} mm; one stable shape up to step {one}; then the energy that keeps the beam in its "
              "shape, nJ: " + ", ".join(f"{1e3 * e['barrier_uJ']:.2g}" for e in before if e["barrier_uJ"] is not None))


# ---------------------------------------------------------------------------
# A beam that is not the one in the model
# ---------------------------------------------------------------------------
def group_of(d) -> str:
    return GROUPS[0] if d["truth_name"] in ("parameters", "feed", "softer") else GROUPS[2 if d["vessel_known"] else 1]


def cases_of(study) -> dict:
    """(group, path, errors of the beam, start) -> level of learning -> run"""
    cases = defaultdict(dict)
    for d in results(study).values():
        if "run" in d:
            cases[group_of(d), d["path"], d["truth_name"], str(d.get("start"))][d["level"]] = d["run"]
    return cases


def learning(study="adapt", levels=LEVELS) -> None:
    cases, away = cases_of(study), lambda run: "failed" in run or bool(errors(run).max() > FAR_MM)
    groups = [g for g in GROUPS if any(key[0] == g for key in cases)]
    print(f"{len(cases)} cases. Numbers in brackets: " + ", ".join(f"{g} ({sum(key[0] == g for key in cases)})" for g in groups))
    for level in levels:
        parts = [[case[level] for key, case in cases.items() if key[0] == g] for g in groups]
        each = lambda value, digits=0: "[" + ", ".join(f"{value(p):.{digits}f}" for p in parts) + "]"
        parts_done = [[run for run in p if "failed" not in run] for p in parts]
        every, done = [run for part in parts for run in part], [run for part in parts_done for run in part]
        print(f"  {level:20s} lost {sum(map(away, every)):2d} {each(lambda p: sum(map(away, p)))} | snapped {sum(map(snapped, every))} | "
              f"tip error {each(lambda p: np.median(list(map(moving, p))), 2)} mm, most {max(errors(r).max() for r in done):.1f} | "
              f"lowest ratio [" + ", ".join(f"{min(map(lowest, p)):.2f}" for p in parts_done) + "], below 0 in " + str([sum(lowest(r) < 0 for r in p) for p in parts_done]) + " | step "
              + "; ".join(spread(1e3 * np.concatenate([r["seconds_per_step"]["main"] for r in p]), (50, 95)) for p in parts_done) + f" ms | not finished {len(every) - len(done)}")
    for a, b in (("offset", BEST_LEVEL), ("offset", "offset + dJ"), (BEST_LEVEL, "all")):
        if a in levels and b in levels:
            only = [sum(away(c[x]) and not away(c[y]) for c in cases.values()) for x, y in ((a, b), (b, a))]
            chance = f" (p = {binomtest(only[0], sum(only)).pvalue:.2g})" if sum(only) else ""
            print(f"  {a} -> {b}: only the first loses the tip in {only[0]}, only the second in {only[1]}{chance}; tip error "
                  + compared(*([moving(c[x]) for c in cases.values()] for x in (a, b))))

    best = {key: case[BEST_LEVEL] for key, case in cases.items() if "failed" not in case[BEST_LEVEL]}
    title = lambda key: f"{key[1]} ({key[0]}, {key[2]})"
    top = lambda value, some: sorted(((value(r), title(key)) for key, r in some.items()), reverse=True)
    vessels = {key: r for key, r in best.items() if key[0] != GROUPS[0]}
    push = np.concatenate([r["wall_mN"] for r in vessels.values()])
    touching = [share for r in vessels.values() if (share := np.mean(np.array(r["wall_mN"]) > TOUCHES_MN)) > 0.01]
    print(f"  {BEST_LEVEL}: {len(touching)} of {len(vessels)} runs in a vessel touch it, for {100 * np.median(touching):.0f} % of the time (median); "
          f"push {spread(push, (95, 99, 100), 1)} mN (95 %, 99 %, most)")
    print("    hardest: " + "; ".join(f"{what} {x:.0f} mN" for x, what in top(lambda r: max(r["wall_mN"]), vessels)[:3])
          + "; longest above 10 mN: " + "; ".join(f"{what} {x:.1f} s" for x, what in top(lambda r: 0.1 * np.sum(np.array(r["wall_mN"]) > 10), vessels)[:1]))
    print("    farthest off: " + "; ".join(f"{what} {x:.1f} mm" for x, what in top(lambda r: errors(r).max(), best)[:4]))
    restless = top(lambda r: 1e3 * np.abs(np.diff(np.array(r["z"])[r["path_steps"]:, 7])).sum(), best)
    print("    travel of the outer catheter while the tip is held, where it is over 20 mm: " + names(f"{what} {x:.0f} mm" for x, what in restless if x > 20))


def elsewhere() -> None:
    data = [d for d in results("adapt").values() if "levels" in d]
    kinds = {"tip stiffness, %": lambda x: 100 * abs(x["k"][0] / x["k"][1] - 1), "stiffness ratio": lambda x: abs(np.subtract(*x["stiffness_ratio"])),
             "tip, mm": lambda x: x["tip_error_mm"]}
    print("Error of the model with an offset -> with parameters and offset, median of the runs")
    for g in GROUPS:
        some = [d["levels"] for d in data if group_of(d) == g]
        there = [d for d in some if d["offset"]["elsewhere"]]
        for kind, value in kinds.items():
            a, b = (np.array([np.median(list(map(value, d[level]["elsewhere"]))) for d in there]) + 1e-9 for level in ("offset", BEST_LEVEL))
            print(f"  {g:24s} {kind:17s} {np.median(a):.3g} -> {np.median(b):.3g}; {compared(a, b)}")
        last = lambda d: np.nanmedian([p["error_mm"][-1] for p in d["ahead"] if p["error_mm"][-1] is not None])
        a, b = ([last(d[level]) for d in some] for level in ("offset", BEST_LEVEL))
        print(f"  {g:24s} {'4.8 s ahead, mm':17s} {np.median(a):.2g} -> {np.median(b):.2g}; {compared(a, b)}")


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def check_run(job) -> tuple:
    """How far the tip (mm) and the tip stiffness of a stored run are from the model in Python at every 48th step, and by how much the run breaks a
    limit of the robot at worst: distance to the head, keep-out and table (mm), and speeds (share of the limit)."""
    name, run, exact = job
    Z, off = np.array(run["z"]), [(0.0, 0.0)]
    for i, u in zip(range(0, len(Z), 48), run["u"]) if exact else ():
        r, m, _ = mb.magnet_pose(Z[i, :6])
        shape = an.solve(Z[i, 6], Z[i, 7], r, m, hm.SCENE.p0, hm.SCENE.q0, np.array(u).reshape(-1)).configuration
        S = shape.tip_strain_jacobian()[:3]
        k = 1.0 / np.linalg.eigvalsh(S @ np.linalg.solve(shape.hessian(), S.T))[-1]
        off.append((np.linalg.norm(1e3 * hm.to_local(shape.tips[0]) - run["tip_mm"][i]), abs(k / run["k"][i] - 1)))
    broken = []
    for z in Z[1:]:                                                        # some starts are a little too close to the head
        r, _, tool = mb.magnet_pose(z[:6])
        head = min(hm.HEAD.distance(hm.to_local(r - a * tool))[0] - hm.HEAD.clearance for a in ALONG_TOOL)
        broken.append((-1e3 * head, 150 - 1e3 * np.linalg.norm(r - hm.SCENE.p0), 1e3 * (LOWEST_M - hm.to_local(r)[2])))
    return name, np.max(off, axis=0), np.max(broken, axis=0), float(np.abs(np.diff(Z, axis=0) / STEP_LIMIT).max())


def checks() -> None:
    jobs = [(c, run, True) for study in ("compare", "unseen") for d in results(study).values() for c, run in d["runs"].items() if "failed" not in run]
    jobs += [("runs with learning", d["run"], False) for d in results("adapt").values() if "failed" not in d.get("run", {"failed": 0})]
    with Pool(8) as pool:
        rows = pool.map(check_run, jobs, chunksize=4)
    for name in dict.fromkeys(row[0] for row in rows):
        off, broken, speed = (np.array([row[i] for row in rows if row[0] == name]) for i in (1, 2, 3))
        model = f"tip within {off[:, 0].max():.1g} mm of the model in Python, tip stiffness within {100 * off[:, 1].max():.1g} % | " if off.any() else ""
        print(f"  {name:20s} {len(off)} runs | {model}beyond a limit by at most: head {broken[:, 0].max():.3f}, keep-out {broken[:, 1].max():.3f}, "
              f"table {broken[:, 2].max():.3f} mm; fastest {speed.max():.4f} of the speed limit")


# ---------------------------------------------------------------------------
# Contact
# ---------------------------------------------------------------------------
def contact() -> None:
    learning("contact", [level for level in LEVELS if level != "all"])
    cases, springs = cases_of("contact"), {key[:3]: case for key, case in cases_of("adapt").items()}
    pairs = [(moving(run), moving(springs[key[:3]][level])) for key, case in cases.items() for level, run in case.items() if level != "none"]
    print(f"  against the springs of section 5, run by run, the tip error changes by {np.median(np.abs(np.diff(pairs))):.2f} mm (median)")
    touching = defaultdict(dict)                                           # rms error while the beam touches the wall
    for (group, path, truth, _), case in cases.items():
        run = case[BEST_LEVEL]
        on = np.array(run["wall_mN"][SETTLED:]) > TOUCHES_MN
        if on.sum() >= 8:
            touching[path, truth][group] = np.sqrt(np.mean(errors(run)[on] ** 2))
    a, b = np.array([[both[g] for g in GROUPS[1:]] for both in touching.values() if len(both) == 2]).T
    print(f"  tip error in contact, vessel not in the model -> in the model: {np.median(a):.2f} -> {np.median(b):.2f} mm; {compared(a, b)}")
    poses = [p for d in json.loads((FOLDER / "contact_slopes.json").read_text()) for p in d["poses"]]
    print(f"  {len(poses)} poses in contact. What the model knows of the vessel: error of its Jacobian, and of the tip predicted for 0.1 and 1.6 s later")
    for model in ("no vessel", "vessel of the image", "true vessel"):
        rows = [p[model] for p in poses if model in p]
        ahead = np.nanmedian(np.array([r["ahead_mm"] for r in rows], float), axis=0)
        print(f"    {model:20s} {100 * np.median([r['jacobian'] for r in rows]):.0f} % | {ahead[0]:.2g} mm, {ahead[-1]:.2g} mm")


def unseen() -> None:
    comparison("unseen")


PARTS = {part.__name__: part for part in (comparison, unseen, restarts, weights, tuned, snaps, learning, elsewhere, checks, contact)}
NOT_ALWAYS = dict(unseen="unseen", snaps="equilibria.json", contact="contact_slopes.json")      # what these need was not made in every setting

if __name__ == "__main__":
    for name in sys.argv[1:] or PARTS:
        print(f"\n== {name}")
        if (FOLDER / NOT_ALWAYS.get(name, "")).exists():
            PARTS[name]()
        else:
            print("not studied in this setting")
