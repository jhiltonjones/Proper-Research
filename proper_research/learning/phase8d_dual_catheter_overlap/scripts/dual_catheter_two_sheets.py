"""The two ways to hold the tip from one place of the magnet, from the model instead of from random guesses.

At a fixed place of the external magnet, its forces and torques on both tip rings are linear in the direction d of its dipole (a unit
vector). Take the "natural shape": the beam that has its tip on the target under its weight, the push between the two tip magnets, and a sideways
force at the tip. Close to that shape the tip stays where it is if

    A d = b        two equations, one for each direction across the end of the beam,

because the feed of the inner catheter takes care of the direction along it. A line meets a sphere in two points at most:

    d = m0 + sqrt(1 - |m0|^2) n    pulls at the tip,
    d = m0 - sqrt(1 - |m0|^2) n    pushes it,          m0 = A^+ b,   n along a1 x a2 (the rows of A).

|m0| is the share of the dipole that is needed to hold the beam in this shape. All poses that pull form one sheet over the places of the magnet,
all that push another, and the two meet where |m0| = 1, where the magnet is only just strong enough. Beyond, the magnet is too weak: it cannot
hold the tip from there at all. So a way from push to pull has to pass there, with one exception: where the two tip magnets are about 5 mm apart,
their opposite moments cancel and A almost vanishes. The magnet can then turn as it likes without moving the tip.

Newton's method (dual_catheter_paths.hold_tip) then makes both directions exact.

Run: python3 dual_catheter_two_sheets.py [census] [guesses] [changes] [neutral] [workers]     without names: all
    census    at random places of the magnet: is it strong enough, and which of the two directions can be used?
    guesses   how many tries the closed form, random directions and codebooks (vector quantization) need to find the poses that hold the tip
    changes   where the runs of the multi-solution MPC change from one sheet to the other
    neutral   how far a turn of the magnet moves the tip, for every distance between the two tip magnets
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np

import dual_catheter_analytic as an
import dual_catheter_multisolution_mpc as ms
import dual_catheter_multisolution_study as st
import dual_catheter_paths as paths
from dual_catheter_head_map import AXES, to_local, to_world
from dual_catheter_paths import NaturalShape

PLACES = np.array(list(paths.GRID.values()))             # of the magnet on the head (P, 3), local
SAME = np.cos(np.radians(4))                             # poses at one place are the same if their dipoles are closer than this


OUT = st.FOLDER / "search"


# ---------------------------------------------------------------------------
# What becomes of the two directions
# ---------------------------------------------------------------------------
CASES = ("magnet too weak", "not stable", "not found", "beyond what the robot can do", "ratio below 0.3", "ratio 0.3 to 0.5", "allowed")
PER_LENGTH, PER_POINT = 5, 60                            # points of each path for every outer length, and places of the magnet for each of them


def verdict(place, d, L_inner, L_outer, u, target) -> tuple:
    """Newton's method from one direction of the closed form: (place in CASES, stiffness ratio, k, alignment). Where it finds nothing, the Hessian at
    the start says why: with a negative eigenvalue, the balance that is there is not stable."""
    pose = paths.hold_tip(place, d, L_inner, L_outer, u, target, 15)
    if pose is None:
        beam = an.Configuration(u, L_inner, L_outer, paths.to_world(place), paths.SCENE.moment * (d @ AXES), paths.SCENE.p0, np.array(paths.MODEL.R0))
        scale = 1.0 / np.sqrt((beam.h[:, None] * an.K_SEG).reshape(-1))
        ratio = np.linalg.eigvalsh(scale[:, None] * beam.hessian() * scale)[0]
        return 1 if ratio <= 0.0 else 2, ratio, np.nan, np.nan
    shape = paths.fast.solve(paths.MODEL, pose[2].theta, pose[2].u)
    ratio = shape.ratios[0]
    if abs(pose[0][2]) > paths.hm.MAX_DIPOLE_UP or not paths.tool_clear(place, pose[0]):
        return 3, ratio, shape.tip_stiffness, shape.alignment
    return 4 if ratio < 0.3 else 5 if ratio < 0.5 else 6, ratio, shape.tip_stiffness, shape.alignment


def look_at_places(name) -> list[tuple]:
    """(|m0|, verdict on the direction that pulls, verdict on the one that pushes) at random places of the magnet, for points of one path."""
    rng, targets, rows = np.random.default_rng(list(st.PATHS).index(name)), st.PATHS[name].point(st.PATHS[name].slices), []
    for L_outer in paths.OUTER_LENGTHS_M:
        for target in targets[rng.choice(len(targets), min(PER_LENGTH, len(targets)), replace=False)]:
            if np.linalg.norm(target) < L_outer + 0.004:
                continue
            some = PLACES[rng.choice(len(PLACES), PER_POINT, replace=False)]
            d, share, u, feed = NaturalShape(target, L_outer).two_ways(some)
            for p, place in enumerate(some):
                ways = [(0, np.nan, np.nan, np.nan)] * 2 if share[p] >= 1.0 else [verdict(place, d[p, i], feed[p, i], L_outer, u[p, i], target) for i in range(2)]
                rows.append((float(share[p]), *ways))
    return rows


def study_census(pool) -> None:
    rows = [row for part in pool.map(look_at_places, list(st.PATHS), chunksize=1) for row in part]
    share, strong = np.array([r[0] for r in rows]), [r for r in rows if r[0] < 1.0]
    print(f"{len(rows)} random combinations of magnet place, point of a path and outer length. |m0|: median {np.median(share):.2f}, least {share.min():.2f}; "
          f"magnet too weak (|m0| >= 1) in {100 * np.mean(share >= 1.0):.0f} %. Of the other {len(strong)}:")
    out = {"combinations": len(rows), "too weak": float(np.mean(share >= 1.0)), "share": share.tolist()}
    for way, i in (("pull", 1), ("push", 2)):
        case, ratio, k, a = np.array([r[i] for r in strong], float).T
        out[way] = {name: float(np.mean(case == n)) for n, name in enumerate(CASES)} | {"k": k[case == 6].tolist(), "alignment": a[case == 6].tolist()}
        print(f"   {way}: " + ", ".join(f"{name} {100 * np.mean(case == n):.1f} %" for n, name in enumerate(CASES) if n) +
              (f"; allowed ones: k {1e3 * np.median(k[case == 6]):.0f} mN/m, alignment {np.median(a[case == 6]):+.2f} (medians)" if np.any(case == 6) else ""))
    both = {least: float(np.mean([min(r[1][0], r[2][0]) >= least for r in strong])) for least in (5, 6)}
    print(f"   both directions allowed: {100 * both[6]:.1f} %, with a ratio from 0.3 on {100 * both[5]:.1f} %")
    (OUT / "census.json").write_text(json.dumps(out | {"both": both[6], "both from 0.3": both[5]}))


# ---------------------------------------------------------------------------
# Compared with other ways of guessing
# ---------------------------------------------------------------------------
CODES, TRIES = (2, 4, 8, 16), 16


def pair_frame(place, target, tip_direction) -> np.ndarray:
    """Axes that belong to the pair of tip and magnet: from the tip to the magnet, and across that line in the plane of the tip's direction."""
    e1 = (place - target) / np.linalg.norm(place - target)
    e2 = tip_direction - (tip_direction @ e1) * e1
    e2 /= max(np.linalg.norm(e2), 1e-9)
    return np.stack([e1, e2, np.cross(e1, e2)])


def learn_codebooks(names, rng) -> dict:
    """Vector quantization: the dipole directions of all poses on these paths, seen from the pair of tip and magnet, stand for 2 to 16 directions."""
    rows = []
    for name in names:
        poses, targets, natural = stored_poses(name), st.PATHS[name].point(st.PATHS[name].slices), {}
        for i in rng.choice(len(poses["k"]), 400, replace=False):
            key = int(poses["slice"][i]), float(poses["L_outer"][i])
            natural.setdefault(key, None)
            if natural[key] is None:
                natural[key] = AXES @ NaturalShape(targets[key[0]], key[1]).beam.t[-1]
            rows.append(pair_frame(poses["position"][i], targets[key[0]], natural[key]) @ poses["dipole"][i])
    X, books = np.array(rows), {}
    for K in CODES:
        best = -np.inf
        for _ in range(8):                                                 # k-means on the sphere
            C = X[rng.choice(len(X), K, replace=False)]
            for _ in range(60):
                own = np.argmax(X @ C.T, axis=1)
                C = np.array([X[own == k].sum(axis=0) if np.any(own == k) else X[rng.integers(len(X))] for k in range(K)])
                C /= np.linalg.norm(C, axis=1)[:, None]
            own = np.argmax(X @ C.T, axis=1)
            if (fit := np.max(X @ C.T, axis=1).mean()) > best:
                best, books[K] = fit, C[np.argsort(-np.bincount(own, minlength=K))]                # the most used first
    return books


def stored_poses(name) -> dict:
    st.problem(name)                                                       # makes the map if there is none yet
    return pickle.loads((st.CACHE / f"map {name} {st.MAP_VERSION}.pkl").read_bytes())[0]


def within_limits(place, pose) -> bool:
    if pose is None or abs(pose[0][2]) > paths.hm.MAX_DIPOLE_UP or not paths.tool_clear(place, pose[0]):
        return False
    shape = paths.fast.solve(paths.MODEL, pose[2].theta, pose[2].u)
    return shape is not None and shape.ratios[0] >= paths.STORED_RATIO


def compare_guesses(name) -> list[tuple]:
    """At random places of the magnet: which of the poses that exist does each way of guessing find, and after how many tries?"""
    rng = np.random.default_rng(list(st.PATHS).index(name))
    books = learn_codebooks([n for n in st.PATHS if n != name], np.random.default_rng(0))
    targets, rows = st.PATHS[name].point(st.PATHS[name].slices), []
    for L_outer in paths.OUTER_LENGTHS_M:
        for target in targets[rng.choice(len(targets), 3, replace=False)]:
            if np.linalg.norm(target) < L_outer + 0.004:
                continue
            natural = NaturalShape(target, L_outer)
            d, _, u, feed = natural.two_ways(PLACES)
            for p in rng.choice(len(PLACES), 10, replace=False):
                place, frame = PLACES[p], pair_frame(PLACES[p], target, AXES @ natural.beam.t[-1])
                tries = {"closed form": [(d[p, i], feed[p, i], u[p, i]) for i in range(2)],
                         "random directions": [(v, 1.02 * np.linalg.norm(target), None) for v in rng.normal(size=(TRIES, 3))]}
                tries |= {f"codebook of {K}": [(frame.T @ code, natural.L_inner, natural.u) for code in books[K]] for K in CODES}
                found, hits = [], {}
                for way, some in tries.items():
                    hits[way] = []
                    for start in some:
                        pose = paths.hold_tip(place, start[0], start[1], L_outer, start[2], target, 15)
                        known = None if pose is None else next((n for n, other in enumerate(found) if other[0] @ pose[0] > SAME), len(found))
                        if known == len(found):
                            found.append(pose)
                        hits[way].append(known)
                rows.append(([within_limits(place, pose) for pose in found], hits))
    return rows


def count_ways(name) -> list[int]:
    """How many poses the stored map has for each place, point of the path and outer length, and how many of the pairs attract the tip and repel it."""
    poses, groups = stored_poses(name), {}
    for i, key in enumerate(zip(map(tuple, np.round(poses["position"], 6)), poses["slice"], np.round(poses["L_outer"], 4))):
        groups.setdefault(key, []).append(poses["a"][i])
    sizes = np.bincount([len(g) for g in groups.values()], minlength=4)
    return [*sizes[1:3], sizes[3:].sum(), sum(len(g) == 2 and min(g) < 0 < max(g) for g in groups.values())]


def study_guesses(pool) -> None:
    one, two, more, mixed = np.sum(pool.map(count_ways, list(st.PATHS)), axis=0)
    print(f"On the stored maps, {one + two + more} combinations of magnet place, point of the path and outer length hold the tip: in one way {one}, "
          f"in two {two} ({100 * mixed / max(two, 1):.0f} % of them one that attracts it and one that repels it), in more {more}")
    rows = [row for part in pool.imap_unordered(compare_guesses, list(st.PATHS)) for row in part]
    exist = [(ok, hits) for ok, hits in rows if any(ok)]
    total = int(sum(sum(ok) for ok, _ in exist))
    print(f"{len(rows)} random combinations, {total} poses within the limits. Share of them found after 1, 2, 4, 8 and 16 tries:")
    shares = {}
    for way, some in rows[0][1].items():
        shares[way] = {m: sum(len({k for k in hits[way][:m] if k is not None and ok[k]}) for ok, hits in exist) / total for m in (1, 2, 4, 8, 16) if m <= len(some)}
        print(f"   {way:18s}" + "".join(f"{100 * s:8.1f} %" for s in shares[way].values()))
    (OUT / "guesses.json").write_text(json.dumps(dict(combinations=len(rows), poses=total, shares=shares)))


# ---------------------------------------------------------------------------
# Where the controller changes from one sheet to the other
# ---------------------------------------------------------------------------
def along_run(name) -> dict:
    """At every step of a stored run of the multi-solution MPC: on which sheet it is (+1 or -1, from the sign of the determinant of the Jacobian of
    the tip over the two turns of the dipole and the feed, which is 0 where the sheets meet), and |m0|."""
    data = json.loads((st.FOLDER / "compare" / f"{name}.json").read_text())
    run, path = data["runs"]["multi-solution MPC"], replace(st.PATHS[data["path"]], wait=data["wait"])
    goals, u, natural, sheet, share = path.point(path.travelled), None, None, [], []
    if "failed" in run:
        return dict(name=name, repelled=data["alignment_start"] < 0, change=None, sheet=[0.0], share=[np.nan], steps=0, travelled=[0.0])
    for step, z in enumerate(np.array(run["z"])):
        T, m, _, _ = ms.magnet(z[:6])
        shape = paths.fast.solve(paths.MODEL, np.r_[T[:3, 3], m, z[6:8]], u, ratios=False)
        shape.add_slopes(tips_only=True)
        u, d, size = shape.u, m / np.linalg.norm(m), np.linalg.norm(m)
        across = np.linalg.svd(d[None])[2][1:]
        if np.linalg.det(np.vstack([across, d])) < 0:                      # always the same sense of turning, so that the sign means something
            across = across[::-1]
        J = shape.d_tips[0]
        sheet.append(float(np.sign(np.linalg.det(np.column_stack([J[:, 3:6] @ (size * across.T), J[:, 6]])))))
        natural = NaturalShape(goals[min(step, len(goals) - 1)], z[7], natural)
        share.append(float(natural.two_ways(to_local(T[:3, 3]))[1][0]))
    change = next((t for t in range(len(sheet) - 1, 0, -1) if sheet[t] != sheet[t - 1]), None) if sheet[0] != sheet[-1] else None
    return dict(name=name, repelled=data["alignment_start"] < 0, change=change, sheet=sheet, share=share, steps=path.wait + path.steps,
                travelled=(path.travelled / path.length).tolist())


def study_changes(pool) -> None:
    rows = pool.map(along_run, sorted(f.stem for f in (st.FOLDER / "compare").glob("*.json")), chunksize=2)
    (OUT / "sheet_changes.json").write_text(json.dumps(rows))
    for label, some in (("starts in repulsion", [r for r in rows if r["repelled"]]), ("other starts", [r for r in rows if not r["repelled"]])):
        changed = [r for r in some if r["change"] is not None]
        print(f"{len(some)} {label}: {len(changed)} runs end on the other sheet")
        if len(changed) > 2:
            for label, values in (("|m0|", [r["share"][r["change"]] for r in changed]), ("seconds after the start", [0.1 * r["change"] for r in changed]),
                                  ("part of the path travelled", [r["travelled"][min(r["change"], len(r["travelled"]) - 1)] for r in changed])):
                print(f"   at the change, {label}: " + ", ".join(f"{name} {v:.2f}" for name, v in zip(("least", "10 %", "median", "90 %", "most"), np.percentile(values, [0, 10, 50, 90, 100]))))


# ---------------------------------------------------------------------------
# Where the two rings cancel each other
# ---------------------------------------------------------------------------
TIP_M, APART_MM = 0.080, (*np.arange(2.5, 10.0, 0.5), *np.arange(10.0, 31.0, 2.0))


def moved_by_turning(apart_mm) -> dict:
    """The tip lies on the axis of the catheter, 80 mm from the insertion point, and the magnet as close to the head as it may come. Medians over its
    places, in mm: how far it can move the tip sideways by the direction of its dipole (the larger singular value of A), and what a random direction
    does, by the closed form and with the exact beam (half the way of the tip when the dipole turns round)."""
    straight = SimpleNamespace(u=np.zeros(3 * an.N_SEG), L_inner=TIP_M)
    natural, rng = NaturalShape(np.array([TIP_M, 0.0, 0.0]), TIP_M - 1e-3 * apart_mm, straight), np.random.default_rng(0)
    across, places = np.linalg.svd(natural.along[None])[2][1:], PLACES[::12]
    A = across @ np.linalg.solve(natural.H, natural.S.T).T @ natural.load_of_dipole(to_world(places))
    first_order, exact = [], []
    for place, a in zip(places, A):
        for d in rng.normal(size=(8, 3)):
            d /= np.linalg.norm(d)
            tips = [paths.fast.solve(paths.MODEL, paths.theta_of(place, way * d, natural.L_inner, natural.L_outer), natural.u, ratios=False) for way in (1, -1)]
            if None not in tips:
                first_order.append(np.linalg.norm(a @ (d @ AXES)))
                exact.append(0.5 * np.linalg.norm(across @ (tips[0].tips[0] - tips[1].tips[0])))
    return dict(apart_mm=float(apart_mm), most=1e3 * np.median(np.linalg.svd(A, compute_uv=False)[:, 0]), first_order=1e3 * np.median(first_order), exact=1e3 * np.median(exact))


def study_neutral(pool) -> None:
    rows = pool.map(moved_by_turning, APART_MM)
    (OUT / "neutral.json").write_text(json.dumps(rows))
    print("Tips apart by (mm), and how far the magnet moves the tip when it turns (mm, medians): at most, in a random direction, the same with the exact beam")
    for r in rows:
        print(f"   {r['apart_mm']:5.1f}  {r['most']:6.2f}  {r['first_order']:6.2f}  {r['exact']:6.2f}")


def main() -> None:
    studies, workers = dict(census=study_census, guesses=study_guesses, changes=study_changes, neutral=study_neutral), next((int(a) for a in sys.argv[1:] if a.isdigit()), 10)
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        for name in [w for w in sys.argv[1:] if w in studies] or studies:
            clock = time.perf_counter()
            studies[name](pool)
            print(f"({name}: {time.perf_counter() - clock:.0f} s)")


if __name__ == "__main__":
    main()
