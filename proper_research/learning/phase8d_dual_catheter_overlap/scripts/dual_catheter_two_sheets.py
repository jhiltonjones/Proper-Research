"""The two ways to hold the tip from one place of the magnet, from the model instead of from random guesses.

At a fixed place of the external magnet, its forces and torques on both tip rings are linear in the direction d of its dipole (a unit
vector). Take the "natural shape": the beam that has its tip on the target under a sideways force at the tip alone. Close to that shape the
tip stays where it is if

    A d = b        two equations, one for each direction across the end of the beam,

because the feed of the inner catheter takes care of the direction along it. A line meets a sphere in two points at most:

    d = m0 + sqrt(1 - |m0|^2) n    pulls at the tip,
    d = m0 - sqrt(1 - |m0|^2) n    pushes it,          m0 = A^+ b,   n along a1 x a2 (the rows of A).

|m0| is the share of the dipole that is needed to bend the beam. All poses that pull form one sheet over the places of the magnet, all that push
another, and the two meet only where |m0| = 1, where the magnet is only just strong enough. So a way from push to pull has to pass there.

Newton's method (dual_catheter_paths.hold_tip) then makes both directions exact.

Run: python3 dual_catheter_two_sheets.py [guesses] [changes] [workers]     without names: both
    guesses   how many tries the closed form, random directions and codebooks (vector quantization) need to find the poses that hold the tip
    changes   where the runs of the multi-solution MPC change from one sheet to the other
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

import dual_catheter_multisolution_mpc as ms
import dual_catheter_multisolution_study as st
import dual_catheter_paths as paths
from dual_catheter_head_map import AXES, to_local
from dual_catheter_paths import NaturalShape

PLACES = np.array(list(paths.GRID.values()))             # of the magnet on the head (P, 3), local
SAME = np.cos(np.radians(4))                             # poses at one place are the same if their dipoles are closer than this


# ---------------------------------------------------------------------------
# Compared with other ways of guessing
# ---------------------------------------------------------------------------
CODES, TRIES, OUT = (2, 4, 8, 16), 16, st.FOLDER / "search"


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
    return shape is not None and shape.ratios[0] >= paths.MIN_RATIO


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
    """How many poses the stored map has for each place, point of the path and outer length, and how many of the pairs are a pull and a push."""
    poses, groups = stored_poses(name), {}
    for i, key in enumerate(zip(map(tuple, np.round(poses["position"], 6)), poses["slice"], np.round(poses["L_outer"], 4))):
        groups.setdefault(key, []).append(poses["a"][i])
    sizes = np.bincount([len(g) for g in groups.values()], minlength=4)
    return [*sizes[1:3], sizes[3:].sum(), sum(len(g) == 2 and min(g) < 0 < max(g) for g in groups.values())]


def study_guesses(pool) -> None:
    one, two, more, mixed = np.sum(pool.map(count_ways, list(st.PATHS)), axis=0)
    print(f"On the stored maps, {one + two + more} combinations of magnet place, point of the path and outer length hold the tip: in one way {one}, "
          f"in two {two} ({100 * mixed / two:.0f} % of them one pull and one push), in more {more}")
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
    run, path = data["runs"]["multi-solution MPC"], st.PATHS[data["path"]]
    goals, u, natural, sheet, share = path.point(path.travelled), None, None, [], []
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
    return dict(name=name, repelled=data["alignment_start"] < 0, change=change, sheet=sheet, share=share, steps=path.steps,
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


def main() -> None:
    studies, workers = dict(guesses=study_guesses, changes=study_changes), next((int(a) for a in sys.argv[1:] if a.isdigit()), 10)
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        for name in [w for w in sys.argv[1:] if w in studies] or studies:
            clock = time.perf_counter()
            studies[name](pool)
            print(f"({name}: {time.perf_counter() - clock:.0f} s)")


if __name__ == "__main__":
    main()
