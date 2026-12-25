"""The real beam in a vessel whose walls push back by the project's own contact model, simulation/magnetic_beam/contact.py.

Nothing is changed in that model: a smooth penalty along the whole beam, k = 1e8 N/m^2, against the nearest point of a centre line with a
radius at each point. It is called once per catheter, because the two have different radii. Friction, which it does not have, is added as in
dual_catheter_adaptive.py.

`use_lumen_contact()` puts these walls into dual_catheter_adaptive.RealBeam, and so into every closed loop of dual_catheter_adaptive.simulate.
The controller is not touched. If it knows the vessel, it still takes the walls to be springs of 60 N/m, so its model of the contact is
not the one that it meets.

    python3 dual_catheter_lumen_contact.py [workers]

repeats the runs in a vessel of dual_catheter_multisolution_study.py with these walls: 40 runs for each way to learn, about 20 minutes on 8
workers. Runs that are there already are kept. Then it works out how far the Jacobian of the controller is off in contact, along the runs with
"parameters + offset" (2 minutes). It needs the maps and plans of that study.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")                              # one thread per worker

import json
import sys
from multiprocessing import get_context

import numpy as np

import dual_catheter_adaptive as ad
import dual_catheter_analytic as an
import dual_catheter_fast as fast
import dual_catheter_multisolution_mpc as ms
import dual_catheter_multisolution_study as study
from dual_catheter_adaptive import PART, POINT_NODE, POINT_TUBE, SLIDE_M
from dual_catheter_head_map import to_world

_ROOT = "/Users/jackhilton-jones/Proper-Research"
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from proper_research.simulation.magnetic_beam.contact import ContactParams, LumenQuery, contact_energy_from_p

AHEAD_OF = POINT_NODE[:, None] > np.arange(an.N_SEG)     # whether a point moves when a segment bends


class LumenWalls:
    """A vessel along `line` (local, m) with one radius."""
    contact = [ContactParams(r_beam=radius, window=10) for radius in fast.TUBE_RADII_M]       # inner, outer; the rest as in contact.py
    points = [np.flatnonzero(POINT_TUBE == tube) for tube in (0, 1)]        # those of each catheter

    def __init__(self, line, radius_m):
        points = to_world(line)
        self.lumen = LumenQuery(points, np.full(len(points), radius_m))

    def push(self, points, s) -> tuple[float, np.ndarray, np.ndarray]:
        """Energy, the force on each point (N), and how that force changes with the point (N/m). `s`: where on the beam each point is, m."""
        energy, F, T = 0.0, np.zeros_like(points), np.zeros((len(points), 3, 3))
        for contact, tube in zip(self.contact, self.points):
            x = points[tube]
            W, _, per_length, gap, w = contact_energy_from_p(x.T, s=s[tube], lumen_query=self.lumen, contact=contact, return_force=True)
            energy, F[tube] = energy + W, w[:, None] * per_length.T
            # contact.py has no second derivative. With phi = -gap and its smooth positive part phi_+, the energy per length is k/2 phi_+^2.
            size, _, nearest, out, _ = self.lumen.closest_many_with_gradients(x, window=contact.window)
            along = self.lumen.C[np.minimum(self.lumen.kdt.query(nearest)[1] + 1, len(self.lumen.C) - 1)] - nearest
            along /= np.maximum(np.linalg.norm(along, axis=1), 1e-12)[:, None]
            root = np.sqrt(gap**2 + contact.smooth_eps**2)
            deep, slope, bend = 0.5 * (root - gap), 0.5 * (1.0 - gap / root), 0.5 * contact.smooth_eps**2 / root**3
            nn, tt = out[:, :, None] * out[:, None, :], along[:, :, None] * along[:, None, :]
            T[tube] = -contact.k * w[:, None, None] * ((slope**2 + deep * bend)[:, None, None] * nn
                                                       + (deep * slope / np.maximum(size, 1e-6))[:, None, None] * (np.eye(3) - nn - tt))
        return energy, F, T


class LumenShape(an.Configuration):
    """As dual_catheter_adaptive.ContactShape, for walls that push on many points at once."""

    def __init__(self, u, truth, theta, start, walls, before=None):
        super().__init__(u, theta[6], theta[7], theta[:3], theta[3:6], start[0], start[1])
        self.K = np.vstack([np.tile(truth.stiffness[0] * an._K_INNER + truth.stiffness[1] * an._K_OUTER, (an.N_OVERLAP, 1)),
                            np.tile(truth.stiffness[0] * an._K_INNER, (an.N_EXPOSED, 1))])
        self.magnets = self.loads
        ahead, along = PART * np.r_[self.h, 0.0][POINT_NODE], np.r_[0.0, np.cumsum(self.h)]
        self.points = self.p[POINT_NODE] + ahead[:, None] * self.t[POINT_NODE]
        self.points[-2:] = self.tips[1], self.tips[0]
        s = along[POINT_NODE] + ahead
        s[-2:] += an.OUTER.length_m, an.INNER.length_m
        self.extra, self.F, self.T = walls.push(self.points, s)
        self.pushed_by = np.linalg.norm(self.F, axis=1)
        self.out = -self.F / np.maximum(self.pushed_by, 1e-30)[:, None]
        self.from_end = np.where(ad.IS_END, 0.0, np.where(POINT_TUBE, along[an.N_OVERLAP], along[-1]) - s)
        if before is not None and truth.friction:                          # drags with the last force, on the same piece of tube
            P = np.eye(3) - before.out[:, :, None] * before.out[:, None, :]
            slide = self.points - before.points + before.t[POINT_NODE] * (self.from_end - before.from_end)[:, None]
            slide = np.einsum("iab,ib->ia", P, slide)
            size, drag = np.sqrt(np.sum(slide**2, axis=1) + SLIDE_M**2), truth.friction * before.pushed_by
            self.extra += float(drag @ (size - SLIDE_M))
            self.F = self.F - (drag / size)[:, None] * slide
            self.T = self.T - drag[:, None, None] * (P / size[:, None, None] - slide[:, :, None] * slide[:, None, :] / size[:, None, None] ** 3)

    def energy(self):
        return float(0.5 * np.sum(self.h[:, None] * self.K * self.u**2) - sum(ld.M @ ld.B for ld in self.magnets)) + self.extra

    def magnetic_moment(self):
        """With the moment of the walls."""
        turned, total = AHEAD_OF.T @ np.cross(self.points, self.F), AHEAD_OF.T @ self.F
        return super().magnetic_moment() + turned - np.cross(self.p[1:], total)

    def gradient(self):
        return super().gradient() + (self.h[:, None] * (self.K - an.K_SEG) * self.u).reshape(-1)

    def hessian(self, firm=True):
        """With `firm` False, walls and friction push with their present force but add no stiffness."""
        H = super().hessian() + np.diag((self.h[:, None] * (self.K - an.K_SEG)).reshape(-1))
        on = np.flatnonzero(np.linalg.norm(self.F, axis=1) > 1e-10)
        if not len(on):
            return H
        flat = lambda blocks: (blocks * AHEAD_OF[on][:, :, None, None]).transpose(0, 2, 1, 3).reshape(3 * len(on), -1)
        lever = -an.skew(self.points[on][:, None] - self.p[None, 1:]) @ self.W                      # d(point)/d(strain of each segment), Eq. 3
        push = an.skew(self.F[on])[:, None] @ self.W
        if firm:
            push = push + self.T[on][:, None] @ lever
        part = -flat(lever).T @ flat(push)
        return H + an._LOWER * part + (an._STRICT_LOWER * part).T


def use_lumen_contact() -> None:
    """From now on, every RealBeam in a vessel has these walls."""
    ad.Walls, ad.ContactShape = LumenWalls, LumenShape


# ---------------------------------------------------------------------------
# The closed loops
# ---------------------------------------------------------------------------
LEVELS = ("parameters + offset", "offset", "none", "offset + dJ")          # what the controller learns: adaptive, closed-loop disturbance, nothing, dJ


def file_of(case, level):
    return study.FOLDER / "contact" / study.adapt_file(case, level).name


def track(job) -> str:
    """One run of the multi-solution MPC."""
    case, level = job
    group, name, start, truth, known = case
    file = file_of(case, level)
    if file.exists():
        return f"{file.stem}: there already"
    use_lumen_contact()
    path, routes, values, task = study.problem(name)
    base, z0, u0, plans, real = study.set_up(case)
    run = study.attempt(lambda: ad.simulate(level, real, path, task, z0, u0, routes, values, plans, base))
    study.save(file, {"path": name, "set": group, "truth_name": truth, "vessel_known": known, "level": level, "run": run})
    return f"{file.stem}: {study.one_line(run)}"


# ---------------------------------------------------------------------------
# What contact does to the Jacobian
# ---------------------------------------------------------------------------
TOUCHES_N = 5e-5                                         # push of the walls from which a pose counts as contact
AHEAD = (1, 2, 4, 8, 16)                                 # steps


def slopes(case) -> list[dict]:
    """How far off the controller's Jacobian and its predictions are at every eighth step of one run. Only the contact can be wrong here: the
    real beam is the nominal one, without friction. What the controller's model says, without the vessel, with the vessel of the image, and with
    the true one."""
    name = case[1]
    run = json.loads(file_of(case, "parameters + offset").read_text())["run"]
    if "failed" in run:
        return []
    line, radius_mm, truth = ad.vessel(study.PATHS[name]), study.vessel_plans(name, case[2])[0], run["truth"]
    true_line, true_mm = line + 1e-3 * np.r_[0.0, truth["wall_shift_mm"]], truth["wall_mm"]
    models = {"no vessel": ad.assumed(None), "vessel of the image": ad.assumed(study.PATHS[name], radius_mm), "true vessel": ad.assumed(None)}
    models["true vessel"].set_walls(to_world(true_line), 1e-3 * true_mm)
    walls, nominal, start = LumenWalls(true_line, 1e-3 * true_mm), ad.Truth(), ad.turned_start(np.zeros(2), np.zeros(2))

    def real(z, u):
        T, m, _, _ = ms.magnet(z[:6])
        return ad.relax(lambda s: LumenShape(s, nominal, np.r_[T[:3, 3], m, z[6:]], start, walls), u)

    def believed(model, z, u):
        T, m, _, arm = ms.magnet(z[:6])
        shape = fast.solve(model, np.r_[T[:3, 3], m, z[6:]], u, max_iter=400)
        return shape, m, arm

    rows, Z, U = [], np.array(run["z"]), np.array(run["u"])                 # the strains are stored at every 48th step only
    for i in range(8, len(Z) - max(AHEAD), 8):
        here = real(Z[i], U[min(round(i / 48), len(U) - 1)])
        if here is None or here.pushed_by.sum() < TOUCHES_N:
            continue
        u, small = here.u.reshape(-1), 0.02
        near = [(real(Z[i] + small * step, u), real(Z[i] - small * step, u)) for step in np.diag(ms.STEP_LIMIT)]
        later = [here]
        for n in range(1, max(AHEAD) + 1):
            later.append(later[-1] and real(Z[i + n], later[-1].u.reshape(-1)))
        if any(a is None or b is None or np.linalg.norm(a.tips[0] - b.tips[0]) > ms.SNAP_M for a, b in near) or None in later:
            continue                                                       # right beside a snap
        J = np.column_stack([(a.tips[0] - b.tips[0]) / (2 * small) for a, b in near])            # m per full step of each input
        row = {"step": i, "push_mN": 1e3 * float(here.pushed_by.sum()), "held_by_wall": bool(np.linalg.eigvalsh(here.hessian(firm=False))[0] < 0.0)}
        for what, model in models.items():
            shape, m, arm = believed(model, Z[i], u)
            if shape is None or not shape.add_slopes(tips_only=True):
                continue
            error = np.linalg.norm(an.to_joint_space(shape.d_tips[0], arm, m) * ms.STEP_LIMIT - J) / np.linalg.norm(J)
            at, ahead = shape, []
            for n in range(1, max(AHEAD) + 1):                              # with the tip error of now taken off, as an offset does
                at = at and believed(model, Z[i + n], at.u)[0]
                if n in AHEAD:
                    ahead.append(None if at is None else 1e3 * float(np.linalg.norm(at.tips[0] - shape.tips[0] - later[n].tips[0] + here.tips[0])))
            row[what] = {"jacobian": float(error), "ahead_mm": ahead, "tip_mm": 1e3 * float(np.linalg.norm(shape.tips[0] - here.tips[0]))}
        rows.append(row)
    return rows


def main() -> None:
    cases = [case for case in study.adapt_cases() if study.TRUTHS[case[3]].wall_mm is not None]
    jobs = [(case, level) for level in LEVELS for case in cases]
    with get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        for n, line in enumerate(pool.imap_unordered(track, jobs), 1):
            print(f"[{n}/{len(jobs)}] {line}", flush=True)
        poses = pool.map(slopes, cases, chunksize=1)
    study.save(study.FOLDER / "contact_slopes.json", [{"path": c[1], "truth_name": c[3], "vessel_known": c[4], "poses": rows} for c, rows in zip(cases, poses)])
    print(f"{sum(map(len, poses))} poses in contact; results are in {study.FOLDER}")


if __name__ == "__main__":
    main()
