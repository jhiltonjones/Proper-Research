"""Finds the external-magnet poses that hold the inner tip at one point, and compares their stability.

In the bending plane a tip target fixes two numbers, but the magnet position, the dipole angle and
the inner length are four. So many poses hold the same tip position, and some of them leave the beam
much closer to snapping than others.

The sign of M.B at the inner tip magnet separates them. For point dipoles the radial force on a tip
magnet is exactly 3 (M.B) / distance, so
    M.B > 0: the external magnet attracts the tip, and the field holds the tip in line;
    M.B < 0: it repels the tip, and the tip would lower its energy by flipping over.
The outer tip magnet faces the other way, so it usually has the opposite sign.

Stability is judged in 3D even though every pose here keeps the beam in the plane, because the tip
can swing out of it. Two measures, both zero at a snap:
    tip stiffness    N/m, for a push on the inner tip in its weakest direction;
    stiffness ratio  what the magnets leave of the beam's own stiffness, in its softest mode (1 = all).

Run: python3 dual_catheter_configurations.py          (about 30 s on 10 cores)
Outputs: runs/phase8d_dual_catheter_overlap/configurations/
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # small matrices: one thread per worker is fastest

import heapq
import json
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import dual_catheter_analytic as an
from instrument_spec_dual import EPM

OUT_DIR = Path("/Users/jackhilton-jones/Proper-Research/proper_research/learning/runs/"
               "phase8d_dual_catheter_overlap/configurations")
R_KEEPOUT_M = 0.150          # external magnet to insertion point, as in dual_catheter_mpc_sim.py
MAX_TIP_DISTANCE_M = 0.190   # beyond this the field is too weak to hold the deflection
N_WORKERS = 10

# Angle between the field and the inner tip magnet: under 60, 60-120 and over 120 degrees.
MODES = {"attract": lambda a: a > 0.5, "torque": lambda a: abs(a) <= 0.5, "repel": lambda a: a < -0.5}


@dataclass(frozen=True)
class Scene:
    """The bending plane: beam base, in-plane axes, and the strength of the external dipole."""
    p0: np.ndarray
    q0: np.ndarray
    forward: np.ndarray
    lateral: np.ndarray
    moment: float

    @property
    def normal(self):
        return np.cross(self.lateral, self.forward)

    def direction(self, angle):
        return np.cos(angle) * self.forward + np.sin(angle) * self.lateral

    def point(self, position):
        return self.p0 + position[0] * self.forward + position[1] * self.lateral

    def in_plane(self, point):
        d = np.asarray(point) - self.p0
        return np.stack([d @ self.forward, d @ self.lateral], axis=-1)

    def solve(self, position, angle, L_inner, L_outer, u0=None) -> an.Solution:
        return an.solve(L_inner, L_outer, self.point(position), self.moment * self.direction(angle),
                        self.p0, self.q0, u0)


def load_scene() -> Scene:
    from proper_research.learning.phase8_freespace_surrogate.scripts.common import build_plant, planar_frame
    plant = build_plant()
    frame = planar_frame(plant)
    return Scene(np.asarray(frame.base_r, float), np.asarray(plant.model.base.q0_ur, float),
                 np.asarray(frame.e_forward, float), np.asarray(frame.e_lateral, float), EPM.moment_a_m2)


def alignment(load: an.Load) -> float:
    """Cosine of the angle between a tip magnet and the field: +1 attracted, -1 repelled."""
    return float(load.M @ load.B / (np.linalg.norm(load.M) * np.linalg.norm(load.B)))


def scaled_hessian(cfg: an.Configuration) -> np.ndarray:
    """Energy Hessian relative to the elastic stiffness: the identity when there are no magnets."""
    scale = 1.0 / np.sqrt((cfg.h[:, None] * an.K_SEG).reshape(-1))
    return scale[:, None] * cfg.hessian() * scale


def tip_stiffness(cfg: an.Configuration) -> float:
    """Force per displacement (N/m) at the inner tip in its weakest direction, with the inputs frozen."""
    S = cfg.tip_strain_jacobian()[:3]
    return float(1.0 / np.linalg.eigvalsh(S @ np.linalg.solve(cfg.hessian(), S.T))[-1])


def plane_ratios(scene, cfg: an.Configuration) -> tuple[float, float]:
    """Stiffness ratio of a planar shape for motion within the bending plane, and for motion out of it."""
    in_plane = np.zeros((3 * an.N_SEG, an.N_SEG))                    # bending about the plane's normal
    for j, axis in enumerate(cfg.R[:-1].transpose(0, 2, 1) @ scene.normal):
        in_plane[3 * j:3 * j + 3, j] = axis
    Q = np.linalg.qr(in_plane, mode="complete")[0]
    A = scaled_hessian(cfg)
    return tuple(float(np.linalg.eigvalsh(q.T @ A @ q)[0]) for q in (Q[:, :an.N_SEG], Q[:, an.N_SEG:]))


def stability_shares(cfg: an.Configuration) -> tuple[float, float]:
    """What the inner and the outer tip magnet add to the stiffness ratio: ratio = 1 + inner + outer
    (apart from the tip magnets' tiny effect on each other)."""
    v = np.linalg.eigh(scaled_hessian(cfg))[1][:, 0]
    loads, shares = cfg.loads, []
    for load in loads[:2]:
        cfg.loads = [load]
        shares.append(float(v @ scaled_hessian(cfg) @ v - 1.0))
    cfg.loads = loads
    return tuple(shares)


@dataclass
class Candidate:
    position: np.ndarray       # external magnet, in-plane (forward, lateral), m
    angle: float               # dipole direction, rad from forward towards lateral
    L_inner: float
    L_outer: float
    u: np.ndarray
    stiffness_ratio: float
    tip_stiffness: float       # N/m
    alignment: tuple           # inner, outer tip magnet
    magnetic_energy: tuple     # -M.B of the inner, outer tip magnet, J

    @property
    def mode(self) -> str:
        return next(name for name, test in MODES.items() if test(self.alignment[0]))


def make_candidate(position, angle, L_inner, L_outer, solution: an.Solution) -> Candidate:
    inner, outer = solution.configuration.loads[:2]
    return Candidate(np.asarray(position, float), float((angle + np.pi) % (2 * np.pi) - np.pi), float(L_inner),
                     float(L_outer), solution.u_flat, solution.stiffness_ratio, tip_stiffness(solution.configuration),
                     (alignment(inner), alignment(outer)), (float(-inner.M @ inner.B), float(-outer.M @ outer.B)))


def match_target(scene, position, angle, L_inner, L_outer, u, target, max_iter=12):
    """Newton on (dipole angle, inner length) until the inner tip sits on the target."""
    for _ in range(max_iter):
        solution = scene.solve(position, angle, L_inner, L_outer, u)
        if not solution.converged:
            return None
        u = solution.u_flat
        error = target - scene.in_plane(solution.configuration.tips[0])
        if np.abs(error).max() < 1e-8:
            return make_candidate(position, angle, L_inner, L_outer, solution)
        J = solution.configuration.jacobian()[:3]
        d_moment = scene.moment * scene.direction(angle + np.pi / 2)
        axes = np.stack([scene.forward, scene.lateral])
        A = axes @ np.column_stack([J[:, 3:6] @ d_moment, J[:, 6]])
        step = np.linalg.lstsq(A, error, rcond=None)[0]
        step *= min(1.0, 0.2 / max(abs(step[0]), 1e-12), 0.01 / max(abs(step[1]), 1e-12))
        angle, L_inner = angle + step[0], L_inner + step[1]
        if not L_outer + 0.002 < L_inner < 0.150:
            return None
    return None


def configurations_at(scene, position, target, L_inner, L_outer, step_deg=10) -> list[Candidate]:
    """Every dipole angle that holds the target from one magnet position. The dipole is turned a full
    circle both ways, following the beam's shape, so both branches are seen where it has two."""
    found: list[Candidate] = []
    for sense in (1, -1):
        u, previous = None, None
        for k in range(360 // step_deg + 1):
            angle = sense * np.radians(k * step_deg)
            solution = scene.solve(position, angle, L_inner, L_outer, u)
            u = solution.u_flat
            miss = scene.in_plane(solution.configuration.tips[0])[1] - target[1]
            if previous is not None and previous[1] * miss < 0 and abs(miss - previous[1]) < 0.012:
                guess = previous[0] + (angle - previous[0]) * previous[1] / (previous[1] - miss)
                new = match_target(scene, position, guess, L_inner, L_outer, u, target)
                same = lambda c: (abs(np.angle(np.exp(1j * (c.angle - new.angle)))) < 1e-3
                                  and abs(c.L_inner - new.L_inner) < 1e-5)
                if new is not None and not any(same(c) for c in found):
                    found.append(new)
            previous = (angle, miss)
    return found


def _worker(job):
    return configurations_at(*job)


def find_configurations(scene, target, L_inner, L_outer, spacing=0.01) -> tuple[np.ndarray, list[Candidate]]:
    """Search a grid of magnet positions outside the keep-out circle, in parallel."""
    grid = [np.array([f, l]) for f in np.arange(-0.02, 0.2901, spacing) for l in np.arange(-0.20, 0.2001, spacing)
            if np.hypot(f, l) >= R_KEEPOUT_M and np.hypot(f - target[0], l - target[1]) <= MAX_TIP_DISTANCE_M]
    with Pool(N_WORKERS) as pool:
        results = pool.map(_worker, [(scene, g, target, L_inner, L_outer) for g in grid], chunksize=4)
    return np.array(grid), [c for r in results for c in r]


# ---------------------------------------------------------------------------
# Stability of one pose, with its inputs frozen
# ---------------------------------------------------------------------------
@dataclass
class _HeldTip:
    """A force on the inner tip, in the form Configuration expects of a load."""
    c: np.ndarray
    F: np.ndarray
    magnet: an.TipMagnet = an.INNER
    first: int = 0

    def __post_init__(self):
        self.M = self.B = self.tau = np.zeros(3)
        self.G = self.T = np.zeros((3, 3))


def _hold_tip(scene, c: Candidate, u, force, held_at, R0, max_iter=40):
    """Least-energy shape with the inner tip held at (lateral, out of plane); returns (u, force, energy)."""
    n, across = 3 * an.N_SEG, np.stack([scene.lateral, scene.normal])
    for _ in range(max_iter):
        cfg = an.Configuration(u, c.L_inner, c.L_outer, scene.point(c.position),
                               scene.moment * scene.direction(c.angle), scene.p0, R0)
        tip, energy = cfg.tips[0], cfg.energy()
        D = across @ cfg.lever(tip, 0, an.N_SEG)
        cfg.loads = cfg.loads + [_HeldTip(tip, force @ across)]
        residual = np.r_[cfg.gradient(), across @ (tip - scene.p0) - held_at]
        H = cfg.hessian()
        K = np.block([[H, -D.T], [D, np.zeros((2, 2))]])
        scale = np.r_[1.0 / np.sqrt((cfg.h[:, None] * an.K_SEG).reshape(-1)), 1e-4, 1e-4]
        step = -scale * np.linalg.solve(scale[:, None] * K * scale, scale * residual)
        size = np.abs(step[:n]).max()
        if size < 1e-6 and np.abs(residual[n:]).max() < 1e-9:
            free = np.linalg.qr(D.T, mode="complete")[0][:, 2:]       # the motions the held tip still allows
            return (u, force, energy) if np.linalg.eigvalsh(free.T @ H @ free)[0] > 0 else None
        t = min(1.0, 8.0 / size)
        u, force = u + t * step[:n], force + t * step[n:]
    return None


def energy_map(scene, c: Candidate, reach=0.036, step=0.002):
    """Energy with the inner tip held at each (lateral, out-of-plane) point and the rest of the beam free.
    Returns lateral (n,), out_of_plane (m,) from 0 up (the other side mirrors it), and the energy above
    the current shape (m, n). Its minima are stable shapes."""
    start = scene.solve(c.position, c.angle, c.L_inner, c.L_outer, c.u).configuration
    here, E0 = scene.in_plane(start.tips[0])[1], start.energy()
    lateral = here + step * np.arange(np.ceil((-reach - here) / step), np.floor((reach - here) / step) + 1)
    normal = step * np.arange(int(reach / step) + 1)
    energy = np.full((len(normal), len(lateral)), np.nan)
    i0 = int(np.argmin(np.abs(lateral - here)))
    guesses, queue = {(0, i0): (c.u, np.zeros(2))}, [(0, 0, i0)]
    while queue:                                                     # outwards from the current shape
        _, j, i = heapq.heappop(queue)
        held = _hold_tip(scene, c, *guesses[j, i], np.array([lateral[i], normal[j]]), start.R[0])
        if held is None:
            continue
        energy[j, i] = held[2] - E0
        for a, b in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
            if 0 <= a < len(normal) and 0 <= b < len(lateral) and (a, b) not in guesses:
                guesses[a, b] = held[:2]
                heapq.heappush(queue, (a**2 + (b - i0) ** 2, a, b))
    return lateral, normal, energy


def other_shapes(scene, c: Candidate, n_starts=100) -> list[dict]:
    """Every other stable shape of the beam for these inputs, from random 3D starts."""
    rng, found = np.random.default_rng(0), []
    tip = lambda s: np.array([scene.lateral, scene.normal]) @ (s.configuration.tips[0] - scene.p0)
    current = scene.solve(c.position, c.angle, c.L_inner, c.L_outer, c.u)
    known = [tip(current)]
    for _ in range(n_starts):
        u = np.zeros((an.N_SEG, 3))
        bend = np.abs(an.AXIAL) < 0.5
        u[:, bend] = rng.uniform(-30, 30, 2) + rng.normal(size=(an.N_SEG, 2)) * 8.0
        s = scene.solve(c.position, c.angle, c.L_inner, c.L_outer, u)
        if s.converged and all(np.abs(tip(s) - k).max() > 1e-4 for k in known):
            known.append(tip(s))
            found.append({"lateral_mm": 1e3 * known[-1][0], "out_of_plane_mm": 1e3 * known[-1][1],
                          "energy_uJ": 1e6 * (s.configuration.energy() - current.configuration.energy())})
    return found


def barrier(lateral, normal, energy, here, other: dict) -> float:
    """Energy (J) that takes the tip from the current shape to the other one along the easiest path."""
    cell = lambda y, z: (int(np.argmin(np.abs(normal - z))), int(np.argmin(np.abs(lateral - y))))
    start, goal = cell(here, 0.0), cell(1e-3 * other["lateral_mm"], abs(1e-3 * other["out_of_plane_mm"]))
    seen, queue = set(), [(0.0, start)]
    while queue:
        height, (j, i) = heapq.heappop(queue)
        if (j, i) == goal:
            return height
        if (j, i) in seen:
            continue
        seen.add((j, i))
        for a in (j - 1, j, j + 1):
            for b in (i - 1, i, i + 1):
                if 0 <= a < len(normal) and 0 <= b < len(lateral) and np.isfinite(energy[a, b]):
                    heapq.heappush(queue, (max(height, energy[a, b]), (a, b)))
    return float("nan")


def turn_before_snap(scene, c: Candidate, jump_m=0.003) -> tuple:
    """Degrees the dipole can turn (+, -) before the tip swings away; None if it never does within 180.
    A tiny random bend is added at each step, so the beam cannot balance on an unstable planar shape."""
    limits, rng = [], np.random.default_rng(0)
    for sense in (1, -1):
        u, last, limit = c.u, None, None
        for k in range(1, 181):
            solution = scene.solve(c.position, c.angle + sense * np.radians(k), c.L_inner, c.L_outer,
                                   u + 1e-4 * rng.normal(size=u.size))
            tip, u = solution.configuration.tips[0], solution.u_flat
            if last is not None and np.linalg.norm(tip - last) > jump_m:
                limit = k
                break
            last = tip
        limits.append(limit)
    return tuple(limits)


# ---------------------------------------------------------------------------
# From one pose to another without moving the tip
# ---------------------------------------------------------------------------
def route(scene, start: Candidate, goal: Candidate, candidates: list[Candidate], target, spacing=0.01) -> list[Candidate]:
    """Magnet poses leading from `start` to `goal` while the inner tip stays on the target.

    Neighbouring grid poses with a similar dipole angle are linked and the shortest chain is taken,
    counting poses with a softer tip as longer. It is then followed in small steps, and the tip target is
    solved again at each one, so a gap in the chain would show up as a failure."""
    nodes = [start] + candidates
    turn = lambda a, b: abs(np.angle(np.exp(1j * (a.angle - b.angle))))
    linked = lambda a, b: np.linalg.norm(a.position - b.position) <= 1.5 * spacing and turn(a, b) <= np.radians(40)
    goal_index = next(i for i, c in enumerate(nodes) if c is goal)
    cost, previous, queue = {0: 0.0}, {}, [(0.0, 0)]
    while queue:
        d, i = heapq.heappop(queue)
        if d > cost[i]:
            continue
        for j, other in enumerate(nodes):
            if j != i and linked(nodes[i], other) and d + 1.0 / other.tip_stiffness < cost.get(j, np.inf):
                cost[j], previous[j] = d + 1.0 / other.tip_stiffness, i
                heapq.heappush(queue, (cost[j], j))
    if goal_index not in cost:
        return []
    chain = [goal_index]
    while chain[-1] != 0:
        chain.append(previous[chain[-1]])
    chain = [nodes[i] for i in reversed(chain)]

    size = np.array([0.01, 0.01, 0.2, 0.003])                 # typical changes of (forward, lateral, angle, L_inner)
    pack = lambda c: np.r_[c.position, c.angle, c.L_inner]
    x, u, path = pack(chain[0]), chain[0].u, [chain[0]]
    for b in chain[1:]:
        delta = pack(b) - x
        delta[2] = np.angle(np.exp(1j * delta[2]))
        n = int(np.ceil(max(abs(delta[2]) / np.radians(2), np.abs(delta[:2]).max() / 0.001)))
        for _ in range(n):
            x = x + delta / n
            for _ in range(10):
                solution = scene.solve(x[:2], x[2], x[3], start.L_outer, u)
                error = target - scene.in_plane(solution.configuration.tips[0])
                if np.abs(error).max() < 1e-8:
                    break
                J = solution.configuration.jacobian()[:3]
                columns = np.column_stack([J[:, :3] @ scene.forward, J[:, :3] @ scene.lateral,
                                           J[:, 3:6] @ (scene.moment * scene.direction(x[2] + np.pi / 2)), J[:, 6]])
                x = x + size * (np.linalg.pinv(np.stack([scene.forward, scene.lateral]) @ columns * size) @ error)
            if not solution.converged or np.abs(error).max() > 1e-8:
                raise RuntimeError(f"the route breaks at magnet {1e3 * x[:2]} mm, dipole {np.degrees(x[2]):.0f} deg")
            u = solution.u_flat
            path.append(make_candidate(x[:2], x[2], x[3], start.L_outer, solution))
    return path


def best_of_each_mode(candidates: list[Candidate]) -> dict[str, Candidate]:
    return {mode: max((c for c in candidates if c.mode == mode), key=lambda c: c.tip_stiffness)
            for mode in MODES if any(c.mode == mode for c in candidates)}


def start_state(scene) -> tuple[Candidate, np.ndarray]:
    """The magnet pose dual_catheter_mpc_sim.py starts from, and the inner tip position it holds."""
    import dual_catheter_mpc_sim as mpc
    position, angle = np.array([mpc.P_FORWARD_M, mpc.P_LATERAL_M]), np.pi - np.radians(mpc.ALPHA_INIT_DEG)
    solution = scene.solve(position, angle, mpc.L_INNER_INIT_M, mpc.L_OUTER_INIT_M)
    return (make_candidate(position, angle, mpc.L_INNER_INIT_M, mpc.L_OUTER_INIT_M, solution),
            scene.in_plane(solution.configuration.tips[0]))


def describe(scene, name, c: Candidate) -> dict:
    cfg = scene.solve(c.position, c.angle, c.L_inner, c.L_outer, c.u).configuration
    lateral, normal, energy = energy_map(scene, c)
    others = other_shapes(scene, c)
    for other in others:
        other["barrier_uJ"] = 1e6 * barrier(lateral, normal, energy, scene.in_plane(cfg.tips[0])[1], other)
    ratio_in, ratio_out = plane_ratios(scene, cfg)
    share_inner, share_outer = stability_shares(cfg)
    return {"name": name, "mode": c.mode, "magnet_forward_mm": 1e3 * c.position[0], "magnet_lateral_mm": 1e3 * c.position[1],
            "dipole_deg": float(np.degrees(c.angle)), "L_inner_mm": 1e3 * c.L_inner, "L_outer_mm": 1e3 * c.L_outer,
            "magnet_to_tip_mm": 1e3 * float(np.linalg.norm(scene.point(c.position) - cfg.tips[0])),
            "tip_stiffness": c.tip_stiffness, "stiffness_ratio": c.stiffness_ratio,
            "ratio_in_plane": ratio_in, "ratio_out_of_plane": ratio_out,
            "share_inner": share_inner, "share_outer": share_outer,
            "alignment_inner": c.alignment[0], "alignment_outer": c.alignment[1],
            "magnetic_energy_inner_uJ": 1e6 * c.magnetic_energy[0], "magnetic_energy_outer_uJ": 1e6 * c.magnetic_energy[1],
            "other_shapes": others, "turn_before_snap_deg": turn_before_snap(scene, c),
            "map": {"lateral_mm": (1e3 * lateral).tolist(), "out_of_plane_mm": (1e3 * normal).tolist(),
                    "energy_uJ": (1e6 * energy).tolist()}, "u": c.u.tolist()}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scene = load_scene()
    start, target = start_state(scene)
    grid, candidates = find_configurations(scene, target, start.L_inner, start.L_outer)
    chosen = {"current start": start, **best_of_each_mode(candidates)}
    with Pool(len(chosen)) as pool:
        rows = pool.starmap(describe, [(scene, name, c) for name, c in chosen.items()])
    path = route(scene, start, chosen["attract"], candidates, target)

    print(f"\nInner tip held at forward {1e3 * target[0]:.1f}, lateral {1e3 * target[1]:.1f} mm; outer length "
          f"{1e3 * start.L_outer:.0f} mm; {len(grid)} magnet positions, {len(candidates)} configurations")
    for mode in MODES:
        k = [c.tip_stiffness for c in candidates if c.mode == mode]
        r = [c.stiffness_ratio for c in candidates if c.mode == mode]
        if k:
            print(f"  {mode:8s} {len(k):4d} configurations, tip stiffness {min(k):.4f} to {max(k):.3f} N/m, stiffness "
                  f"ratio {min(r):.2f} to {max(r):.2f}")
    for d in rows:
        others = "; ".join(f"at lateral {o['lateral_mm']:+.0f}, out of plane {o['out_of_plane_mm']:+.0f} mm, energy "
                           f"{o['energy_uJ']:+.1f} uJ, barrier {o['barrier_uJ']:.1f} uJ" for o in d["other_shapes"])
        missing = np.isnan(np.array(d["map"]["energy_uJ"])).sum()
        print(f"  {d['name']:14s} magnet ({d['magnet_forward_mm']:.0f}, {d['magnet_lateral_mm']:.0f}) mm, dipole "
              f"{d['dipole_deg']:+.0f} deg, {d['magnet_to_tip_mm']:.0f} mm from the tip | tip stiffness "
              f"{d['tip_stiffness']:.3f} N/m | ratio {d['stiffness_ratio']:.2f} (in plane {d['ratio_in_plane']:.2f}, out "
              f"{d['ratio_out_of_plane']:.2f}; inner magnet {d['share_inner']:+.2f}, outer {d['share_outer']:+.2f}) | "
              f"alignment {d['alignment_inner']:+.2f}/"
              f"{d['alignment_outer']:+.2f} | turn before snap {d['turn_before_snap_deg']} deg | other shapes: "
              f"{others or 'none'} | {missing} map points missing")
    if path:
        k, jump = np.array([c.tip_stiffness for c in path]), max(np.abs(a.u - b.u).max() for a, b in zip(path, path[1:]))
        print(f"  from the current start to the best attracting pose with the tip held still: {len(path)} poses, tip "
              f"stiffness {k[0]:.3f} to {k[-1]:.3f} N/m, lowest {k.min():.3f}, stiffness ratio at least "
              f"{min(c.stiffness_ratio for c in path):.2f}, largest shape change {jump:.2f} rad/m, closest to the insertion "
              f"point {1e3 * min(np.linalg.norm(c.position) for c in path):.0f} mm")
    (OUT_DIR / "configurations.json").write_text(json.dumps({
        "target_mm": (1e3 * target).tolist(), "L_outer_mm": 1e3 * start.L_outer, "grid_mm": (1e3 * grid).tolist(),
        "chosen": rows,
        "beam_mm": (1e3 * scene.in_plane(scene.solve(start.position, start.angle, start.L_inner, start.L_outer,
                                                     start.u).configuration.p)).tolist(),
        "route": [[*(1e3 * c.position), float(np.degrees(c.angle)), 1e3 * c.L_inner, c.stiffness_ratio,
                   c.tip_stiffness] for c in path],
        "all": [[*(1e3 * c.position), float(np.degrees(c.angle)), 1e3 * c.L_inner, c.stiffness_ratio, *c.alignment,
                 c.tip_stiffness] for c in candidates]}))
    print(f"Wrote {OUT_DIR / 'configurations.json'}")


if __name__ == "__main__":
    main()
