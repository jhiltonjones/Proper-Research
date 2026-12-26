"""Step 22. Letting go of the tip and taking hold of it again. Where the two tip magnets are about 5.5 mm
apart, their opposite moments cancel each other: the external magnet can turn as it likes, and the tip hardly
moves. So while the tip waits at the start of its path, the robot can get from any pose to the best one of the
map. Run it with LIGHT=1."""
import os
import pickle
import tempfile
from dataclasses import replace

import numpy as np

from step01_instrument import SOURCE, to_local, to_world
from step07_solve import solve
from step10_arm import DIPOLE, arm, joints_for
from step11_limits import HEAD, MAGNET_STEP, STEP
from step14_state import Path
from step16_plan import plan_from, settle
from step17_map import KINDS
from step18_multi_solution import good

OFF = 0.0055  # m between the two tip magnets: the catheter is switched off
LOGS = os.path.join(tempfile.gettempdir(), "from_scratch_regrasp.pkl")  # the example, for the figures


def moved_by_turning(apart):
    """The magnet above the head turns into six directions. Returns the largest distance between two of the
    six places of the tip (m), if the tip magnets are `apart` from each other."""
    place, six = to_world(HEAD.touching([0.3, 0.0, 1.0])), np.vstack([np.eye(3), -np.eye(3)])
    beams = [solve(np.r_[place, SOURCE * d, 0.080, 0.080 - apart]) for d in six]
    tips = np.array([beam.tips[0] for beam in beams])
    return np.linalg.norm(tips[:, None] - tips, axis=2).max()


def switched_off(z, place, dipole, L_inner, L_outer):
    """z at every step on a way to another pose of the magnet: the outer catheter is fed until the tip magnets
    are OFF apart, the external magnet goes round the head while it turns, and the outer catheter is drawn
    back. None if the arm cannot do that."""
    r, R, _ = arm(z[:6])
    ends, dipoles = np.array([to_local(r), place]), np.array([R @ DIPOLE, dipole])
    sides = np.array([HEAD.distance(p)[1] for p in ends])  # where the skin faces at both ends of the way,
    more = ends - [HEAD.touching(side) for side in sides]  # and how far they are from touching it there
    heading, rise = np.arctan2(dipoles[:, 1], dipoles[:, 0]), np.arcsin(dipoles[:, 2])
    turn = (heading[1] - heading[0] + np.pi) % (2 * np.pi) - np.pi  # about the vertical, the short way
    mix = lambda pair, part: (1.0 - part) * pair[0] + part * pair[1]
    stops = [z, np.r_[z[:7], max(z[7], z[6] - OFF)]]
    steps = [0.0, (stops[1][7] - z[7]) / STEP[7]]
    for part in np.linspace(0.025, 1.0, 40):
        along, up, inner = heading[0] + part * turn, mix(rise, part), mix((z[6], L_inner), part)
        d = np.array([np.cos(up) * np.cos(along), np.cos(up) * np.sin(along), np.sin(up)])
        q = joints_for(stops[-1][:6], to_world(HEAD.touching(mix(sides, part)) + mix(more, part)), d)
        if q is None:
            return None
        before, now = arm(stops[-1][:6]), arm(q)
        turned = np.arccos(np.clip((before[1] @ DIPOLE) @ (now[1] @ DIPOLE), -1.0, 1.0))
        steps.append(max(np.abs(q - stops[-1][:6]).max() / STEP[0], turned / MAGNET_STEP[3],
                         np.abs(now[0] - before[0]).max() / MAGNET_STEP[0]))
        stops.append(np.r_[q, inner, max(inner - OFF, mix((z[7], L_outer), part))])
    steps.append((stops[-1][7] - L_outer) / STEP[7])
    stops.append(np.r_[stops[-1][:7], L_outer])
    when = np.cumsum(1.05 * np.array(steps))
    return np.column_stack([np.interp(np.arange(np.ceil(when[-1]) + 1), when, c) for c in np.array(stops).T])


def regrasp(the_map, z, u, run):
    """The plan that lets go of the tip and takes hold of it where the cheapest of all ways on the map starts.
    None if there is no good one."""
    V = min(run(the_map.value, [(kind,) for kind in range(len(KINDS))]), key=lambda V: V[0].min())
    best = int(np.argmin(V[0]))  # from this pose, the whole path costs least
    if not np.isfinite(V[0, best]):
        return None
    there = np.r_[the_map.q[best], the_map.L_inner[best], the_map.L_outer[best]]
    first = switched_off(z, the_map.place[best], the_map.dipole[best], *there[6:])
    if first is None:
        return None
    wait = 8 * int(np.ceil((len(first) - 1) / 8))  # so long the tip has to wait
    first = first[np.minimum(np.arange(wait), len(first) - 1)]
    there[:6] = first[-1, :6]  # the last joint may have made a turn more
    then, strains = the_map.motion(the_map.route(V, there, the_map.a[best])[1], there, the_map.u[best])
    part = (np.arange(wait) / wait)[:, None, None]  # switched off, the solver starts from a straight beam
    before = np.where(part < 0.1, u, np.where(part > 0.9, the_map.u[best], 0.0))
    path = replace(the_map.path, wait=wait)
    plan = plan_from(path, np.vstack([first, then]), np.concatenate([before, strains]), "regrasp")
    plan = plan and settle(plan, 0, z, np.zeros(8))
    return plan if plan and good(plan) else None


if __name__ == "__main__":
    from multiprocessing import Pool
    from time import perf_counter

    from step13_hold import start_state
    from step15_linear import RealBeam, run, summary
    from step16_plan import PlanController, local_plan
    from step17_map import Map
    from step18_multi_solution import describe

    gaps = 0.003, 0.004, 0.005, 0.006, 0.007, 0.010, 0.020
    print("tip magnets apart (mm):   " + "".join(f"{1e3 * gap:6.0f}" for gap in gaps))
    moved = [1e3 * moved_by_turning(gap) for gap in gaps]
    print("turning moves the tip by  " + "".join(f"{distance:6.2f}" for distance in moved) + " mm")

    path = Path(((87, 0, 0), (92, -11, 3), (104, -13, 2), (113, -5, 6), (115, 3, 12)))
    z, u = start_state(np.array([0.165, 0.0675, 0.0638]), path.at([0.0])[0], 0.075, pull=False)
    clock = perf_counter()
    with Pool() as pool:
        run_all = lambda job, jobs: pool.starmap(job, jobs, chunksize=1)
        the_map = Map(path, run_all)
        print(f"another path, and a start that pushes. Map: {len(the_map.cost)} poses "
              f"({perf_counter() - clock:.0f} s)")
        plans, logs = [local_plan(path, z, u), regrasp(the_map, z, u, run_all)], {}
    for plan in plans:
        print(f"{plan.name}: {describe(plan)}")
        log = run(PlanController(plan.path, plan), plan.path, RealBeam(z, u))
        wait, gap = plan.path.wait, 1e3 * (log["z"][:, 6] - log["z"][:, 7])
        logs[plan.name] = wait, log
        told = f"\n   {summary(log)}"
        if wait:
            moved = 1e3 * log["error"][:wait].max()
            told += (f"\n   the tip waits for {0.1 * wait:.1f} s, and moves by {moved:.2f} mm meanwhile; "
                     f"the tip magnets come as close as {gap[:wait].min():.1f} mm")
        print(told[1:])
    pickle.dump(logs, open(LOGS, "wb"))
    print(f"({perf_counter() - clock:.0f} s)")
