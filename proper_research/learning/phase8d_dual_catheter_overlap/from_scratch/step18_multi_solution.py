"""Step 18. The multi-solution MPC: one plan for each way to hold the tip that the map finds. The cheapest is
followed, and the others are kept up to date."""
import os
import pickle
import tempfile
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from step01_instrument import to_local
from step10_arm import DIPOLE
from step14_state import BELIEF, look
from step15_linear import RealBeam, example, run, summary
from step16_plan import KEPT, PlanController, local_plan, plan_from, settle, usable
from step17_map import KINDS, Map

# steps between updates of the plans that are not followed, and between look-ups in the map
UPDATE, LOOK_UP = 8, 48
WORTH = 2.0  # a plan that costs more than this many times the one that is followed is forgotten
SWITCH_GAIN = 0.02  # change to another plan only if it costs at least this part less


def plan_along(the_map, V, kind, now, z, u, v_last, a, iterations=200, belief=BELIEF):
    """The cheapest way on the map to a last pose of this kind, as a plan. None if there is no way, or if SQP
    does not make a good plan of it."""
    found = the_map.route(V, now, z, a)
    plan = found and plan_from(the_map.path, now, *the_map.motion(found[1], now, z, u), KINDS[kind], belief)
    if plan is None:
        return None
    plan = settle(plan, now, z, v_last, iterations, belief)
    return plan if usable(plan, belief) else None


def same_solution(a, b):
    """Whether two plans end with the magnet at nearly the same place, with nearly the same dipole."""
    (r, R), (r2, R2) = a.states[-1].magnet, b.states[-1].magnet
    return np.linalg.norm(r - r2) < 0.020 and (R @ DIPOLE) @ (R2 @ DIPOLE) > np.cos(np.radians(20))


def different(plans):
    """The cheapest first, and none twice."""
    kept, limit = [], np.inf
    for plan in sorted((p for p in plans if p is not None), key=lambda p: p.cost):
        if plan.cost < limit and not any(same_solution(plan, other) for other in kept):
            kept.append(plan)
            limit = WORTH * kept[0].cost
    return kept


class MultiSolutionMPC(PlanController):
    def __init__(self, path, plans, the_map, values):
        super().__init__(path, plans[0])
        self.others, self.map, self.values, self.switches = plans[1:], the_map, values, []

    def step(self, now, z, u, belief=BELIEF):
        command = super().step(now, z, u, belief)  # one SQP iteration for the plan that is followed
        if not now or now % UPDATE or now >= self.path.steps:
            return command
        here = look(z, u, belief)
        if now % LOOK_UP == 0 and here:  # is there another way by now?
            known = [plan.name for plan in [self.plan, *self.others]]
            for kind, V in enumerate(self.values):
                if KINDS[kind] not in known:
                    new = plan_along(self.map, V, kind, now, z, u, command, here.alignment, 16, belief)
                    self.others += [new] if new else []
        plans = [self.improved(plan, now, z, belief, 2, 3) for plan in self.others]
        plans = [plan for plan in plans if plan.parts and plan.parts["robot"] < KEPT]
        plans = [plan for plan in different([self.plan, *plans]) if plan is not self.plan]
        if plans and plans[0].cost < (1.0 - SWITCH_GAIN) * self.plan.cost:
            self.switches.append((now, self.plan.name, plans[0].name))
            self.plan, plans = plans[0], [self.plan, *plans[1:]]
            command = self.command(now, z)
        self.others = plans
        return command


# the map and the plans of the example, for step 20
FILE = Path(tempfile.gettempdir()) / f"from_scratch_plans{os.environ.get('COMPILED', '')}.pkl"


def first_plans(path, z, u):
    """The map, the values of its poses for each kind of end, and the plans from the start, on all cores."""
    with Pool() as pool:
        the_map = Map(path, lambda job, jobs: pool.starmap(job, jobs, chunksize=1))
        values, a = pool.map(the_map.value, range(len(KINDS))), look(z, u).alignment
        local = pool.apply_async(local_plan, (path, z, u))
        jobs = [(the_map, V, kind, 0, z, u, np.zeros(8), a) for kind, V in enumerate(values)]
        plans = pool.starmap(plan_along, jobs, chunksize=1)
        return the_map, values, [plan for plan in plans if plan is not None] + [local.get()]


if __name__ == "__main__":
    path, z, u = example()
    clock = perf_counter()
    the_map, values, found = first_plans(path, z, u)
    pickle.dump((path, z, u, the_map, values, found), open(FILE, "wb"))
    print(f"{len(found)} plans ({perf_counter() - clock:.0f} s):")
    for plan in found:
        end = plan.states[-1]
        print(f"   {plan.name:15s}: cost {plan.cost:5.2f}; in the end magnet at "
              f"{np.round(1e3 * to_local(end.magnet[0]))} mm, k {1e3 * np.exp(end.log_k):.1f} mN/m, "
              f"alignment {end.alignment:+.2f}")
    plans, clock = different(found), perf_counter()
    print("different from each other, and worth keeping:", [plan.name for plan in plans])
    controller = MultiSolutionMPC(path, plans, the_map, values)
    log = run(controller, path, RealBeam(z, u))
    print(f"multi-solution MPC: {summary(log)}  ({perf_counter() - clock:.0f} s)")
    for now, old, new in controller.switches:
        print(f"   changed from '{old}' to '{new}' at step {now}")
