"""Step 18. The multi-solution MPC. Before the robot moves, the map tells which ways to hold the tip there are at the
end of the path, and how to get to each of them. The cheapest becomes a plan. The robot follows it if it costs less
than the local plan of step 16. If neither is good, the tip waits."""
import os
import pickle
import tempfile
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from step01_instrument import LIGHT, to_local
from step14_state import look
from step15_linear import KNEE, RealBeam, example, run, summary
from step16_plan import PlanController, local_plan, plan_from, settle, usable
from step17_map import KINDS, Map

WAITS = 0, 8, 16, 24, 32, 48, 64, 96, 128  # steps for which the tip may wait at the start of its path


def routes_from(the_map, z, a, run):
    """(cost, kind, way) for every kind of last pose that the robot can get to, the cheapest first."""
    values = run(the_map.value, [(kind,) for kind in range(len(KINDS))])
    found = [(kind, the_map.route(V, z, a)) for kind, V in enumerate(values)]
    return sorted((route[0], kind, route[1]) for kind, route in found if route is not None)


def good(plan):
    """A plan can keep all limits by letting the tip go. So look at the tip as well."""
    off = np.array([s.tip for s in plan.states]) - plan.path.goal(plan.times)
    return np.linalg.norm(off, axis=1).max() < KNEE and usable(plan)


def plan_along(the_map, kind, way, z, u):
    """A way on the map as a plan. None if SQP does not make a good plan of it."""
    plan = plan_from(the_map.path, *the_map.motion(way, z, u), KINDS[kind])
    plan = plan and settle(plan, 0, z, np.zeros(8))
    return plan if plan and good(plan) else None


def plan_ahead(the_map, z, u, run):
    """The local plan, and the cheapest way on the map that makes a plan: those of them that are good, the cheapest
    first. The robot follows that one. If there is none, the tip waits, as briefly as possible. If that does not help
    either, the list is empty, and the robot must not start from here."""
    a, plans = look(z, u).alignment, []
    for wait in WAITS:
        later = the_map.waiting(wait)
        plans = [plan for plan in [local_plan(later.path, z, u)] if good(plan)]
        for _, kind, way in routes_from(later, z, a, run):
            plan = plan_along(later, kind, way, z, u)
            if plan is not None:
                plans.append(plan)
                break
        if plans:
            break
    return sorted(plans, key=lambda plan: plan.cost)


# the plan and the map of the example, for step 20 and for the figures
FILE = Path(tempfile.gettempdir()) / f"from_scratch_plan{'_light' * LIGHT}{os.environ.get('COMPILED', '')}.pkl"


def describe(plan):
    end = plan.states[-1]
    return (f"cost {plan.cost:5.2f}; in the end magnet at {np.round(1e3 * to_local(end.magnet[0]))} mm, "
            f"k {1e3 * np.exp(end.log_k):.1f} mN/m, alignment {end.alignment:+.2f}")


if __name__ == "__main__":
    path, z, u = example()
    clock = perf_counter()
    with Pool() as pool:
        run_all = lambda job, jobs: pool.starmap(job, jobs, chunksize=1)
        the_map = Map(path, run_all)
        print(f"map: {len(the_map.cost)} poses ({perf_counter() - clock:.0f} s)")
        clock = perf_counter()
        plans = plan_ahead(the_map, z, u, run_all)
        plan = plans[0]
        print(f"plans if the tip waits for {0.1 * plan.path.wait:.1f} s ({perf_counter() - clock:.0f} s):")
        for found in plans:
            print(f"   {found.name:15s}: {describe(found)}")
        pickle.dump((plan.path, z, u, plan, the_map), open(FILE, "wb"))
        print("all ways on the map, made into plans:")
        for wait in sorted({plan.path.wait, 16}):
            later = the_map.waiting(wait)
            routes = routes_from(later, z, look(z, u).alignment, run_all)
            ways = run_all(plan_along, [(later, kind, way, z, u) for _, kind, way in routes])
            print(f"   wait {0.1 * wait:.1f} s:" + " none" * (not routes))
            for (_, kind, _), found in zip(routes, ways):
                print(f"      {KINDS[kind]:15s}: {describe(found) if found else 'SQP finds no plan'}")
    clock = perf_counter()
    log = run(PlanController(plan.path, plan), plan.path, RealBeam(z, u))
    print(f"multi-solution MPC: {summary(log)}  ({perf_counter() - clock:.0f} s)")
