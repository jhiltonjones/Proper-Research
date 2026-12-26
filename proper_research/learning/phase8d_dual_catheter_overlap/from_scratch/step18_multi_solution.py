"""Step 18. The multi-solution MPC. Before the robot moves, the map tells which ways to hold the tip there are at the
end of the path, and how to get to each of them. The cheapest becomes the plan. If there is no way yet, the tip
waits."""
import os
import pickle
import tempfile
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from step01_instrument import to_local
from step14_state import look
from step15_linear import RealBeam, example, run, summary
from step16_plan import PlanController, local_plan, plan_from, settle, usable
from step17_map import KINDS, Map

WAITS = 0, 8, 16, 24, 32, 48, 64, 96, 128  # steps for which the tip may wait at the start of its path


def routes_from(the_map, z, a, run):
    """(cost, kind, way) for every kind of last pose that the robot can get to, the cheapest first."""
    values = run(the_map.value, [(kind,) for kind in range(len(KINDS))])
    found = [(kind, the_map.route(V, z, a)) for kind, V in enumerate(values)]
    return sorted((route[0], kind, route[1]) for kind, route in found if route is not None)


def plan_along(the_map, kind, way, z, u):
    """A way on the map as a plan. None if SQP does not make a good plan of it."""
    plan = plan_from(the_map.path, *the_map.motion(way, z, u), KINDS[kind])
    plan = plan and settle(plan, 0, z, np.zeros(8))
    return plan if plan and usable(plan) else None


def plan_ahead(the_map, z, u, run):
    """The plan that the robot follows. If the map has no way, however long the tip waits, it is the plan that needs
    no map (step 16). None: the robot must not start from here."""
    a = look(z, u).alignment
    for wait in WAITS:
        later = the_map.waiting(wait)
        for _, kind, way in routes_from(later, z, a, run):
            plan = plan_along(later, kind, way, z, u)
            if plan is not None:
                return plan
    plan = local_plan(the_map.path, z, u)
    return plan if usable(plan) else None


# the plan and the map of the example, for step 20 and for the figures
FILE = Path(tempfile.gettempdir()) / f"from_scratch_plan{os.environ.get('COMPILED', '')}.pkl"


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
        plan = plan_ahead(the_map, z, u, run_all)
        print(f"plan: '{plan.name}' after a wait of {0.1 * plan.path.wait:.1f} s ({perf_counter() - clock:.0f} s)")
        pickle.dump((plan.path, z, u, plan, the_map), open(FILE, "wb"))
        print("all solutions with this wait:")
        later = the_map.waiting(plan.path.wait)
        routes = routes_from(later, z, look(z, u).alignment, run_all)
        plans = run_all(plan_along, [(later, kind, way, z, u) for _, kind, way in routes])
    for (_, kind, _), found in zip(routes, plans):
        print(f"   {KINDS[kind]:15s}: {describe(found) if found else 'SQP finds no plan'}")
    clock = perf_counter()
    log = run(PlanController(plan.path, plan), plan.path, RealBeam(z, u))
    print(f"multi-solution MPC: {summary(log)}  ({perf_counter() - clock:.0f} s)")
