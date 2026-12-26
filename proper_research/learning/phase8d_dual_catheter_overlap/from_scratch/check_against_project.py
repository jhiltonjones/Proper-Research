"""Compares the steps with the project's own code. Use it on your own version of a step as well: it only uses the names that the steps define.

    python3 check_against_project.py            all steps
    python3 check_against_project.py 6 7 8      only these

Each line gives the largest relative difference. Steps 17, 18, 21 and 22 are left out: step 21 compares itself with
steps 7 to 9, and the others are simpler than the project's and do not give the same numbers. The Jacobian in contact
(step 19) may differ by up to 1 % in a sharp bend of the vessel, where the two versions smooth it differently."""
import contextlib
import io
import os
import sys
import tempfile
from importlib import import_module
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import scipy.sparse as sp

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "scripts")]
os.chdir(tempfile.gettempdir())  # one of the project's modules makes an empty folder wherever it is imported
with contextlib.redirect_stdout(io.StringIO()):
    import dual_catheter_adaptive as ad
    import dual_catheter_analytic as an
    import dual_catheter_configurations as conf
    import dual_catheter_multisolution_mpc as ms

FILES = {int(path.name[4:6]): path.stem for path in Path(__file__).resolve().parent.glob("step*.py")}
step = lambda n: import_module(FILES[n])
off = lambda mine, theirs: float(np.abs(np.asarray(mine) - theirs).max() / max(np.abs(theirs).max(), 1e-300))
rng, SCENE = np.random.default_rng(1), ms.SCENE


def random_theta():
    s1, unit = step(1), lambda: (lambda v: v / np.linalg.norm(v))(rng.normal(size=3))
    L_outer = rng.uniform(0.04, 0.09)
    apart = rng.uniform(5e-4, 4e-3) if rng.random() < 0.3 else rng.uniform(8e-3, 40e-3)
    return np.r_[s1.to_world([0.1, 0.0, 0.0] + 0.1 * unit()), s1.SOURCE * unit(), L_outer + apart, L_outer]


def random_beams(count=20):
    """The same random shape in both versions."""
    for _ in range(count):
        theta, u = random_theta(), rng.normal(0, 8, 3 * an.N_SEG)
        yield step(6).Beam(u, theta), an.Configuration(u, theta[6], theta[7], theta[:3], theta[3:6], SCENE.p0, step(1).R0)


def solved(count=20):
    """The same stable shape in both versions. Left out: beams that fall onto the external magnet, where a
    dipole has no lowest energy."""
    while count:
        theta = random_theta()
        mine, theirs = step(7).solve(theta), an.solve(theta[6], theta[7], theta[:3], theta[3:6], SCENE.p0, SCENE.q0)
        near = np.linalg.norm(theirs.configuration.tips - theta[:3], axis=1).min()
        if theirs.converged and theirs.stiffness_ratio > 0.05 and near > 0.03:
            count -= 1
            yield mine, theirs


def step1():
    s = step(1)
    yield "stiffness of a segment", off(np.vstack([np.tile(s.K_INNER + s.K_OUTER, (14, 1)), np.tile(s.K_INNER, (10, 1))]), an.K_SEG)
    yield "lengths of the segments", off(s.DH_DL, an.DH_DL)
    yield "moments of the tip magnets", max(off(s.INNER.moment, an.INNER.moment_body), off(s.OUTER.moment, an.OUTER.moment_body))
    yield "their weights", max(off(s.INNER.weight, an.INNER.weight_n), off(s.OUTER.weight, an.OUTER.weight_n))
    yield "external magnet", off(s.SOURCE, SCENE.moment)
    yield "start of the beam", off(s.P0, SCENE.p0)


def step2():
    w = rng.normal(size=(24, 3))
    for name, mine, theirs in zip(("exponential", "left Jacobian"), step(2).rotation(w), an._rotation(w)):
        yield name, off(mine, theirs)


def step3():
    for mine, theirs in random_beams():
        yield "nodes", off(mine.p, theirs.p)
        yield "points where the segments turn", off(mine.pivot, theirs.pivot)
        yield "tips", off(mine.tips, theirs.tips)
        yield "d(tip)/d(strains)", off(mine.lever(mine.tips[0], 24), theirs.tip_strain_jacobian()[:3])


def step4():
    for _ in range(20):
        rho, m, M = 0.1 * rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)
        for name, mine, theirs in zip(("field", "gradient"), step(4).dipole(rho, m), an.dipole_field(rho, m)):
            yield name, off(mine, theirs)
        yield "curvature", off(step(4).curvature(rho, m, M), an.field_curvature(rho, m, M))


def step5():
    for mine, theirs in random_beams():
        for a, b in zip(mine.loads[:2], theirs.loads):
            yield "tip magnet in the field: force", off(a.F, b.F)
            yield "torque", off(a.tau, b.tau)
        yield "push between the magnets: force", off(mine.loads[2].F, theirs.loads[2].F)
        yield "energy", off(mine.loads[2].energy, theirs.loads[2].energy)
        yield "weights: force", max(off(a.F, b.F) for a, b in zip(mine.loads[3:], theirs.loads[3:]))


def step6():
    for mine, theirs in random_beams():
        yield "energy", off(mine.energy(), theirs.energy())
        yield "gradient", off(mine.gradient(), theirs.gradient())
        yield "Hessian", off(mine.hessian(), theirs.hessian())


def step7():
    for mine, theirs in solved():
        yield "strains", off(mine.u.reshape(-1), theirs.u_flat)
        yield "stiffness ratio", off(mine.ratios[0], theirs.stiffness_ratio)


def step8():
    for mine, theirs in random_beams():
        for name, a, b in zip(("dg/dtheta", "tips at fixed strains"), step(8).slopes_of_gradient(mine), theirs.parameter_derivatives()):
            yield name, max(off(a[:, i], b[:, i]) for i in range(8) if np.abs(b[:, i]).max() > 0)
    for mine, theirs in solved():
        yield "Jacobian", off(step(8).add_slopes(mine).J, theirs.configuration.jacobian())


def step9():
    for mine, theirs in solved():
        cfg = theirs.configuration
        yield "tip stiffness", off(step(9).tip_stiffness(mine)[0], conf.tip_stiffness(cfg))
        yield "alignment", abs(step(9).alignment(mine) - conf.alignment(cfg.loads[0]))
        if mine.ratios[0] > 0.2:
            du = -np.linalg.solve(cfg.hessian(), cfg.parameter_derivatives()[0])
            yield "slopes", off(step(9).stability_slopes(step(8).add_slopes(mine)), ms.mb.stability_slopes(cfg, du, *np.split(mine.theta, [3, 6])))


def step10():
    s = step(10)
    for q in rng.uniform(-2.5, 2.5, (20, 6)):
        r, R, J = s.arm(q)
        T, m, _, theirs = ms.magnet(q)
        yield "place and frame", max(off(r, T[:3, 3]), off(R, T[:3, :3]))
        yield "Jacobian", off(J, theirs)
        yield "dipole", off(s.theta_of(np.r_[q, 0.1, 0.075])[3:6], m)
    for _ in range(10):
        place, dipole = step(11).HEAD.touching([rng.uniform(-0.3, 0.8), rng.uniform(-1, 1), 1.0]), rng.normal(size=3) * [1, 1, 0.3]
        dipole /= np.linalg.norm(dipole)
        mine, theirs = s.joints_for(s.POSTURE, step(1).to_world(place), dipole @ step(1).AXES), ms.joints_near(s.POSTURE, place, dipole)
        yield "joints for a pose", off(mine, theirs) if mine is not None and theirs is not None else float((mine is None) != (theirs is None))


def step11():
    s = step(11)
    for p in rng.uniform(-0.25, 0.25, (50, 3)) + s.HEAD.centre:
        (a, n), (b, m) = s.HEAD.distance(p), ms.HEAD.distance(p)
        yield "distance to the head", max(abs(a - b), np.abs(n - m).max())
    for _ in range(10):
        q = step(10).POSTURE + rng.normal(0, 0.1, 6)
        T, _, axis, J = ms.magnet(q)
        (margins, slopes), (theirs, normals) = s.robot_margins(np.r_[q, 0.1, 0.075]), ms.robot_margins(T[:3, 3], axis)
        yield "margins", off(margins[:7], theirs)
        yield "their slopes", off(slopes[:7, :6], ms.robot_slopes(T[:3, 3], axis, normals, J))


def step12():
    for _ in range(10):
        B, q, A = rng.normal(size=(8, 8)), 5 * rng.normal(size=8), rng.normal(size=(12, 8))
        problem = sp.csr_matrix(B @ B.T + np.eye(8)), q, sp.csr_matrix(A), np.full(12, -1.0), np.full(12, 1.0), np.r_[np.zeros(6), np.ones(6)]
        yield "solution", off(step(12).solve_qp(*problem, band=7), ms.mb.solve_qp(*problem, band=7))


def step13():
    s1 = step(1)
    for path in step(14).PATHS.values():
        target = path.at([0.0])[0]
        mine, theirs = step(13).NaturalShape(s1.to_world(target), 0.05), ms.paths.NaturalShape(target, 0.05)
        for place in ([0.3, 0.0, 1.0], [0.2, 1.0, 0.0], [1.0, 0.0, 0.2]):
            place = step(11).HEAD.touching(place)
            share, ways = mine.two_ways(s1.to_world(place))
            dipoles, their_share, _, feeds = theirs.two_ways(place)
            yield "share of the dipole", off(share, their_share[0])
            for i, (dipole, L_inner, u) in enumerate(ways if share < 1.0 else []):
                yield "the two dipoles", off(s1.AXES @ dipole, dipoles[0, i])
                yield "their lengths", off(L_inner, feeds[0, i])
                pose = step(13).hold_tip(s1.to_world(place), dipole, L_inner, 0.05, s1.to_world(target), u)
                exact = ms.paths.hold_tip(place, dipoles[0, i], feeds[0, i], 0.05, u, target, 15)
                yield "found by only one", float((pose is None) != (exact is None))
                if pose is not None and exact is not None:
                    yield "dipole and length", max(off(s1.AXES @ pose[0], exact[0]), off(pose[1], exact[1]))


def their_path(name):
    return next(path for path in ms.paths.DESIGNED if path.name == name)


def step14():
    s = step(14)
    for name, mine in s.PATHS.items():
        theirs = ms.make_task(their_path(name)).path
        yield "goals", float(np.abs(mine.goals[:len(theirs)] - theirs[:len(mine.goals)]).max())
    _, z, u = step(15).example()
    for change in rng.normal(0, 0.3, (6, 8)):
        there = z + change * step(11).STEP
        mine, theirs = s.look(there, u), ms.evaluate((there, u, ms.HEAD, None))
        s.slopes(mine)
        same = [0, 4, 5, 6, 7, 8, 9, 1, 2, 3]                              # their order: insertion point, tips apart, ratios, head, table
        yield "tip", off(mine.tip, theirs.tip)
        yield "ln k", off(mine.log_k, theirs.log_k)
        yield "margins (but for 0.05 mm)", float(np.abs(mine.margins - theirs.margins[same]).max() > 0.0101)
        yield "slopes of the tip", off(mine.tip_slope, theirs.tip_slope)
        yield "slopes of ln k", off(mine.log_k_slope, theirs.log_k_slope)
        yield "slopes of the margins", off(mine.margin_slopes, theirs.margin_slopes[same])


def step15():
    path, z, u = step(15).example()
    task = ms.make_task(their_path("S-bend"))
    for name, options in (("inverse Jacobian", (1, False, False)), ("linear MPC", (15, True, False)), ("linear MPC, stability", (15, True, True))):
        mine, theirs = step(15).LinearController(path, options[0], options[2]), ms.LinearController(task, *options)
        there = z.copy()
        for now in range(5):
            v = mine.step(now, there, u)
            yield f"command, {name} (parts of the speed limit)", float(np.abs((v - theirs.step(now, there, u)) / step(11).STEP).max())
            there = there + v
    for v in rng.normal(size=(20, 8)) * step(11).STEP * 2:
        yield "allowed command", off(step(15).allowed(z, v), ms.allowed(z, np.clip(v, -step(11).STEP, step(11).STEP)))


def step16():
    s = step(16)
    path, z, u = step(15).example()
    task, plan = ms.make_task(their_path("S-bend")), s.plan_from(path, np.array([z] * 241), np.array([u] * 241), "still")
    for _ in range(3):
        yield "times of the stages", float(np.any(plan.times != task.stage_times(0)))
        stages = [ms.evaluate((state.z, state.u, ms.HEAD, None)) for state in plan.states]
        cost, parts = s.cost_of(plan, plan.states, 0, z, np.zeros(8))
        yield "cost of a plan", off(cost, ms.cost_of(stages, plan.times, 0, z, np.zeros(8), task)[0])
        yield "what the QP does to it", off(s.best_change(plan, 0, z, np.zeros(8))[1], ms.qp_step(stages, plan.times, 0, z, np.zeros(8), task, plan.trust)[1])
        plan = s.improve(plan, 0, z, np.zeros(8), 2)
        plan.bends = [None] * len(plan.states)


def step19():
    path, z, u = step(15).example()
    model, theta = step(6).Model(walls=step(19).vessel_along(path, 3.5e-3)), step(10).theta_of(z)
    struct = ms.fast.Model.nominal(SCENE.p0, SCENE.q0)
    struct.set_walls(ms.to_world(ad.vessel(their_path("S-bend"))), 3.5e-3)
    for fed in np.arange(0.0, 0.021, 0.002):
        theta[6] = z[6] + fed
        mine, theirs = step(7).solve(theta, u, model), ms.fast.solve(struct, theta, u)
        u = mine.u
        theirs.add_slopes()
        yield "tips in a vessel", float(np.abs(mine.tips - theirs.tips).max())
        if theirs.wall_force > 1e-4:
            yield "Jacobian in contact", off(step(8).add_slopes(mine).J, theirs.d_tips.reshape(6, 8))


def step20():
    _, z, u = step(15).example()
    s, theirs = step(20), ad.Estimator(ms.paths.MODEL)
    for x in 0.3 * rng.normal(size=(6, 8)) * s.PRIOR:
        belief = s.belief_for(x)
        mine = step(7).solve(step(10).theta_of(z) + np.r_[np.zeros(6), belief.feed], u, belief.model)
        shape = theirs.predict(x, z, u)
        shape.add_slopes()
        yield "tip with other parameters", off(mine.tips[0], shape.tips[0])
        yield "its slopes", off(s.slopes_in_x(step(8).add_slopes(mine), x), theirs.slopes_of(shape, x))


if __name__ == "__main__":
    for n in [int(a) for a in sys.argv[1:]] or [n for n in sorted(FILES) if f"step{n}" in globals()]:
        worst = {}
        if f"step{n}" not in globals():
            print(f"step {n:2d}: no comparison, see the guide")
            continue
        for name, value in globals()[f"step{n}"]():
            worst[name] = max(worst.get(name, 0.0), value)
        print(f"step {n:2d}:", ", ".join(f"{name} {value:.0e}" for name, value in worst.items()), flush=True)
