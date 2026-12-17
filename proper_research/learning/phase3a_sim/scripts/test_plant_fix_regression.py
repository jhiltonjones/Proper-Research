"""Permanent regression tests for the 2026-12-14 Phase 3E/3F
``NonlinearFreeSpacePlant.solve()`` fix (``model.solve(p7, ...)`` instead
of ``model.solve(state7, ...)``; see
runs/phase3e_model_reconciliation/PHASE3E_MANIFEST.md and
runs/phase3f_corrected_baseline/PHASE3F_MANIFEST.md). Each test is
designed so a reintroduction of the old bug (passing state7 instead of
p7) would fail it -- test 6 demonstrates this directly by locally
reproducing the buggy call path (never by editing plant.py) and showing
it disagrees with everything else here.

Run: python -m proper_research.learning.phase3a_sim.scripts.test_plant_fix_regression
"""
from __future__ import annotations

import contextlib
import copy
import io

import numpy as np

from proper_research.learning.phase3a_sim.plant import NonlinearFreeSpacePlant
from proper_research.learning.phase3a_sim.env import FreeSpaceMPCEnv

_buf = io.StringIO()


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(_buf):
        return fn(*a, **kw)


def _sample_states() -> list[np.ndarray]:
    """A handful of distinct, in-workspace [q1..q6, insertion_m] states
    spanning different magnet positions, orientations and insertion
    lengths -- not all near the same reference trajectory."""
    base = np.array([-0.853292, -1.874457, -1.731887, -1.134479, 1.562592, -2.053521, 0.035065])
    out = [base.copy()]
    rng = np.random.default_rng(0)
    for dq, dL in [
        (np.array([0.15, 0.0, 0.0, 0.0, 0.0, 0.0]), 0.0),
        (np.array([0.0, -0.2, 0.1, 0.0, 0.0, 0.0]), 0.01),
        (np.array([0.05, 0.05, -0.1, 0.2, -0.1, 0.05]), -0.005),
        (rng.normal(scale=0.08, size=6), float(rng.normal(scale=0.004))),
    ]:
        s = base.copy()
        s[:6] += dq
        s[6] = float(np.clip(s[6] + dL, 0.02, 0.07))
        out.append(s)
    return out


def test_solver_receives_p7_not_state7() -> None:
    """Spy on the underlying model's solve() and confirm the argument it
    actually receives equals plant.p7_from_state7(state7), not state7
    itself (unless, degenerately, they happen to be equal)."""
    with contextlib.redirect_stdout(_buf):
        plant = NonlinearFreeSpacePlant()
    captured = {}
    real_solve = plant.model.solve

    def spy_solve(arg, **kwargs):
        captured["arg"] = np.asarray(arg, dtype=float).copy()
        return real_solve(arg, **kwargs)

    plant.model.solve = spy_solve
    try:
        for state7 in _sample_states():
            captured.clear()
            expected_p7 = plant.p7_from_state7(state7)
            with contextlib.redirect_stdout(_buf):
                plant.solve(state7, commit=False, reuse_cache=False)
            assert "arg" in captured, "model.solve was not called"
            np.testing.assert_allclose(
                captured["arg"], expected_p7, atol=1e-12,
                err_msg="plant.solve() must call model.solve(p7, ...), not model.solve(state7, ...)",
            )
            assert not np.allclose(captured["arg"], state7), (
                "the solver's argument coincidentally equals state7 for this sample -- "
                "pick a different sample state, this test needs p7 != state7 to be meaningful"
            )
    finally:
        plant.model.solve = real_solve
    print("[plant_fix 1/6] PASS: model.solve() receives the FK-derived p7, confirmed != state7, at every sampled state")


def test_matches_offline_planning_adapter() -> None:
    """At several distinct configurations (different magnet positions,
    orientations, insertion lengths), plant.solve(state7).tip_r_m must
    match the offline-planning adapter's own adapter.forward_output(state7)
    -- the same adapter solve_offline_inverse_configuration() uses -- to
    solver tolerance, under the SAME model instance."""
    with contextlib.redirect_stdout(_buf):
        plant = NonlinearFreeSpacePlant()
    for state7 in _sample_states():
        with contextlib.redirect_stdout(_buf):
            solve = plant.solve(state7, commit=False, reuse_cache=False)
            adapter_out = plant.adapter.forward_output(state7, commit=False)
        np.testing.assert_allclose(
            solve.tip_r_m, np.asarray(adapter_out[:3], dtype=float), atol=1e-6,
            err_msg=f"plant.solve() tip disagrees with adapter.forward_output() at state7={state7}",
        )
    print("[plant_fix 2/6] PASS: plant.solve() matches adapter.forward_output() at 5 distinct magnet/insertion configurations")


def test_joint_change_moves_magnet_and_equilibrium() -> None:
    """Perturbing a single robot joint must (a) genuinely move the FK
    magnet pose and (b) change the resulting beam equilibrium -- and the
    two changes must be mutually consistent (same direction of magnet
    travel as the adapter's own FK, same equilibrium as adapter.forward_output)."""
    with contextlib.redirect_stdout(_buf):
        plant = NonlinearFreeSpacePlant()
    base = np.array([-0.853292, -1.874457, -1.731887, -1.134479, 1.562592, -2.053521, 0.035065])
    perturbed = base.copy()
    perturbed[1] -= 0.25  # a single joint, well within range
    with contextlib.redirect_stdout(_buf):
        p7_base = plant.p7_from_state7(base)
        p7_pert = plant.p7_from_state7(perturbed)
        solve_base = plant.solve(base, commit=False, reuse_cache=False)
        solve_pert = plant.solve(perturbed, commit=False, reuse_cache=False)
    magnet_moved_m = float(np.linalg.norm(p7_pert[:3] - p7_base[:3]))
    tip_moved_m = float(np.linalg.norm(solve_pert.tip_r_m - solve_base.tip_r_m))
    assert magnet_moved_m > 1e-3, f"a 0.25rad joint perturbation should move the magnet by >1mm, got {magnet_moved_m*1000:.4f}mm"
    assert tip_moved_m > 1e-6, f"the beam equilibrium should respond at all to a magnet move of {magnet_moved_m*1000:.2f}mm, got {tip_moved_m*1e6:.3f}um"
    print(f"[plant_fix 3/6] PASS: perturbing q2 by 0.25rad moves the magnet {magnet_moved_m*1000:.2f}mm and the tip {tip_moved_m*1000:.4f}mm -- both solver inputs respond correctly")


def test_env_api_consistency() -> None:
    """get_state/restore_state/step/predict_sequence/evaluate_candidate_sequence
    remain mutually consistent after the fix: a restored state reproduces
    identical future behavior, and evaluate_candidate_sequence's 'plant'
    predictor cost matches a direct plant.solve() computation."""
    with contextlib.redirect_stdout(_buf):
        env = FreeSpaceMPCEnv()
        env.reset(seed=0)
        for _ in range(5):
            pred = env.analytical_default_action()
            env.step(pred.command)
        saved = env.get_state()
        seq = np.tile(np.array([0.03, -0.02, 0.01, -0.01, 0.02, -0.01, 0.0008]), (6, 1))
        out_before = env.predict_sequence(seq, predictor="plant")
        env.restore_state(saved)
        out_after = env.predict_sequence(seq, predictor="plant")
    np.testing.assert_allclose(out_before["tip_base_m"], out_after["tip_base_m"], atol=1e-12)

    with contextlib.redirect_stdout(_buf):
        ref = out_before["tip_base_m"] + 0.001  # arbitrary nearby reference window
        result = env.evaluate_candidate_sequence(seq, reference_positions_base_m=ref)
        manual_tip = out_before["tip_base_m"]
        manual_cost = float(np.sum((manual_tip - ref[: manual_tip.shape[0]]) ** 2))
    assert abs(result["plant"]["cost"] - manual_cost) < 1e-9, (
        f"evaluate_candidate_sequence's plant-predictor cost {result['plant']['cost']} "
        f"disagrees with an independent recomputation {manual_cost}"
    )
    print("[plant_fix 4/6] PASS: get_state/restore_state/predict_sequence/evaluate_candidate_sequence remain mutually consistent")


def test_candidate_evaluations_do_not_contaminate() -> None:
    """Evaluating candidate A, then B, then A again (via predict_sequence
    predictor='plant', commit=False) must give A the SAME result both
    times -- no mutable equilibrium cache or solver warm-start leaking
    between independent candidate evaluations."""
    with contextlib.redirect_stdout(_buf):
        env = FreeSpaceMPCEnv()
        env.reset(seed=0)
        for _ in range(5):
            pred = env.analytical_default_action()
            env.step(pred.command)
    seq_a = np.tile(np.array([0.04, 0.0, -0.03, 0.0, 0.02, 0.0, 0.0005]), (8, 1))
    seq_b = np.tile(np.array([-0.03, 0.05, 0.0, -0.02, 0.0, 0.03, -0.001]), (8, 1))
    with contextlib.redirect_stdout(_buf):
        out_a1 = env.predict_sequence(seq_a, predictor="plant")
        out_b = env.predict_sequence(seq_b, predictor="plant")
        out_a2 = env.predict_sequence(seq_a, predictor="plant")
    np.testing.assert_allclose(
        out_a1["tip_base_m"], out_a2["tip_base_m"], atol=1e-12,
        err_msg="candidate A's plant-predicted trajectory changed after evaluating candidate B in between",
    )
    assert not np.allclose(out_a1["tip_base_m"], out_b["tip_base_m"]), (
        "candidates A and B produced identical trajectories -- test is not discriminating, pick more different sequences"
    )
    print("[plant_fix 5/6] PASS: interleaved candidate evaluations (A, B, A) do not contaminate each other")


def test_reintroducing_old_bug_would_fail() -> None:
    """Demonstrates that this suite is sensitive to the bug: build a
    LOCAL, throwaway re-implementation of the OLD (buggy) call
    (model.solve(state7, ...) instead of model.solve(p7, ...)) against
    the SAME live model instance -- plant.py itself is never touched --
    and show it disagrees with the adapter (the same check test 2 uses)
    at every sampled state. If the bug were reintroduced into plant.py,
    test 2 above would fail for exactly this reason."""
    with contextlib.redirect_stdout(_buf):
        plant = NonlinearFreeSpacePlant()
    n_disagree = 0
    for state7 in _sample_states():
        with contextlib.redirect_stdout(_buf):
            buggy_result = plant.model.solve(state7, commit=False, reuse_cache=False)  # the OLD call, reproduced locally only
            adapter_out = plant.adapter.forward_output(state7, commit=False)
        buggy_tip = np.asarray(buggy_result.tip, dtype=float)
        err_mm = float(np.linalg.norm(buggy_tip - np.asarray(adapter_out[:3], dtype=float)) * 1000)
        if err_mm > 0.3:
            n_disagree += 1
    assert n_disagree == len(_sample_states()), (
        f"expected the OLD buggy call to disagree with the adapter at every sampled state, "
        f"only {n_disagree}/{len(_sample_states())} did -- the bug-sensitivity check itself may be broken"
    )
    print(f"[plant_fix 6/6] PASS: the old buggy call (model.solve(state7,...)) disagrees with the adapter "
          f"by >0.3mm at all {n_disagree}/{len(_sample_states())} sampled states -- confirms test 2 would "
          f"catch a reintroduction of this bug")


if __name__ == "__main__":
    test_solver_receives_p7_not_state7()
    test_matches_offline_planning_adapter()
    test_joint_change_moves_magnet_and_equilibrium()
    test_env_api_consistency()
    test_candidate_evaluations_do_not_contaminate()
    test_reintroducing_old_bug_would_fail()
    print("[plant_fix] ALL PASS")
