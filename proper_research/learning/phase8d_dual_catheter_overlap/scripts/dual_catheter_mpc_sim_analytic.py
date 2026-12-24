"""Runs the MPC in dual_catheter_mpc_sim.py with the model from dual_catheter_analytic.py.

The MPC is imported, not copied or changed. Results go to their own folder, so those of the
original model are kept.
"""
import dual_catheter_analytic as analytic
import dual_catheter_mpc_sim as mpc

mpc.linearize = analytic.linearize
mpc.q_to_output = analytic.q_to_output
mpc.N_PATH = 48   # tracks squares up to 17 mm; the original 24 steps are too few from about 15 mm
mpc.OUT_DIR = mpc.OUT_DIR.with_name("mpc_sim_analytic")

if __name__ == "__main__":
    mpc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    mpc.main()
