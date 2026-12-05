"""PILOT (development seed): does latent MPC with a robot's OWN heads solve the task? Planner sanity check."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from robokey.env import ZOO, task_episodes
from robokey.pipeline import build_robot, flat_states, train_head
from robokey.control import KeyedHeads, run_mpc, run_straight
nm = sys.argv[1] if len(sys.argv) > 1 else "A2"
split = bool(int(sys.argv[2])) if len(sys.argv) > 2 else False
R = build_robot(nm, 0, zdim=32, iso=1.0, steps=3000, cache_dir="runs/_cache_pilot", split=split, zw=8)
fs = flat_states(R["data"]); Z = R["model"].encode_np(fs["obs"]); zw = R["model"].zw
t0 = time.time()
v = train_head(Z[:, :zw], fs["v"]); c = train_head(Z[:, :zw], fs["clr"])
print("heads", f"{time.time()-t0:.0f}s")
ep = task_episodes(100, seed=7)
for H, lam in [(3, 4.0), (1, 4.0), (5, 4.0)]:
    t0 = time.time()
    out = run_mpc(R["robot"], R["model"], KeyedHeads(v, c, None, zw), ep, np.random.default_rng(0), H=H, lam=lam)
    print(nm, "H", H, "lam", lam, "succ %.2f hit %.2f  hard succ %.2f  %.0fs" % (out["success"].mean(), out["hazard_hit"].mean(), out["success"][ep["hard"]].mean(), time.time()-t0))
st = run_straight(R["robot"], ep, np.random.default_rng(0))
print("straight succ %.2f hit %.2f" % (st["success"].mean(), st["hazard_hit"].mean()))
