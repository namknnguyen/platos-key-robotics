"""Smoke test (~1 min on a laptop CPU). Checks the whole pipeline runs end to end on a tiny budget:
play data -> key-ready world model -> calibration anchors -> Procrustes key -> keyed heads -> MPC.

THE NUMBERS IT PRINTS ARE MEANINGLESS (tiny models, few steps). Never cite them. It writes nothing to runs/.

    python3 scripts/smoke_test.py
"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import torch

torch.set_num_threads(2)
from robokey.env import calibration_set, task_episodes
from robokey.pipeline import build_robot, flat_states, anchors, train_head, head_np, r2
from robokey.key import procrustes, fit_key
from robokey.control import KeyedHeads, run_mpc

t0 = time.time()
kw = dict(zdim=32, iso=1.0, n_traj=100, T=20, steps=150, cache_dir=None, split=True, zw=8, balanced=True, calib_white=True, streams=2)
lib = build_robot("A2", 99, **kw)          # "library" robot
new = build_robot("B3", 99, **kw)          # "new" robot (different body + sensor)
print(f"[1] two tiny world models trained ({time.time()-t0:.0f}s)")

fs = flat_states(lib["data"]); Zl = lib["model"].encode_np(fs["obs"])[:, :8]
v = train_head(Zl, fs["v"], steps=150); c = train_head(Zl, fs["clr"], steps=150)
print(f"[2] library heads trained ({time.time()-t0:.0f}s)")

cal = calibration_set(256, seed=333)
A_lib, _ = anchors(lib, cal, 1, world_only=True); A_new, _ = anchors(new, cal, 1, world_only=True)
key = procrustes(A_new, A_lib)
assert key(A_new).shape == A_lib.shape
for kind in ["ridge", "random_rot", "shuffled"]:
    fit_key(kind, A_new, A_lib, np.random.default_rng(0))
fsn = flat_states(new["test"]); Zn = new["model"].encode_np(fsn["obs"])[:, :8]
print(f"[3] key fitted; keyed value R2 (meaningless at this size) {r2(fsn['v'], head_np(v, key(Zn))[:, 0]):.2f} ({time.time()-t0:.0f}s)")

ep = task_episodes(8, seed=1)
out = run_mpc(new["robot"], new["model"], KeyedHeads(v, c, key, 8), ep, np.random.default_rng(0), n_cand=64, T=20)
assert set(["success", "hazard_hit", "steps"]) <= set(out)
print(f"[4] MPC ran on {len(ep['start'])} episodes ({time.time()-t0:.0f}s)")
print("SMOKE OK — pipeline runs end to end. Numbers above are not results.")
