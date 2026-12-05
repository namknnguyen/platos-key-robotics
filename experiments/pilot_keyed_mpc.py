"""PILOT (development seed 0): zero-shot control of a target robot with keyring heads from other robots."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from robokey.env import calibration_set, task_episodes
from robokey.pipeline import build_robot, flat_states, anchors, train_head, r2, head_np
from robokey.key import gpa, procrustes, fit_key
from robokey.control import KeyedHeads, run_mpc, run_straight
tgt = sys.argv[1]; srcs = sys.argv[2].split(","); bal = bool(int(sys.argv[3])) if len(sys.argv) > 3 else False
zwd = int(sys.argv[4]) if len(sys.argv) > 4 else 8
cw = bool(int(sys.argv[5])) if len(sys.argv) > 5 else False
lam, margin = 10.0, 0.08
B = lambda nm: build_robot(nm, 0, zdim=32, iso=1.0, steps=3000, cache_dir="runs/_cache_pilot", split=True, zw=zwd, balanced=bal, calib_white=cw)
R = {nm: B(nm) for nm in [tgt] + srcs}
cal = calibration_set(512, seed=111)
A = {nm: anchors(R[nm], cal, 1, world_only=True)[0] for nm in R}
FS = {nm: flat_states(R[nm]["data"]) for nm in R}
ZW = {nm: R[nm]["model"].encode_np(FS[nm]["obs"])[:, :zwd] for nm in R}
keys, M = gpa([A[s] for s in srcs])
Zp = np.concatenate([keys[i](ZW[s]) for i, s in enumerate(srcs)]); 
v = train_head(Zp, np.concatenate([FS[s]["v"] for s in srcs])); c = train_head(Zp, np.concatenate([FS[s]["clr"] for s in srcs]))
vo = train_head(ZW[tgt], FS[tgt]["v"]); co = train_head(ZW[tgt], FS[tgt]["clr"])
ep = task_episodes(100, seed=7)
for name, h in [("own_full", KeyedHeads(vo, co, None, zwd)),
                ("keyring_procrustes", KeyedHeads(v, c, procrustes(A[tgt], M), zwd)),
                ("keyring_ridge", KeyedHeads(v, c, fit_key("ridge", A[tgt], M), zwd)),
                ("keyring_random_rot", KeyedHeads(v, c, fit_key("random_rot", A[tgt], M, np.random.default_rng(0)), zwd))]:
    t0 = time.time()
    out = run_mpc(R[tgt]["robot"], R[tgt]["model"], h, ep, np.random.default_rng(0), lam=lam, margin=margin)
    k = h.key
    vr = r2(FS[tgt]["v"], h.v.__call__.__self__ and head_np(h.v, (k(ZW[tgt]) if k else ZW[tgt]))[:, 0])
    print(f"{tgt} {name:22s} succ {out['success'].mean():.2f} hit {out['hazard_hit'].mean():.2f} hard-succ {out['success'][ep['hard']].mean():.2f} value_r2 {vr:.3f} {time.time()-t0:.0f}s", flush=True)
st = run_straight(R[tgt]["robot"], ep, np.random.default_rng(0)); print("straight", st["success"].mean(), st["hazard_hit"].mean())
