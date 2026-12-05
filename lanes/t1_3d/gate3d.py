"""Lane t1_3d, stretch (reduced, EXPLORATORY / POST HOC): the calibration read-back gate on the 3 floor arms.

The pre-registered stretch (5 arms, stretch3d.py) did not run in time. This reduced check uses only the cached
floor models (no new training, no new control runs): for each target arm in {UR5e, Panda, SO101} and seeds 11, 12,
build the ring from the other two (leave-one-out member gate + GPA, as in stretch3d.py / experiments/main.py),
compute the target's read-back error, and compare the gate decision (0.05 m) with the target rung's already-saved
control outcome (key success - straight-line success). Post hoc: we already knew SO-101 failed the target rung.

    python lanes/t1_3d/gate3d.py
"""
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import torch

import env3d as E
import pipe3d as P
from robokey.key import gpa, procrustes
from robokey.runlog import log_event, new_run, save_table

ARMS, SEEDS, GATE, N_FIT = ["UR5e", "Panda", "SO101"], [11, 12], 0.05, 512
TARGET_RUNS = {11: "20261205-133343", 12: "20261205-133346"}
torch.set_num_threads(8)
RUN = new_run(os.path.join(HERE, "runs"), config=dict(lane="t1_3d", rung="stretch-reduced", exploratory=True,
                                                     post_hoc=True, arms=ARMS, seeds=SEEDS, gate=GATE,
                                                     target_runs=TARGET_RUNS, machine=platform.platform()))
print("RUN", RUN, flush=True)
T0 = time.time()
cal_big = E.calibration_set(1024, seed=333); cal_test = E.calibration_set(1000, seed=444)
world_of = lambda c: np.concatenate([c["goal"], c["haz"], c["ee"]], 1)   # noqa: E731
world_big, world_test = world_of(cal_big), world_of(cal_test)
CACHE = os.path.join(HERE, "runs", "_cache")
rows = []
for seed in SEEDS:
    R, A_big, A_fit, A_test = {}, {}, {}, {}
    for nm in ARMS:
        R[nm] = P.build_robot(nm, seed, steps=3000, cache_dir=CACHE)
        A_big[nm], _ = P.anchors(R[nm], cal_big, 1, world_only=True); A_fit[nm] = A_big[nm][:N_FIT]
        A_test[nm], _ = P.anchors(R[nm], cal_test, 2, world_only=True)
        print(f"seed {seed} {nm} anchors [{time.time() - T0:.0f}s]", flush=True)

    def readback_err(Zu, probe):
        err = np.linalg.norm((P.head_np(probe, Zu) - world_test).reshape(-1, 3, 3), axis=2)
        return float(np.median(err, axis=0).max())

    def make_ring(members):
        keys, M = gpa([A_fit[s] for s in members])
        Zcal = np.concatenate([keys[i](A_big[s]) for i, s in enumerate(members)])
        return keys, M, P.train_head(Zcal, np.tile(world_big, (len(members), 1)), steps=2000, seed=seed)

    ctl = pd.read_csv(os.path.join(HERE, "runs", TARGET_RUNS[seed], "csv", f"control3d_seed{seed}.csv"))
    for tgt in ARMS:
        cands = [s for s in ARMS if s != tgt]
        loo = {}
        for s_ in cands:
            _, M_r, probe_r = make_ring([x for x in cands if x != s_])
            loo[s_] = readback_err(procrustes(A_fit[s_], M_r)(A_test[s_]), probe_r)
        members = [s_ for s_ in cands if loo[s_] <= GATE] or cands
        _, M, probe = make_ring(members)
        rb = readback_err(procrustes(A_fit[tgt], M)(A_test[tgt]), probe)
        c = ctl[ctl.target == tgt].groupby("condition").success.mean()
        rows.append(dict(seed=seed, target=tgt, readback_m=rb, deploy=rb <= GATE, members="+".join(members),
                         loo=";".join(f"{k}={v:.4f}" for k, v in loo.items()),
                         key_success=c["keyring_procrustes"], straight_success=c["straight_line"],
                         key_minus_straight=c["keyring_procrustes"] - c["straight_line"]))
        print(f"  {tgt:6s} read-back {rb * 100:.1f} cm -> {'DEPLOY' if rb <= GATE else 'HOLD'}   "
              f"key - straight = {rows[-1]['key_minus_straight']:+.3f}   [{time.time() - T0:.0f}s]", flush=True)
df = pd.DataFrame(rows)
save_table(RUN, "gate3_exploratory", df)
rho = df[["readback_m", "key_minus_straight"]].corr(method="spearman").iloc[0, 1]
log_event(RUN, "summary", "spearman_readback_vs_gain", round(float(rho), 4))
print(df[["seed", "target", "readback_m", "deploy", "key_minus_straight"]].round(4).to_string(index=False))
print(f"Spearman(read-back, key - straight) over {len(df)} cases: {rho:.3f}   DONE [{time.time() - T0:.0f}s]")
