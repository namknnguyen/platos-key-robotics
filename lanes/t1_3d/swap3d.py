"""Lane t1_3d, floor rung: Plato's-Key swap test across REAL 3-D arm kinematic models.

For every ordered pair (donor, recipient) of arms:
  donor's world latent of 1,000 held-out calibration states --key--> recipient frame --> recipient's own
  world-state probe (trained on the recipient's own play data) --> predicted goal / hazard / EE positions (9 numbers).
Keys are fitted on 512 calibration anchors (seed 333); held-out states use seed 444 (same convention as main).
Methods: procrustes (the key), ridge, mlp adapter, and the controls random_rot and shuffled; plus 'self'.

    python lanes/t1_3d/swap3d.py --seeds 10 --tag pilot            # pilot (dev seed)
    python lanes/t1_3d/swap3d.py --seeds 11 12 --tag floor          # confirmatory (after PREREG.md is committed)

Every row is saved to lanes/t1_3d/runs/<run-id>/csv/swap3d_seed<seed>.csv via robokey/runlog.py.
"""
import argparse
import itertools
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
from robokey.key import fit_key, key_residual
from robokey.runlog import log_event, new_run, save_table

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[10])
ap.add_argument("--arms", nargs="+", default=["UR5e", "Panda", "SO101"])
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--n_fit", type=int, default=512)
ap.add_argument("--n_test", type=int, default=1000)
ap.add_argument("--methods", nargs="+", default=["procrustes", "ridge", "mlp", "random_rot", "shuffled"])
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--tag", default="pilot")
ap.add_argument("--compute", default="laptop")
args = ap.parse_args()
torch.set_num_threads(args.threads)

CFG = dict(vars(args), lane="t1_3d", calib_fit_seed=333, calib_test_seed=444, calib_train_seed=P.CALIB_TRAIN_SEED,
           recipe={k: v for k, v in P.DEFAULTS.items() if k != "steps"},
           world=dict(box_lo=E.BOX_LO.tolist(), box_hi=E.BOX_HI.tolist(), haz_r=E.HAZ_R, goal_tol=E.GOAL_TOL, dq=E.DQ),
           arms={a: dict(n=E.make_arm(a).n, scale=E.make_arm(a).scale, **E.FLEET_SPEC[a]) for a in args.arms},
           machine=platform.platform(), processor=platform.processor(), torch=torch.__version__, numpy=np.__version__)
RUN = new_run(os.path.join(HERE, "runs"), config=CFG)
print("RUN", RUN, flush=True)
CACHE = os.path.join(HERE, "runs", "_cache")
T0 = time.time()

cal_fit = E.calibration_set(args.n_fit, seed=CFG["calib_fit_seed"])
cal_test = E.calibration_set(args.n_test, seed=CFG["calib_test_seed"])
world_test = np.concatenate([cal_test["goal"], cal_test["haz"], cal_test["ee"]], 1)


def entity_errors(pred):
    return np.linalg.norm((pred - world_test).reshape(-1, 3, 3), axis=2)   # (N, 3): goal, hazard, EE


def row(seed, d, r, method, pred, resid):
    err = entity_errors(pred)
    return dict(seed=seed, donor=d, recipient=r, method=method, n_anchor=args.n_fit if method != "self" else 0,
                n_test=len(world_test), r2=P.r2(world_test, pred),
                err_goal=err[:, 0].mean(), err_haz=err[:, 1].mean(), err_ee=err[:, 2].mean(),
                acc5_goal=float((err[:, 0] < 0.05).mean()), acc5_haz=float((err[:, 1] < 0.05).mean()),
                acc5_ee=float((err[:, 2] < 0.05).mean()), acc5_all3=float((err < 0.05).all(1).mean()),
                resid=resid)


for seed in args.seeds:
    R, PROBE, A_fit, A_test = {}, {}, {}, {}
    for nm in args.arms:
        t = time.time()
        R[nm] = P.build_robot(nm, seed, steps=args.steps, cache_dir=CACHE)
        info = R[nm]["info"]
        for k in ["train_seconds", "rec_mse", "pred1_mse", "pred3_mse", "play_ik_ok"]:
            log_event(RUN, f"wm_seed{seed}", f"{nm}_{k}", round(float(info[k]), 5))
        fs = P.flat_states(R[nm]["data"])
        zw = R[nm]["model"].zw
        Zw = R[nm]["model"].encode_np(fs["obs"])[:, :zw]
        PROBE[nm] = P.train_head(Zw, fs["world"], seed=seed)   # recipient's own world-state probe (its own play data)
        A_fit[nm], okf = P.anchors(R[nm], cal_fit, 1, world_only=True)
        A_test[nm], okt = P.anchors(R[nm], cal_test, 2, world_only=True)
        log_event(RUN, f"wm_seed{seed}", f"{nm}_ik_ok_fit", float(okf.mean()))
        log_event(RUN, f"wm_seed{seed}", f"{nm}_ik_ok_test", float(okt.mean()))
        print(f"seed {seed} built {nm} (n={R[nm]['robot'].n}, {R[nm]['robot'].modality}) in {time.time() - t:.0f}s  "
              f"pred1 {info['pred1_mse']:.4f}  IK ok fit/test {okf.mean():.3f}/{okt.mean():.3f}", flush=True)

    rows = []
    for d, r in itertools.permutations(args.arms, 2):
        for kind in args.methods:
            key = fit_key(kind, A_fit[d], A_fit[r], np.random.default_rng(seed))
            pred = P.head_np(PROBE[r], key(A_test[d]))
            rows.append(row(seed, d, r, kind, pred, key_residual(key, A_test[d], A_test[r]) if kind != "mlp" else float("nan")))
    for r in args.arms:
        rows.append(row(seed, r, r, "self", P.head_np(PROBE[r], A_test[r]), 0.0))
    df = pd.DataFrame(rows)
    save_table(RUN, f"swap3d_seed{seed}", df)
    piv = df.pivot_table(index=["donor", "recipient"], columns="method", values="r2").round(3)
    print(f"\nseed {seed}: R2 of the recipient's world-state probe on keyed donor latents\n{piv}\n", flush=True)
    print(df.groupby("method")[["r2", "err_goal", "err_haz", "err_ee", "acc5_all3"]].mean().round(3), flush=True)

log_event(RUN, "end", "total_seconds", round(time.time() - T0, 1))
print("DONE", RUN, f"{time.time() - T0:.0f}s")
