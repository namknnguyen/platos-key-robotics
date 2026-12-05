"""Stretch (exploratory, PREREGISTRATION.md addendum B): keys without paired calibration poses.
Wasserstein Procrustes = alternate (Hungarian matching, Procrustes), 20 random orthogonal restarts."""
import sys, os, itertools, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd, torch
torch.set_num_threads(2)
from scipy.optimize import linear_sum_assignment
from robokey.env import ZOO, calibration_set
from robokey.pipeline import build_robot, flat_states, anchors, train_head, head_np, r2
from robokey.key import procrustes, AffineKey
from robokey.runlog import new_run, log_event, save_table

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 3
RUN = new_run(os.path.join(ROOT, "runs"), config=dict(stage="stretch_unpaired", seed=seed, restarts=20, iters=30,
                                                      calib_new_seed=9001, calib_lib_seed=333, test_seed=444, recipe="v2 streams=2"))
CACHE = os.path.join(ROOT, "runs", "_cache_main")
R = {nm: build_robot(nm, seed, zdim=32, iso=1.0, steps=3000, cache_dir=CACHE, split=True, zw=8, balanced=True, calib_white=True, streams=2) for nm in ZOO}
cal_new, cal_lib, cal_test = calibration_set(512, seed=9001), calibration_set(512, seed=333), calibration_set(1000, seed=444)
world_test = np.concatenate([cal_test["goal"], cal_test["haz"], cal_test["ee"]], 1)
An = {nm: anchors(R[nm], cal_new, 1, world_only=True)[0] for nm in ZOO}
Al = {nm: anchors(R[nm], cal_lib, 1, world_only=True)[0] for nm in ZOO}
At = {nm: anchors(R[nm], cal_test, 2, world_only=True)[0] for nm in ZOO}
probe = {}
for nm in ZOO:
    fs = flat_states(R[nm]["data"]); probe[nm] = train_head(R[nm]["model"].encode_np(fs["obs"])[:, :8], fs["world"], steps=2000, seed=seed)


def wprocrustes(X, Y, rng, restarts=20, iters=30):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    s = np.linalg.norm(Yc) / np.linalg.norm(Xc); Xc = Xc * s
    best = (np.inf, None)
    for _ in range(restarts):
        Q, _ = np.linalg.qr(rng.normal(size=(X.shape[1], X.shape[1])))
        for _ in range(iters):
            C = ((Xc @ Q)[:, None, :] - Yc[None]) ** 2
            r_, c_ = linear_sum_assignment(C.sum(-1))
            U, _, Vt = np.linalg.svd(Xc[r_].T @ Yc[c_]); Q = U @ Vt
        cost = float(((Xc[r_] @ Q - Yc[c_]) ** 2).sum())
        if cost < best[0]:
            best = (cost, Q)
    W = s * best[1]
    return AffineKey(W, my - mx @ W, "wasserstein_procrustes"), best[0]


rows = []; rng = np.random.default_rng(seed); t0 = time.time()
for d, r in itertools.permutations(ZOO, 2):
    for kind in ["paired_procrustes", "unpaired_wasserstein"]:
        if kind == "paired_procrustes":
            key, cost = procrustes(Al[d], Al[r]), np.nan
        else:
            key, cost = wprocrustes(An[d], Al[r], rng)
        pred = head_np(probe[r], key(At[d]))
        err = np.linalg.norm((pred - world_test).reshape(-1, 3, 2), axis=2)
        goal_to_haz = np.linalg.norm(pred[:, 0:2] - world_test[:, 2:4], axis=1) < np.linalg.norm(pred[:, 0:2] - world_test[:, 0:2], axis=1)
        rows.append(dict(seed=seed, donor=d, recipient=r, method=kind, match_cost=cost, r2=r2(world_test, pred),
                         err_goal=err[:, 0].mean(), err_haz=err[:, 1].mean(), err_ee=err[:, 2].mean(),
                         frac_goal_decoded_nearer_hazard=float(goal_to_haz.mean())))
    print(d, r, f"{time.time()-t0:.0f}s", rows[-1]["r2"], flush=True)
df = pd.DataFrame(rows); save_table(RUN, f"unpaired_seed{seed}", df)
for k, g in df.groupby("method"):
    log_event(RUN, "summary", f"{k}_r2_median", round(float(g.r2.median()), 4))
    log_event(RUN, "summary", f"{k}_share_r2_ge_0.9", round(float((g.r2 >= 0.9).mean()), 4))
    log_event(RUN, "summary", f"{k}_share_goal_hazard_swapped", round(float((g.frac_goal_decoded_nearer_hazard > 0.5).mean()), 4))
print(df.groupby("method")[["r2", "err_goal", "err_haz", "err_ee", "frac_goal_decoded_nearer_hazard"]].median())
print("RUN", RUN)
