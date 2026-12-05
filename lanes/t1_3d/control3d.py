"""Lane t1_3d, target rung: zero-shot CONTROL on real 3-D arm kinematics through the key.

For each target arm, the library is the other arms. Their value (geodesic cost-to-go around the hazard) and
clearance heads are trained on THEIR play data, pooled in one keyring frame (generalised Procrustes, as in
experiments/main.py). The target keys in with one Procrustes rotation fitted on 512 calibration anchors and plans
with random-shooting MPC in its OWN world model, scoring candidates with the keyed heads. It never sees a label.

Conditions per target (200 episodes, ~60% with the hazard on the straight line):
  keyring_procrustes   the key (zero target labels)
  keyring_random_rot   control: random rotation into the ring frame
  keyring_shuffled     control: Procrustes on shuffled anchors
  own_labels_full      reference: heads trained on the target's own labelled play data (no transfer)
  straight_line        baseline: privileged straight reach to the true goal, ignores the hazard

    python lanes/t1_3d/control3d.py --seeds 10 --tag pilot
    python lanes/t1_3d/control3d.py --seeds 11 12 --tag target      # after PREREG amendment is committed

World models are loaded from lanes/t1_3d/runs/_cache (trained by swap3d.py with the same seeds and recipe).
"""
import argparse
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
from robokey.control import KeyedHeads
from robokey.key import fit_key, gpa, procrustes
from robokey.runlog import log_event, new_run, save_table

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[10])
ap.add_argument("--arms", nargs="+", default=["UR5e", "Panda", "SO101"])
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--n_fit", type=int, default=512)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--tag", default="pilot")
ap.add_argument("--compute", default="laptop")
args = ap.parse_args()
torch.set_num_threads(args.threads)
MPC = dict(n_cand=256, H=3, lam=10.0, margin=0.04, T=80)
CFG = dict(vars(args), lane="t1_3d", rung="target", mpc=MPC, calib_fit_seed=333, task_seed_base=555,
           recipe={k: v for k, v in P.DEFAULTS.items() if k != "steps"},
           machine=platform.platform(), torch=torch.__version__, numpy=np.__version__)
RUN = new_run(os.path.join(HERE, "runs"), config=CFG)
print("RUN", RUN, flush=True)
CACHE = os.path.join(HERE, "runs", "_cache")
T0 = time.time()


@torch.no_grad()
def run_mpc(robot, model, heads, ep, rng, n_cand=256, H=3, lam=10.0, margin=0.04, T=80):
    """Copy of robokey.control.run_mpc using env3d's hazard radius and goal tolerance (3-D)."""
    Ep = len(ep["start"])
    q, _ = robot.ik(ep["start"], rng)
    goal, haz = ep["goal"], ep["haz"]
    done = np.zeros(Ep, bool); success = np.zeros(Ep, bool); hit = np.zeros(Ep, bool)
    steps = np.full(Ep, T); min_clear = np.full(Ep, np.inf)
    n = robot.n
    for t in range(T):
        act = np.zeros((Ep, n), np.float32)
        live = np.where(~done)[0]
        if len(live) == 0:
            break
        o = robot.observe(q[live], goal[live], haz[live], rng)
        z0 = model.encode(torch.as_tensor(o))
        L = len(live)
        cand = rng.uniform(-1, 1, (L, n_cand, n)).astype(np.float32); cand[:, 0] = 0.0
        z = z0[:, None, :].expand(L, n_cand, z0.shape[1]).reshape(L * n_cand, -1)
        a = torch.as_tensor(cand.reshape(L * n_cand, n))
        pen = np.zeros(L * n_cand)
        for _ in range(H):
            z = model.step(z, a)
            v, c = heads(z.numpy())
            pen += np.maximum(margin - c, 0) / margin
        best = (v + lam * pen).reshape(L, n_cand).argmin(1)
        act[live] = cand[np.arange(L), best]
        q = robot.step(q, act)
        ee = robot.fk(q)
        clr = np.linalg.norm(ee - haz, axis=1) - E.HAZ_R
        min_clear = np.where(done, min_clear, np.minimum(min_clear, clr))
        nh = (~done) & (clr < 0)
        ns = (~done) & (~nh) & (np.linalg.norm(ee - goal, axis=1) < E.GOAL_TOL)
        hit |= nh; success |= ns
        steps = np.where(nh | ns, t + 1, steps); done |= nh | ns
    return dict(success=success, hazard_hit=hit, steps=steps, min_clearance=min_clear,
                final_dist=np.linalg.norm(robot.fk(q) - goal, axis=1))


def run_straight(robot, ep, rng, T=80):
    """Privileged baseline: knows the goal exactly, ignores the hazard (Cartesian P-control via the Jacobian)."""
    q, _ = robot.ik(ep["start"], rng)
    goal, haz = ep["goal"], ep["haz"]
    Ep = len(goal); done = np.zeros(Ep, bool); success = np.zeros(Ep, bool); hit = np.zeros(Ep, bool)
    for _ in range(T):
        e = goal - robot.fk(q); J = robot.jac(q)
        dq = np.transpose(J, (0, 2, 1)) @ np.linalg.solve(J @ np.transpose(J, (0, 2, 1)) + 1e-3 * np.eye(3), e[..., None])
        a = np.clip(dq[..., 0] / (E.DQ * robot.gain), -1, 1); a[done] = 0
        q = robot.step(q, a); ee = robot.fk(q)
        clr = np.linalg.norm(ee - haz, axis=1) - E.HAZ_R
        nh = (~done) & (clr < 0); ns = (~done) & (~nh) & (np.linalg.norm(ee - goal, axis=1) < E.GOAL_TOL)
        hit |= nh; success |= ns; done |= nh | ns
    return dict(success=success, hazard_hit=hit)


cal_fit = E.calibration_set(args.n_fit, seed=CFG["calib_fit_seed"])
for seed in args.seeds:
    R, FS, ZW, A_fit, HEADS = {}, {}, {}, {}, {}
    for nm in args.arms:
        R[nm] = P.build_robot(nm, seed, steps=args.steps, cache_dir=CACHE)
        FS[nm] = P.flat_states(R[nm]["data"])
        ZW[nm] = R[nm]["model"].encode_np(FS[nm]["obs"])[:, :R[nm]["model"].zw]
        A_fit[nm], _ = P.anchors(R[nm], cal_fit, 1, world_only=True)
        print(f"seed {seed} loaded {nm} ({time.time() - T0:.0f}s)", flush=True)
    zw = R[args.arms[0]]["model"].zw
    rows = []
    for ti, tgt in enumerate(args.arms):
        rob, mod = R[tgt]["robot"], R[tgt]["model"]
        members = [s for s in args.arms if s != tgt]
        keys, M = gpa([A_fit[s] for s in members])
        Zpool = np.concatenate([keys[i](ZW[s]) for i, s in enumerate(members)], 0)
        v_ring = P.train_head(Zpool, np.concatenate([FS[s]["v"] for s in members]), seed=seed)
        c_ring = P.train_head(Zpool, np.concatenate([FS[s]["clr"] for s in members]), seed=seed)
        v_own = P.train_head(ZW[tgt], FS[tgt]["v"], seed=seed)
        c_own = P.train_head(ZW[tgt], FS[tgt]["clr"], seed=seed)
        conds = {f"keyring_{k}": KeyedHeads(v_ring, c_ring, fit_key(k, A_fit[tgt], M, np.random.default_rng(seed)), zw)
                 for k in ["procrustes", "random_rot", "shuffled"]}
        conds["own_labels_full"] = KeyedHeads(v_own, c_own, None, zw)
        ep = E.task_episodes(args.episodes, seed=CFG["task_seed_base"] + 100 * seed + ti)
        log_event(RUN, f"control_seed{seed}", f"{tgt}_ring_members", "+".join(members))
        for cname, heads in conds.items():
            out = run_mpc(rob, mod, heads, ep, np.random.default_rng(seed), **MPC)
            for e in range(len(ep["start"])):
                rows.append(dict(seed=seed, target=tgt, condition=cname, episode=e, hard=bool(ep["hard"][e]),
                                 success=bool(out["success"][e]), hazard_hit=bool(out["hazard_hit"][e]),
                                 steps=int(out["steps"][e]), final_dist=float(out["final_dist"][e]),
                                 min_clearance=float(out["min_clearance"][e])))
            print(f"  {tgt:6s} {cname:20s} success {out['success'].mean():.2f}  hazard hit {out['hazard_hit'].mean():.2f}"
                  f"  ({time.time() - T0:.0f}s)", flush=True)
        st = run_straight(rob, ep, np.random.default_rng(seed))
        for e in range(len(ep["start"])):
            rows.append(dict(seed=seed, target=tgt, condition="straight_line", episode=e, hard=bool(ep["hard"][e]),
                             success=bool(st["success"][e]), hazard_hit=bool(st["hazard_hit"][e]), steps=-1,
                             final_dist=np.nan, min_clearance=np.nan))
        print(f"  {tgt:6s} {'straight_line':20s} success {st['success'].mean():.2f}  hazard hit {st['hazard_hit'].mean():.2f}", flush=True)
    df = pd.DataFrame(rows)
    save_table(RUN, f"control3d_seed{seed}", df)
    print(df.groupby(["target", "condition"])[["success", "hazard_hit"]].mean().round(3).unstack(0), flush=True)

log_event(RUN, "end", "total_seconds", round(time.time() - T0, 1))
print("DONE", RUN, f"{time.time() - T0:.0f}s")
