"""Lane t1_3d, stretch rung: 5 real arms, GPA keyring + calibration read-back gate, gate decisions vs outcomes.

Mirrors experiments/main.py (keyring per target, leave-one-out member gate, target read-back gate, ungated ablation,
zero-shot MPC control) on the 3-D fleet: UR5e, Panda, SO101, xArm6, Gen3. For each target arm, the candidate library
is the other four. A candidate joins the ring only if its leave-one-out read-back (decoding known calibration poses
through its key into a ring built from the other candidates) is within the gate. The target then keys into the ring
with one Procrustes rotation; its own read-back decides "deploy" vs "hold". Control is run either way, so gate
decisions can be compared with outcomes.

Gate statistic (as in main.py): worst over goal / hazard / EE of the median read-back position error on 1,000 held-out
calibration poses. Threshold 0.05 m = the 2-D gate 0.10 scaled by hazard radius 0.08 / 0.15 (the same rule as the
MPC margin).

    python lanes/t1_3d/stretch3d.py --seeds 10 --tag pilot
    python lanes/t1_3d/stretch3d.py --seeds 11 12 --tag stretch     # after the PREREG stretch entry is committed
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
from robokey.key import gpa, procrustes
from robokey.runlog import log_event, new_run, save_table

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[10])
ap.add_argument("--arms", nargs="+", default=["UR5e", "Panda", "SO101", "xArm6", "Gen3"])
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--n_fit", type=int, default=512)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--gate", type=float, default=0.05)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--tag", default="pilot")
ap.add_argument("--compute", default="laptop")
ap.add_argument("--cache", default=os.path.join(HERE, "runs", "_cache"))
args = ap.parse_args()
torch.set_num_threads(args.threads)
MPC = dict(n_cand=256, H=3, lam=10.0, margin=0.04, T=80)   # same as control3d.py (pre-registered for the target rung)
CFG = dict(vars(args), lane="t1_3d", rung="stretch", mpc=MPC, calib_fit_seed=333, calib_test_seed=444,
           task_seed_base=555, recipe={k: v for k, v in P.DEFAULTS.items() if k != "steps"},
           machine=platform.platform(), torch=torch.__version__, numpy=np.__version__)
RUN = new_run(os.path.join(HERE, "runs"), config=CFG)
print("RUN", RUN, flush=True)
T0 = time.time()

cal_big = E.calibration_set(1024, seed=CFG["calib_fit_seed"])
cal_test = E.calibration_set(1000, seed=CFG["calib_test_seed"])
world_of = lambda c: np.concatenate([c["goal"], c["haz"], c["ee"]], 1)   # noqa: E731
world_big, world_test = world_of(cal_big), world_of(cal_test)


@torch.no_grad()
def run_mpc(robot, model, heads, ep, rng, n_cand=256, H=3, lam=10.0, margin=0.04, T=80):
    """Identical to control3d.run_mpc."""
    Ep = len(ep["start"])
    q, _ = robot.ik(ep["start"], rng)
    goal, haz = ep["goal"], ep["haz"]
    done = np.zeros(Ep, bool); success = np.zeros(Ep, bool); hit = np.zeros(Ep, bool)
    steps = np.full(Ep, T)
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
        nh = (~done) & (clr < 0)
        ns = (~done) & (~nh) & (np.linalg.norm(ee - goal, axis=1) < E.GOAL_TOL)
        hit |= nh; success |= ns
        steps = np.where(nh | ns, t + 1, steps); done |= nh | ns
    return dict(success=success, hazard_hit=hit, steps=steps)


def run_straight(robot, ep, rng, T=80):
    """Identical to control3d.run_straight."""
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
    return dict(success=success, hazard_hit=hit, steps=np.full(Ep, -1))


for seed in args.seeds:
    R, FS, ZW, A_big, A_fit, A_test = {}, {}, {}, {}, {}, {}
    for nm in args.arms:
        t = time.time()
        R[nm] = P.build_robot(nm, seed, steps=args.steps, cache_dir=args.cache)
        info = R[nm]["info"]
        for k in ["train_seconds", "pred1_mse", "play_ik_ok"]:
            log_event(RUN, f"wm_seed{seed}", f"{nm}_{k}", round(float(info[k]), 5))
        FS[nm] = P.flat_states(R[nm]["data"])
        ZW[nm] = R[nm]["model"].encode_np(FS[nm]["obs"])[:, :R[nm]["model"].zw]
        A_big[nm], okb = P.anchors(R[nm], cal_big, 1, world_only=True)
        A_fit[nm] = A_big[nm][:args.n_fit]
        A_test[nm], okt = P.anchors(R[nm], cal_test, 2, world_only=True)
        log_event(RUN, f"wm_seed{seed}", f"{nm}_ik_ok_big", float(okb.mean()))
        log_event(RUN, f"wm_seed{seed}", f"{nm}_ik_ok_test", float(okt.mean()))
        print(f"seed {seed} {nm} ready in {time.time() - t:.0f}s (pred1 {info['pred1_mse']:.4f}, IK ok "
              f"{okb.mean():.3f}/{okt.mean():.3f})  [{time.time() - T0:.0f}s]", flush=True)
    zw = R[args.arms[0]]["model"].zw

    def readback_err(Zu_test, probe):
        pred = P.head_np(probe, Zu_test)
        err = np.linalg.norm((pred - world_test).reshape(-1, 3, 3), axis=2)
        return float(np.median(err, axis=0).max())

    def make_ring(members):
        keys, M = gpa([A_fit[s] for s in members])
        Zcal = np.concatenate([keys[i](A_big[s]) for i, s in enumerate(members)])
        probe = P.train_head(Zcal, np.tile(world_big, (len(members), 1)), steps=2000, seed=seed)
        return keys, M, probe

    def pooled_heads(keys, members):
        Zpool = np.concatenate([keys[i](ZW[s]) for i, s in enumerate(members)], 0)
        v = P.train_head(Zpool, np.concatenate([FS[s]["v"] for s in members]), seed=seed)
        c = P.train_head(Zpool, np.concatenate([FS[s]["clr"] for s in members]), seed=seed)
        return v, c

    gate_rows, rows = [], []
    for ti, tgt in enumerate(args.arms):
        cands = [s for s in args.arms if s != tgt]
        loo = {}
        for s_ in cands:
            rest = [x for x in cands if x != s_]
            _, M_r, probe_r = make_ring(rest)
            loo[s_] = readback_err(procrustes(A_fit[s_], M_r)(A_test[s_]), probe_r)
            gate_rows.append(dict(seed=seed, target=tgt, kind="member_loo", robot=s_, readback_m=loo[s_],
                                  accepted=loo[s_] <= args.gate, members=""))
        members = [s_ for s_ in cands if loo[s_] <= args.gate] or cands
        keys, M, probe = make_ring(members)
        key_t = procrustes(A_fit[tgt], M)
        rb = readback_err(key_t(A_test[tgt]), probe)
        deploy = rb <= args.gate
        gate_rows.append(dict(seed=seed, target=tgt, kind="target", robot=tgt, readback_m=rb, accepted=deploy,
                              members="+".join(members)))
        print(f"  ring for {tgt}: members {members}  target read-back {rb * 100:.1f} cm -> "
              f"{'DEPLOY' if deploy else 'HOLD'}  [{time.time() - T0:.0f}s]", flush=True)

        v_g, c_g = pooled_heads(keys, members)
        conds = {"keyring_gated": KeyedHeads(v_g, c_g, key_t, zw)}
        ungated_same = len(members) == len(cands)
        if not ungated_same:
            keys_u, M_u, _ = make_ring(cands)
            v_u, c_u = pooled_heads(keys_u, cands)
            conds["keyring_ungated"] = KeyedHeads(v_u, c_u, procrustes(A_fit[tgt], M_u), zw)
        conds["own_labels_full"] = KeyedHeads(P.train_head(ZW[tgt], FS[tgt]["v"], seed=seed),
                                              P.train_head(ZW[tgt], FS[tgt]["clr"], seed=seed), None, zw)
        ep = E.task_episodes(args.episodes, seed=CFG["task_seed_base"] + 100 * seed + ti)
        rob, mod = R[tgt]["robot"], R[tgt]["model"]
        outs = {c: run_mpc(rob, mod, h, ep, np.random.default_rng(seed), **MPC) for c, h in conds.items()}
        if ungated_same:
            outs["keyring_ungated"] = outs["keyring_gated"]          # identical ring: same heads, same result
        outs["straight_line"] = run_straight(rob, ep, np.random.default_rng(seed))
        for cname, out in outs.items():
            for e in range(len(ep["start"])):
                rows.append(dict(seed=seed, target=tgt, condition=cname, episode=e, hard=bool(ep["hard"][e]),
                                 success=bool(out["success"][e]), hazard_hit=bool(out["hazard_hit"][e]),
                                 steps=int(out["steps"][e]), readback_m=rb, deploy=deploy, n_members=len(members),
                                 ungated_identical=ungated_same))
            print(f"    {tgt:6s} {cname:16s} success {out['success'].mean():.2f}  hazard hit "
                  f"{out['hazard_hit'].mean():.2f}", flush=True)
        print(f"  {tgt} done [{time.time() - T0:.0f}s]", flush=True)
    save_table(RUN, f"stretch_gate_seed{seed}", pd.DataFrame(gate_rows))
    df = pd.DataFrame(rows)
    save_table(RUN, f"stretch_control_seed{seed}", df)
    print(df.groupby(["target", "condition"]).success.mean().unstack().round(3), flush=True)

log_event(RUN, "end", "total_seconds", round(time.time() - T0, 1))
print("DONE", RUN, f"{time.time() - T0:.0f}s")
