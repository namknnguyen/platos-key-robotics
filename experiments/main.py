"""Confirmatory experiments for "Plato's Key for robots" (see PREREGISTRATION.md).

Every robot's world model is trained on its own reward-free play data with fresh seeds (not the
pilot seed 0). Each robot takes a turn as the "new robot" (target); the other five are the library.

Stages (all tables saved per row under runs/<run-id>/csv/):
  swap      E1  Plato's-Key swap test: donor latent -> key -> recipient's world-state probe.
  heads     E2  zero-shot transfer of knowledge heads (value, hazard clearance, success) + label-budget baseline.
  control   E3  zero-shot task control on the new robot with keyed heads (MPC in its own world model).
  anchors   E4  anchor-count curve (rotation vs ridge vs MLP adapter).
  ring      E6  keyring size: 1..5 source robots.
  finetune  E7  head start: keyed heads + N target labels vs scratch with N labels.
"""
import sys, os, time, json, itertools, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

from robokey.env import ZOO, calibration_set, task_episodes
from robokey.pipeline import build_robot, flat_states, anchors, train_head, head_np, r2, Head
from robokey.key import fit_key, gpa, procrustes, key_residual
from robokey.control import KeyedHeads, run_mpc, run_straight
from robokey.runlog import new_run, log_event, save_table, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
ap.add_argument("--stages", nargs="+", default=["swap", "heads", "control", "anchors", "ring", "finetune"])
ap.add_argument("--split", type=int, default=1)
ap.add_argument("--iso", type=float, default=1.0)
ap.add_argument("--zdim", type=int, default=32)
ap.add_argument("--zw", type=int, default=8)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--bal", type=int, default=1)
ap.add_argument("--cw", type=int, default=1)
ap.add_argument("--gate", type=float, default=0.10)
ap.add_argument("--streams", type=int, default=0)
ap.add_argument("--n_fit", type=int, default=512)
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--targets", nargs="+", default=ZOO)
ap.add_argument("--tag", default="main")
args = ap.parse_args()

CFG = dict(vars(args), calib_fit_seed=333, calib_test_seed=444, calib_train_seed=777, task_seed_base=555, head_steps=3000,
           mpc=dict(n_cand=256, H=3, lam=10.0, margin=0.08, T=80))
RUN = new_run(os.path.join(ROOT, "runs"), config=CFG)
print("RUN", RUN, flush=True)
log_event(RUN, "setup", "tag", args.tag)
log_event(RUN, "setup", "torch_threads", torch.get_num_threads())
CACHE = os.path.join(ROOT, "runs", "_cache_main")
T0 = time.time()

cal_fit = calibration_set(args.n_fit, seed=CFG["calib_fit_seed"])
cal_big = calibration_set(1024, seed=CFG["calib_fit_seed"])  # superset for the anchor curve (same seed => first n_fit identical)
cal_test = calibration_set(1000, seed=CFG["calib_test_seed"])
world_test = np.concatenate([cal_test["goal"], cal_test["haz"], cal_test["ee"]], 1)
world_big = np.concatenate([cal_big["goal"], cal_big["haz"], cal_big["ee"]], 1)


def auc(y, s):
    y = np.asarray(y).astype(int)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def head_metrics(vh, ch, sh, Zw, fs):
    v = head_np(vh, Zw)[:, 0]; c = head_np(ch, Zw)[:, 0]; s = head_np(sh, Zw)[:, 0]
    danger = fs["clr"] < 0.05
    return dict(value_r2=r2(fs["v"], v), clear_r2=r2(fs["clr"], c), danger_auc=auc(danger, -c), success_auc=auc(fs["succ"], s),
                value_mae=float(np.abs(fs["v"] - v).mean()))


class Composed:
    """head(key(z)) as a single callable head for head_np."""
    def __init__(self, head, key):
        self.head, self.key = head, key
    def __call__(self, z):
        zz = self.key(z.numpy() if torch.is_tensor(z) else z)
        return self.head(torch.as_tensor(np.asarray(zz, np.float32)))


for seed in args.seeds:
    # ---------------- build the fleet ----------------
    R, FS, ZW, ZWt, A_fit, A_big, A_test = {}, {}, {}, {}, {}, {}, {}
    for nm in ZOO:
        t = time.time()
        R[nm] = build_robot(nm, seed, zdim=args.zdim, iso=args.iso, steps=args.steps, cache_dir=CACHE, split=bool(args.split), zw=args.zw,
                            balanced=bool(args.bal), calib_white=bool(args.cw), streams=args.streams)
        info = R[nm]["info"]
        for k in ["train_seconds", "rec_mse", "pred1_mse", "pred3_mse"]:
            log_event(RUN, f"wm_seed{seed}", f"{nm}_{k}", round(info[k], 5))
        m = R[nm]["model"]; zw = m.zw
        FS[nm] = flat_states(R[nm]["data"]); ZW[nm] = m.encode_np(FS[nm]["obs"])[:, :zw]
        FS[nm + "_test"] = flat_states(R[nm]["test"]); ZWt[nm] = m.encode_np(FS[nm + "_test"]["obs"])[:, :zw]
        A_big[nm], okb = anchors(R[nm], cal_big, 1, world_only=True)
        A_fit[nm] = A_big[nm][:args.n_fit]
        A_test[nm], okt = anchors(R[nm], cal_test, 2, world_only=True)
        log_event(RUN, f"wm_seed{seed}", f"{nm}_ik_ok_fit", float(okb.mean()))
        log_event(RUN, f"wm_seed{seed}", f"{nm}_ik_ok_test", float(okt.mean()))
        print(f"seed {seed} built {nm} in {time.time()-t:.0f}s  pred1 {info['pred1_mse']:.4f}", flush=True)
    zw = R[ZOO[0]]["model"].zw

    # ---------------- per-robot knowledge heads (the expensive, label-hungry part) ----------------
    HEADS = {}
    for nm in ZOO:
        HEADS[nm] = dict(v=train_head(ZW[nm], FS[nm]["v"], seed=seed), c=train_head(ZW[nm], FS[nm]["clr"], seed=seed),
                         s=train_head(ZW[nm], FS[nm]["succ"], seed=seed), w=train_head(ZW[nm], FS[nm]["world"], seed=seed))
    print(f"heads trained {time.time()-T0:.0f}s", flush=True)

    # ---------------- E1 swap test ----------------
    if "swap" in args.stages:
        rows = []
        for d, r in itertools.permutations(ZOO, 2):
            for kind in ["procrustes", "ridge", "mlp", "random_rot", "shuffled"]:
                key = fit_key(kind, A_fit[d], A_fit[r], np.random.default_rng(seed))
                pred = head_np(HEADS[r]["w"], key(A_test[d]))
                err = np.linalg.norm((pred - world_test).reshape(-1, 3, 2), axis=2)
                rows.append(dict(seed=seed, donor=d, recipient=r, method=kind, n_anchor=args.n_fit, n_test=len(world_test),
                                 acc_all3=float((err < 0.1).all(1).mean()), acc_goal=float((err[:, 0] < 0.1).mean()),
                                 acc_haz=float((err[:, 1] < 0.1).mean()), acc_ee=float((err[:, 2] < 0.1).mean()),
                                 err_goal=err[:, 0].mean(), err_haz=err[:, 1].mean(), err_ee=err[:, 2].mean(),
                                 r2=r2(world_test, pred),
                                 resid=key_residual(key, A_test[d], A_test[r]) if kind != "mlp" else float("nan")))
        for r in ZOO:
            pred = head_np(HEADS[r]["w"], A_test[r]); err = np.linalg.norm((pred - world_test).reshape(-1, 3, 2), axis=2)
            rows.append(dict(seed=seed, donor=r, recipient=r, method="self", n_anchor=0, n_test=len(world_test),
                             acc_all3=float((err < 0.1).all(1).mean()), acc_goal=float((err[:, 0] < 0.1).mean()),
                             acc_haz=float((err[:, 1] < 0.1).mean()), acc_ee=float((err[:, 2] < 0.1).mean()),
                             err_goal=err[:, 0].mean(), err_haz=err[:, 1].mean(), err_ee=err[:, 2].mean(), r2=r2(world_test, pred), resid=0.0))
        save_table(RUN, f"swap_seed{seed}", pd.DataFrame(rows))
        print(f"E1 swap done {time.time()-T0:.0f}s", flush=True)

    # ---------------- keyring per target (GPA over the other five, gated by calibration read-back) ----------------
    def readback_err(Zu_test, probe):
        """Gate statistic: worst (max) over goal / hazard / EE of the median read-back position error when keyed
        held-out calibration latents are decoded by the ring's calibration probe. Calibration poses are known by construction."""
        pred = head_np(probe, Zu_test)
        err = np.linalg.norm((pred - world_test).reshape(-1, 3, 2), axis=2)
        return float(np.median(err, axis=0).max()), err

    def make_ring(members):
        keys, M = gpa([A_fit[s] for s in members])
        # calibration read-back probe: trained only on calibration states (world state known by construction)
        Zcal = np.concatenate([keys[i](A_big[s]) for i, s in enumerate(members)])
        probe = train_head(Zcal, np.tile(world_big, (len(members), 1)), steps=2000, seed=seed)
        return keys, M, probe

    RING, GATE_ROWS = {}, []
    for tgt in args.targets:
        cands = [s for s in ZOO if s != tgt]
        # leave-one-out read-back of each candidate member against a ring built from the other candidates
        loo = {}
        for s_ in cands:
            rest = [x for x in cands if x != s_]
            keys_r, M_r, probe_r = make_ring(rest)
            k = procrustes(A_fit[s_], M_r)
            loo[s_] = readback_err(k(A_test[s_]), probe_r)[0]
            GATE_ROWS.append(dict(seed=seed, target=tgt, kind="member_loo", robot=s_, readback_median_err=loo[s_], accepted=loo[s_] <= args.gate))
        members = [s_ for s_ in cands if loo[s_] <= args.gate] or cands
        keys, M, probe = make_ring(members)
        Zpool = np.concatenate([keys[i](ZW[s_]) for i, s_ in enumerate(members)], 0)
        pool = {k_: np.concatenate([FS[s_][k_] for s_ in members], 0) for k_ in ["v", "clr", "succ"]}
        RING[tgt] = dict(srcs=members, M=M, keys=keys, probe=probe,
                         v=train_head(Zpool, pool["v"], seed=seed), c=train_head(Zpool, pool["clr"], seed=seed),
                         s=train_head(Zpool, pool["succ"], seed=seed))
        # the new robot's own gate: read-back of its keyed held-out calibration latents
        kt = procrustes(A_fit[tgt], M)
        RING[tgt]["readback"] = readback_err(kt(A_test[tgt]), probe)[0]
        RING[tgt]["deploy"] = RING[tgt]["readback"] <= args.gate
        GATE_ROWS.append(dict(seed=seed, target=tgt, kind="target", robot=tgt, readback_median_err=RING[tgt]["readback"],
                              accepted=RING[tgt]["deploy"], members="+".join(members)))
        print(f"ring for {tgt}: members {members}  target read-back {RING[tgt]['readback']:.3f} deploy={RING[tgt]['deploy']}", flush=True)
    save_table(RUN, f"gate_seed{seed}", pd.DataFrame(GATE_ROWS))
    print(f"keyrings built {time.time()-T0:.0f}s", flush=True)

    def ring_key(tgt, kind, n=None):
        n = n or args.n_fit
        M = RING[tgt]["M"]
        Mn = gpa_consensus_subset(tgt, n) if n != args.n_fit else M
        return fit_key(kind, A_big[tgt][:n], Mn, np.random.default_rng(seed))

    def gpa_consensus_subset(tgt, n):
        # consensus anchors for the first n calibration states: map each source's anchors with its ring key, average.
        srcs = RING[tgt]["srcs"]
        return np.mean([RING[tgt]["keys"][i](A_big[s][:n]) for i, s in enumerate(srcs)], 0)

    def ring_heads_all(tgt):
        """ungated ring over all five others (for the gate ablation)."""
        cands = [s for s in ZOO if s != tgt]
        keys, M, _ = make_ring(cands)
        Zpool = np.concatenate([keys[i](ZW[s_]) for i, s_ in enumerate(cands)], 0)
        v = train_head(Zpool, np.concatenate([FS[s_]["v"] for s_ in cands]), seed=seed)
        c = train_head(Zpool, np.concatenate([FS[s_]["clr"] for s_ in cands]), seed=seed)
        return v, c, procrustes(A_fit[tgt], M)

    # ---------------- E2 zero-shot head transfer ----------------
    if "heads" in args.stages:
        rows = []
        for tgt in args.targets:
            fs_t = FS[tgt + "_test"]; Zt = ZWt[tgt]
            for kind in ["procrustes", "ridge", "mlp", "random_rot", "shuffled"]:
                key = ring_key(tgt, kind)
                Zk = key(Zt)
                rows.append(dict(seed=seed, target=tgt, source="keyring", ring_members="+".join(RING[tgt]["srcs"]), deploy=RING[tgt]["deploy"], method=kind, n_labels_target=0,
                                 **head_metrics(RING[tgt]["v"], RING[tgt]["c"], RING[tgt]["s"], Zk, fs_t)))
                for src in [x for x in ZOO if x != tgt]:
                    k1 = fit_key(kind, A_fit[tgt], A_fit[src], np.random.default_rng(seed))
                    rows.append(dict(seed=seed, target=tgt, source=src, method=kind, n_labels_target=0,
                                     **head_metrics(HEADS[src]["v"], HEADS[src]["c"], HEADS[src]["s"], k1(Zt), fs_t)))
            # own heads with a label budget (no transfer)
            rng = np.random.default_rng(seed)
            for N in [30, 100, 300, 1000, 3000, 10000, len(ZW[tgt])]:
                idx = rng.choice(len(ZW[tgt]), N, replace=False)
                st = 3000 if N == len(ZW[tgt]) else 2000
                hv = train_head(ZW[tgt][idx], FS[tgt]["v"][idx], steps=st, seed=seed)
                hc = train_head(ZW[tgt][idx], FS[tgt]["clr"][idx], steps=st, seed=seed)
                hs = train_head(ZW[tgt][idx], FS[tgt]["succ"][idx], steps=st, seed=seed)
                rows.append(dict(seed=seed, target=tgt, source="own", method="own_labels", n_labels_target=N,
                                 **head_metrics(hv, hc, hs, Zt, fs_t)))
                if N == len(ZW[tgt]):
                    HEADS[tgt]["own_full"] = (hv, hc)
                if N in (100, 1000):
                    HEADS[tgt][f"own_{N}"] = (hv, hc)
            print(f"E2 heads {tgt} {time.time()-T0:.0f}s", flush=True)
        save_table(RUN, f"heads_seed{seed}", pd.DataFrame(rows))

    # ---------------- E3 zero-shot control ----------------
    if "control" in args.stages:
        rows = []
        mp = CFG["mpc"]
        for ti, tgt in enumerate(args.targets):
            rob, mod = R[tgt]["robot"], R[tgt]["model"]
            ep = task_episodes(args.episodes, seed=CFG["task_seed_base"] + 100 * seed + ti)
            conds = {}
            for kind in ["procrustes", "ridge", "mlp", "random_rot", "shuffled"]:
                conds[f"keyring_{kind}"] = KeyedHeads(RING[tgt]["v"], RING[tgt]["c"], ring_key(tgt, kind), zw)
            vu, cu, ku = ring_heads_all(tgt)
            conds["keyring_ungated_procrustes"] = KeyedHeads(vu, cu, ku, zw)
            log_event(RUN, f"control_seed{seed}", f"{tgt}_ring_members", "+".join(RING[tgt]["srcs"]))
            log_event(RUN, f"control_seed{seed}", f"{tgt}_readback", round(RING[tgt]["readback"], 4))
            if "own_full" in HEADS[tgt]:
                conds["own_labels_full"] = KeyedHeads(*HEADS[tgt]["own_full"], None, zw)
                conds["own_labels_1000"] = KeyedHeads(*HEADS[tgt]["own_1000"], None, zw)
                conds["own_labels_100"] = KeyedHeads(*HEADS[tgt]["own_100"], None, zw)
            for cname, heads in conds.items():
                out = run_mpc(rob, mod, heads, ep, np.random.default_rng(seed), n_cand=mp["n_cand"], H=mp["H"], lam=mp["lam"], margin=mp["margin"], T=mp["T"])
                for e in range(len(ep["start"])):
                    rows.append(dict(seed=seed, target=tgt, condition=cname, episode=e, hard=bool(ep["hard"][e]), deploy=bool(RING[tgt]["deploy"]),
                                     success=bool(out["success"][e]), hazard_hit=bool(out["hazard_hit"][e]), steps=int(out["steps"][e]),
                                     final_dist=float(out["final_dist"][e]), min_clearance=float(out["min_clearance"][e])))
            st = run_straight(rob, ep, np.random.default_rng(seed))
            for e in range(len(ep["start"])):
                rows.append(dict(seed=seed, target=tgt, condition="straight_line_privileged", episode=e, hard=bool(ep["hard"][e]), deploy=bool(RING[tgt]["deploy"]),
                                 success=bool(st["success"][e]), hazard_hit=bool(st["hazard_hit"][e]), steps=-1, final_dist=np.nan, min_clearance=np.nan))
            df_t = pd.DataFrame([r for r in rows if r["target"] == tgt])
            print(f"E3 control {tgt} {time.time()-T0:.0f}s\n", df_t.groupby("condition")[["success", "hazard_hit"]].mean().round(2).T, flush=True)
        save_table(RUN, f"control_seed{seed}", pd.DataFrame(rows))

    # ---------------- E4 anchor-count curve ----------------
    if "anchors" in args.stages:
        rows = []
        for tgt in args.targets:
            fs_t = FS[tgt + "_test"]; Zt = ZWt[tgt]
            for n in [8, 16, 32, 64, 128, 256, 512, 1024]:
                Mn = gpa_consensus_subset(tgt, n)
                for kind in ["procrustes", "ridge", "mlp"]:
                    key = fit_key(kind, A_big[tgt][:n], Mn, np.random.default_rng(seed))
                    rows.append(dict(seed=seed, target=tgt, n_anchor=n, method=kind,
                                     **head_metrics(RING[tgt]["v"], RING[tgt]["c"], RING[tgt]["s"], key(Zt), fs_t)))
        save_table(RUN, f"anchors_seed{seed}", pd.DataFrame(rows))
        print(f"E4 anchors done {time.time()-T0:.0f}s", flush=True)

    # ---------------- E6 keyring size ----------------
    if "ring" in args.stages:
        rows = []
        for tgt in args.targets:
            others = [s for s in ZOO if s != tgt]; fs_t = FS[tgt + "_test"]; Zt = ZWt[tgt]
            for m in range(1, 6):
                for combo in itertools.combinations(others, m):
                    if m == 1:
                        keys, M = [procrustes(A_fit[combo[0]], A_fit[combo[0]])], A_fit[combo[0]]
                    else:
                        keys, M = gpa([A_fit[s] for s in combo])
                    Zpool = np.concatenate([keys[i](ZW[s]) for i, s in enumerate(combo)], 0)
                    hv = train_head(Zpool, np.concatenate([FS[s]["v"] for s in combo]), steps=1000, seed=seed)
                    key = procrustes(A_fit[tgt], M)
                    rows.append(dict(seed=seed, target=tgt, ring_size=m, sources="+".join(combo), value_r2=r2(fs_t["v"], head_np(hv, key(Zt))[:, 0])))
            print(f"E6 ring {tgt} {time.time()-T0:.0f}s", flush=True)
        save_table(RUN, f"ring_seed{seed}", pd.DataFrame(rows))

    # ---------------- E7 head start: keyed init + N labels vs scratch ----------------
    if "finetune" in args.stages:
        rows = []
        for tgt in args.targets:
            fs_t = FS[tgt + "_test"]; Zt = ZWt[tgt]
            key = ring_key(tgt, "procrustes"); Zk_train = key(ZW[tgt]); Zk_test = key(Zt)
            rng = np.random.default_rng(seed + 7)
            for N in [30, 100, 300, 1000]:
                idx = rng.choice(len(ZW[tgt]), N, replace=False)
                for name in ["v", "c"]:
                    lab = {"v": "v", "c": "clr"}[name]
                    # scratch
                    h0 = train_head(ZW[tgt][idx], FS[tgt][lab][idx], steps=1000, seed=seed)
                    # keyed + fine-tune (copy ring head, train on keyed target latents)
                    import copy
                    h1 = copy.deepcopy(RING[tgt][name]); h1.train()
                    opt = torch.optim.Adam(h1.net.parameters(), lr=3e-4, weight_decay=1e-4)
                    X = torch.as_tensor(Zk_train[idx], dtype=torch.float32); Y = torch.as_tensor(FS[tgt][lab][idx], dtype=torch.float32)[:, None]
                    for _ in range(300):
                        loss = ((h1(X) - Y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
                    h1.eval()
                    y = fs_t[lab]
                    rows.append(dict(seed=seed, target=tgt, head=name, n_labels_target=N, method="scratch", r2=r2(y, head_np(h0, Zt)[:, 0])))
                    rows.append(dict(seed=seed, target=tgt, head=name, n_labels_target=N, method="keyed_finetune", r2=r2(y, head_np(h1, Zk_test)[:, 0])))
                    rows.append(dict(seed=seed, target=tgt, head=name, n_labels_target=N, method="keyed_zeroshot", r2=r2(y, head_np(RING[tgt][name], Zk_test)[:, 0])))
        save_table(RUN, f"finetune_seed{seed}", pd.DataFrame(rows))
        print(f"E7 finetune done {time.time()-T0:.0f}s", flush=True)

log_event(RUN, "end", "total_seconds", round(time.time() - T0, 1))
print("DONE", RUN, f"{time.time()-T0:.0f}s")
