"""Lane t5_body (exploratory, see PREREG.md): does BODY knowledge move through a key, not only world knowledge?

    python lanes/t5_body/body.py --dim 2d --seed 50 --train D5heat     # train + cache one world model
    python lanes/t5_body/body.py --dim 2d --seed 50                    # all tests for one seed (trains missing models)

Copies (not imports) of core code where the core cannot take a custom robot: build_robot (robokey/pipeline.py,
lanes/t1_3d/pipe3d.py) and run_mpc / run_straight (robokey/control.py, lanes/t1_3d/control3d.py), so a robot can
be a fleet body with a different sensor. Keys, heads and world-model training are the unchanged core / 3-D lane code.
"""
import argparse
import os
import platform
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "lanes", "t1_3d"))
import numpy as np
import pandas as pd
import torch

from robokey.control import KeyedHeads
from robokey.key import gpa, procrustes, random_rotation, shuffled
from robokey.pipeline import head_np, r2, train_head
from robokey.runlog import log_event, new_run, save_table

ap = argparse.ArgumentParser()
ap.add_argument("--dim", choices=["2d", "3d"], required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--train", default=None, help="only train + cache this robot's world model")
ap.add_argument("--episodes", type=int, default=None)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--n_traj", type=int, default=1000)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--compute", default="laptop")
ap.add_argument("--smoke", action="store_true", help="code check only; output goes to runs/_smoke (not results)")
args = ap.parse_args()

if args.dim == "2d":
    import robokey.env as E
    from robokey.wm import train_world_model

    def make(name):  # "D5heat" = fleet D5 body with a heat-map sensor; "B3" = fleet B3 as is
        spec = dict(E.ZOO_SPEC[name[:2]])
        if name[2:]:
            spec["modality"] = name[2:]
        return E.Robot(name, **spec)

    ROBOTS = ["D5cart", "D5polar", "D5heat", "B3", "E3"]
    D5 = ["D5cart", "D5polar", "D5heat"]
    PAIRS = [(r, d, "same_body_other_sensor") for r in D5 for d in D5 if r != d] + \
            [("B3", "E3", "similar_body"), ("E3", "B3", "similar_body")]
    RING = {}
    ZW, STREAMS, EED, DAMP = 8, 2, 2, 1e-2
    MPC = dict(n_cand=256, H=3, lam=10.0, margin=0.08, T=80)
    EPISODES = args.episodes or 100

    def train(data, rob, calib_obs, seed):
        return train_world_model(data, rob.n, zdim=32, iso=1.0, steps=args.steps, seed=seed, split=2 * rob.n, zw=ZW,
                                 groups=rob.groups, calib_obs=calib_obs, streams=STREAMS)
else:
    import env3d as E
    from wm3d import train_world_model

    def make(name):  # "SO101_cart" = fleet SO-101 body, base and gain with a Cartesian sensor
        base = name.split("_")[0]; spec = dict(E.FLEET_SPEC[base])
        if "_" in name:
            spec["modality"] = name.split("_")[1]
        return E.Arm3D(base, **spec)

    ROBOTS = ["SO101", "SO101_cart", "UR5e", "Panda", "xArm6"]
    PAIRS = [("SO101", "SO101_cart", "same_body_other_sensor"), ("UR5e", "xArm6", "similar_body"), ("xArm6", "UR5e", "similar_body")]
    RING = {"SO101": ["UR5e", "Panda"]}
    ZW, STREAMS, EED, DAMP = 12, 3, 3, 1e-3
    MPC = dict(n_cand=256, H=3, lam=10.0, margin=0.04, T=80)
    EPISODES = args.episodes or 100

    def train(data, rob, calib_obs, seed):
        return train_world_model(data, rob.n, zdim=32, iso=1.0, steps=args.steps, seed=seed, split=2 * rob.n, zw=ZW,
                                 groups=rob.groups, calib_obs=calib_obs, streams=STREAMS, ee_dim=3)

torch.set_num_threads(args.threads)
CACHE = os.path.join(HERE, "runs", "_cache")
os.makedirs(CACHE, exist_ok=True)


def build(name, seed):
    """Copy of robokey/pipeline.py::build_robot for a custom robot (same RNG convention, same recipe)."""
    rob = make(name)
    h = zlib.crc32(name.encode()) % 997
    data = E.play_data(rob, args.n_traj, 40, np.random.default_rng(1000 * seed + h))
    test = E.play_data(rob, 200, 40, np.random.default_rng(10_000 + 1000 * seed + h))
    path = os.path.join(CACHE, f"{args.dim}_{name}_s{seed}_n{args.n_traj}_st{args.steps}.pt")
    if os.path.exists(path):
        blob = torch.load(path, weights_only=False); model, info = blob["model"], blob["info"]
    else:
        calib_obs = E.anchor_obs(rob, E.calibration_set(2048, seed=777), np.random.default_rng(seed + 99))[0]
        model, info = train(data, rob, calib_obs, seed)
        torch.save({"model": model, "info": info}, path)
    return dict(name=name, robot=rob, model=model, data=data, test=test, info=info)


if args.train:
    t0 = time.time(); b = build(args.train, args.seed)
    print(f"trained {args.dim} {args.train} seed {args.seed} in {time.time() - t0:.0f}s", flush=True)
    sys.exit(0)

CFG = dict(vars(args), lane="t5_body", status="exploratory", robots=ROBOTS, pairs=PAIRS, ring=RING, mpc=MPC, episodes_used=EPISODES,
           recipe=dict(zdim=32, zw=ZW, streams=STREAMS, balanced=True, calib_white=True, iso=1.0),
           calib_fit_seed=333, calib_test_seed=444, body_fit_seed=333, body_test_seed=444, task_seed_base=555,
           machine=platform.platform(), torch=torch.__version__, numpy=np.__version__)
RUN = new_run(os.path.join(HERE, "runs", "_smoke") if args.smoke else os.path.join(HERE, "runs"), config=CFG)
print("RUN", RUN, flush=True)
T0 = time.time()
seed = args.seed


# ---------------- helpers ----------------
def flat(b):
    d = b["data"]; T1 = d["obs"].shape[1]; k = d["ee"].shape[-1]
    obs = d["obs"].reshape(-1, d["obs"].shape[-1]); ee = d["ee"].reshape(-1, k)
    goal = np.repeat(d["goal"], T1, 0); haz = np.repeat(d["haz"], T1, 0)
    v, clr, _ = E.labels(ee, goal, haz)
    return obs, v, clr


def world_anchors(b, cal, rs):
    o, ok, _ = E.anchor_obs(b["robot"], cal, np.random.default_rng(rs))
    return b["model"].encode_np(o)[:, :ZW]


def body_q(rob, n, rs):
    """Joint configurations from a fixed play routine of `rob` (the recipient). Both robots then set these angles."""
    d = E.play_data(rob, n // 8 + 1, 40, np.random.default_rng(rs))
    o = d["obs"][:, ::5].reshape(-1, d["obs"].shape[-1])[:n]
    return np.arctan2(o[:, :rob.n], o[:, rob.n:2 * rob.n])


def body_latents(b, q, rs):
    rob = b["robot"]; q = np.clip(q, rob.lo, rob.hi)
    g, h = E.sample_world(np.random.default_rng(rs), len(q))
    o = rob.observe(q, g, h, np.random.default_rng(rs + 1))
    return b["model"].encode_np(o)[:, ZW:], q


@torch.no_grad()
def decode_joints(b, zb):
    m = b["model"]; n2 = 2 * b["robot"].n
    return m.dec_b(torch.as_tensor(np.asarray(zb, np.float32))).numpy() * m.o_sd[:n2].numpy() + m.o_mu[:n2].numpy()


@torch.no_grad()
def decode_ee_world(b, z):
    m, rob = b["model"], b["robot"]; i = 2 * rob.n
    x = m.dec(z).numpy()[:, i:i + EED] * m.o_sd[i:i + EED].numpy() + m.o_mu[i:i + EED].numpy()
    return x @ rob.R_wb.T + rob.base


class Borrowed:
    """The recipient's encoder, then world key + body key into the donor's frame; the DONOR's latent dynamics."""

    def __init__(self, R, D, Kw, Kb):
        self.mR, self.mD, self.Kw, self.Kb = R["model"], D["model"], Kw, Kb

    @torch.no_grad()
    def encode(self, o):
        z = self.mR.encode(o).numpy()
        return torch.as_tensor(np.concatenate([self.Kw(z[:, :ZW]), self.Kb(z[:, ZW:])], 1).astype(np.float32))

    def step(self, z, a):
        return self.mD.step(z, a)


@torch.no_grad()
def run_mpc(robot, model, heads, ep, rng, n_cand=256, H=3, lam=10.0, margin=0.08, T=80):
    """Copy of robokey.control.run_mpc with the env module's hazard radius and goal tolerance (2-D or 3-D)."""
    Ep = len(ep["start"]); q, _ = robot.ik(ep["start"], rng); goal, haz = ep["goal"], ep["haz"]
    done = np.zeros(Ep, bool); success = np.zeros(Ep, bool); hit = np.zeros(Ep, bool); steps = np.full(Ep, T)
    n = robot.n
    for t in range(T):
        act = np.zeros((Ep, n), np.float32); live = np.where(~done)[0]
        if len(live) == 0:
            break
        o = robot.observe(q[live], goal[live], haz[live], rng)
        z0 = model.encode(torch.as_tensor(o)); L = len(live)
        cand = rng.uniform(-1, 1, (L, n_cand, n)).astype(np.float32); cand[:, 0] = 0.0
        z = z0[:, None, :].expand(L, n_cand, z0.shape[1]).reshape(L * n_cand, -1)
        a = torch.as_tensor(cand.reshape(L * n_cand, n)); pen = np.zeros(L * n_cand)
        for _ in range(H):
            z = model.step(z, a); v, c = heads(z.numpy()); pen += np.maximum(margin - c, 0) / margin
        act[live] = cand[np.arange(L), (v + lam * pen).reshape(L, n_cand).argmin(1)]
        q = robot.step(q, act); ee = robot.fk(q)
        clr = np.linalg.norm(ee - haz, axis=1) - E.HAZ_R
        nh = (~done) & (clr < 0); ns = (~done) & (~nh) & (np.linalg.norm(ee - goal, axis=1) < E.GOAL_TOL)
        hit |= nh; success |= ns; steps = np.where(nh | ns, t + 1, steps); done |= nh | ns
    return dict(success=success, hazard_hit=hit, steps=steps)


def run_straight(robot, ep, rng, T=80):
    """Copy of the privileged straight-line baseline (knows the goal, ignores the hazard)."""
    q, _ = robot.ik(ep["start"], rng); goal, haz = ep["goal"], ep["haz"]; d = goal.shape[1]
    Ep = len(goal); done = np.zeros(Ep, bool); success = np.zeros(Ep, bool); hit = np.zeros(Ep, bool)
    for _ in range(T):
        e = goal - robot.fk(q); J = robot.jac(q)
        dq = np.transpose(J, (0, 2, 1)) @ np.linalg.solve(J @ np.transpose(J, (0, 2, 1)) + DAMP * np.eye(d), e[..., None])
        a = np.clip(dq[..., 0] / (E.DQ * robot.gain), -1, 1); a[done] = 0
        q = robot.step(q, a); ee = robot.fk(q)
        clr = np.linalg.norm(ee - haz, axis=1) - E.HAZ_R
        nh = (~done) & (clr < 0); ns = (~done) & (~nh) & (np.linalg.norm(ee - goal, axis=1) < E.GOAL_TOL)
        hit |= nh; success |= ns; done |= nh | ns
    return dict(success=success, hazard_hit=hit, steps=np.full(Ep, -1))


# ---------------- load models, heads, anchors ----------------
B, HEADS, ZWF, AF = {}, {}, {}, {}
cal_fit, cal_test = E.calibration_set(512, seed=333), E.calibration_set(1000, seed=444)
info_rows = []
for nm in ROBOTS:
    t1 = time.time(); B[nm] = build(nm, seed)
    obs, v, clr = flat(B[nm])
    ZWF[nm] = B[nm]["model"].encode_np(obs)[:, :ZW]
    HEADS[nm] = (train_head(ZWF[nm], v, seed=seed), train_head(ZWF[nm], clr, seed=seed), v, clr)
    AF[nm] = world_anchors(B[nm], cal_fit, 1)
    info_rows.append(dict(seed=seed, robot=nm, train_seconds=B[nm]["info"].get("train_seconds"), modality=B[nm]["robot"].modality))
    print(f"loaded {nm} + heads ({time.time() - t1:.0f}s)", flush=True)
save_table(RUN, f"models_{args.dim}_seed{seed}", pd.DataFrame(info_rows))

swap_rows, roll_rows, ep_rows = [], [], []
episodes = {}
for ti, rname in enumerate(dict.fromkeys(r for r, _, _ in PAIRS)):
    episodes[rname] = E.task_episodes(EPISODES, seed=555 + 100 * seed + ti)


def control(rname, cond, donor, group, model, heads):
    R = B[rname]; ep = episodes[rname]
    out = run_mpc(R["robot"], model, heads, ep, np.random.default_rng(seed), **MPC) if model is not None \
        else run_straight(R["robot"], ep, np.random.default_rng(seed))
    for e in range(len(ep["start"])):
        ep_rows.append(dict(seed=seed, recipient=rname, donor=donor, group=group, condition=cond, episode=e, hard=bool(ep["hard"][e]),
                            success=bool(out["success"][e]), hazard_hit=bool(out["hazard_hit"][e]), steps=int(out["steps"][e])))
    print(f"  {rname:11s} <- {donor:11s} {cond:26s} success {out['success'].mean():.3f}  hit {out['hazard_hit'].mean():.3f}"
          f"  ({time.time() - T0:.0f}s)", flush=True)


# per-recipient references
for rname in dict.fromkeys(r for r, _, _ in PAIRS):
    vR, cR, _, _ = HEADS[rname]
    control(rname, "own_labels", "-", "reference", B[rname]["model"], KeyedHeads(vR, cR, None, ZW))
    control(rname, "straight_line", "-", "reference", None, None)
    if rname in RING:
        mem = RING[rname]; keys, M = gpa([AF[s] for s in mem])
        Zp = np.concatenate([keys[i](ZWF[s]) for i, s in enumerate(mem)])
        vr = train_head(Zp, np.concatenate([HEADS[s][2] for s in mem]), seed=seed)
        cr = train_head(Zp, np.concatenate([HEADS[s][3] for s in mem]), seed=seed)
        control(rname, "ring_heads_cross_body", "+".join(mem), "reference",
                B[rname]["model"], KeyedHeads(vr, cr, procrustes(AF[rname], M), ZW))

for rname, dname, group in PAIRS:
    R, D = B[rname], B[dname]; rng = np.random.default_rng(seed)
    # world key (as in the main lane) and body key (matched joint angles)
    Kw = procrustes(AF[rname], AF[dname])
    qf = body_q(R["robot"], 512, 333); qt = body_q(R["robot"], 1000, 444)
    ZbR_f, _ = body_latents(R, qf, 11); ZbD_f, _ = body_latents(D, qf, 12)
    ZbR_t, _ = body_latents(R, qt, 13); ZbD_t, qD_t = body_latents(D, qt, 14)
    Kb = procrustes(ZbR_f, ZbD_f)
    Kb_rand = random_rotation(ZbR_f, ZbD_f, np.random.default_rng(seed)); Kb_shuf = shuffled(ZbR_f, ZbD_f, np.random.default_rng(seed))
    Kw_rand = random_rotation(AF[rname], AF[dname], np.random.default_rng(seed + 1))
    truth = np.concatenate([np.sin(qD_t), np.cos(qD_t)], 1)
    for meth, zb in [("procrustes", Kb(ZbR_t)), ("random_rot", Kb_rand(ZbR_t)), ("shuffled", Kb_shuf(ZbR_t)), ("donor_self", ZbD_t)]:
        swap_rows.append(dict(seed=seed, recipient=rname, donor=dname, group=group, method=meth, r2=r2(truth, decode_joints(D, zb)),
                              mean_abs_err_rad=float(np.abs((np.arctan2(*np.split(decode_joints(D, zb), 2, 1)) - qD_t + np.pi) % (2 * np.pi) - np.pi).mean())))
    print(f"[{rname} <- {dname}] body swap R2: " + ", ".join(f"{r['method']}={r['r2']:.3f}" for r in swap_rows[-4:]), flush=True)

    # borrowed dynamics: 5-step open-loop end-effector prediction on the recipient's held-out play
    te = R["test"]; starts = np.arange(0, 36, 5)
    o0 = te["obs"][:, starts].reshape(-1, te["obs"].shape[-1])
    variants = {"own_model": (R, None, None), "borrowed_keyed": (D, Kw, Kb), "borrowed_body_random": (D, Kw, Kb_rand),
                "borrowed_all_random": (D, Kw_rand, Kb_rand)}
    for vname, (Mb, kw, kb) in variants.items():
        with torch.no_grad():
            z = R["model"].encode(torch.as_tensor(o0))
            if kw is not None:
                zn = z.numpy(); z = torch.as_tensor(np.concatenate([kw(zn[:, :ZW]), kb(zn[:, ZW:])], 1).astype(np.float32))
            for k in range(1, 6):
                a = torch.as_tensor(te["act"][:, starts + k - 1].reshape(-1, te["act"].shape[-1]))
                z = Mb["model"].step(z, a)
                err = np.linalg.norm(decode_ee_world(Mb, z) - te["ee"][:, starts + k].reshape(-1, EED), axis=1)
                roll_rows.append(dict(seed=seed, recipient=rname, donor=dname, group=group, variant=vname, k=k, n=len(err),
                                      ee_err_mean=float(err.mean()), ee_err_median=float(np.median(err))))
    for k in range(1, 6):
        still = np.linalg.norm(te["ee"][:, starts] - te["ee"][:, starts + k], axis=-1).ravel()
        roll_rows.append(dict(seed=seed, recipient=rname, donor=dname, group=group, variant="no_motion", k=k, n=len(still),
                              ee_err_mean=float(still.mean()), ee_err_median=float(np.median(still))))
    print(f"[{rname} <- {dname}] 5-step EE error: " + ", ".join(f"{r['variant']}={r['ee_err_mean']:.4f}" for r in roll_rows if r["k"] == 5 and r["recipient"] == rname and r["donor"] == dname), flush=True)

    # control
    vD, cD, _, _ = HEADS[dname]
    control(rname, "donor_heads_own_dynamics", dname, group, R["model"], KeyedHeads(vD, cD, Kw, ZW))
    control(rname, "borrowed_world_model", dname, group, Borrowed(R, D, Kw, Kb), KeyedHeads(vD, cD, None, ZW))
    control(rname, "borrowed_body_random", dname, group, Borrowed(R, D, Kw, Kb_rand), KeyedHeads(vD, cD, None, ZW))
    control(rname, "borrowed_all_random", dname, group, Borrowed(R, D, Kw_rand, Kb_rand), KeyedHeads(vD, cD, None, ZW))
    save_table(RUN, f"body_swap_{args.dim}_seed{seed}", pd.DataFrame(swap_rows))
    save_table(RUN, f"rollout_{args.dim}_seed{seed}", pd.DataFrame(roll_rows))
    save_table(RUN, f"control_{args.dim}_seed{seed}", pd.DataFrame(ep_rows))

log_event(RUN, "end", "total_seconds", round(time.time() - T0, 1))
print("DONE", RUN, f"{time.time() - T0:.0f}s", flush=True)
