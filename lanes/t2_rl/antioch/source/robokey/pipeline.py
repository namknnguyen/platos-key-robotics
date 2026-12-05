"""Shared pipeline pieces: build a robot's world model from play data, encode calibration anchors,
train knowledge heads, and wrap heads behind a key."""
from __future__ import annotations
import os, time, zlib
import numpy as np
import torch
import torch.nn as nn

from .env import make_robot, play_data, calibration_set, anchor_obs, labels
from .wm import train_world_model, eval_world_model, mlp

torch.set_num_threads(1)
CALIB_TRAIN_SEED = 777  # calibration states used for whitening during training (distinct from key-fit and test sets)


def build_robot(name, seed, zdim=32, iso=1.0, n_traj=1000, T=40, steps=4000, cache_dir=None, log=None, split=False, zw=8, balanced=False, calib_white=False, streams=0):
    """Train (or load) robot `name`'s world model from reward-free play data."""
    path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"{name}_s{seed}_z{zdim}_iso{iso}_n{n_traj}_st{steps}_split{int(split)}_zw{zw}_bal{int(balanced)}_cw{int(calib_white)}" + (f"_st{streams}" if streams else "") + ".pt")
    robot = make_robot(name)
    rng = np.random.default_rng(1000 * seed + zlib.crc32(name.encode()) % 997)
    data = play_data(robot, n_traj, T, rng)
    test = play_data(robot, 200, T, np.random.default_rng(10_000 + 1000 * seed + zlib.crc32(name.encode()) % 997))
    calib_obs = None
    if calib_white:
        # the robot runs the standard *training* calibration routine (its own IK, no labels)
        calib_obs = anchor_obs(robot, calibration_set(2048, seed=CALIB_TRAIN_SEED), np.random.default_rng(seed + 99))[0]
    if path and os.path.exists(path):
        blob = torch.load(path, weights_only=False, map_location="cuda")
        model, info = blob["model"], blob["info"]
    else:
        model, info = train_world_model(data, robot.n, zdim=zdim, iso=iso, steps=steps, seed=seed, log=log,
                                         split=(2 * robot.n if split else None), zw=zw,
                                         groups=(robot.groups if balanced else None), calib_obs=calib_obs, streams=streams)
        if path:
            torch.save({"model": model, "info": info}, path)
    info = dict(info, **eval_world_model(model, test))
    return dict(name=name, robot=robot, model=model, data=data, test=test, info=info, seed=seed)


def flat_states(data):
    """All states of a play dataset with their world-state labels (for heads / probes)."""
    obs = data["obs"].reshape(-1, data["obs"].shape[-1])
    T1 = data["obs"].shape[1]
    ee = data["ee"].reshape(-1, 2)
    goal = np.repeat(data["goal"], T1, 0); haz = np.repeat(data["haz"], T1, 0)
    v, clr, succ = labels(ee, goal, haz)
    world = np.concatenate([goal, haz, ee], 1).astype(np.float32)
    return dict(obs=obs, ee=ee, goal=goal, haz=haz, v=v, clr=clr, succ=succ, world=world)


def anchors(R, calib, seed, world_only=False):
    o, ok, q = anchor_obs(R["robot"], calib, np.random.default_rng(seed))
    Z = R["model"].encode_np(o)
    return (Z[:, :R["model"].zw] if world_only else Z), ok


# ---------------- heads ----------------
class Head(nn.Module):
    """Generic MLP head on a (frozen) latent. Targets are standardised internally."""

    def __init__(self, zdim, out, hid=256):
        super().__init__()
        self.net = mlp(zdim, hid, out)
        self.register_buffer("y_mu", torch.zeros(out)); self.register_buffer("y_sd", torch.ones(out))
        self.register_buffer("z_mu", torch.zeros(zdim)); self.register_buffer("z_sd", torch.ones(zdim))

    def forward(self, z):
        return self.net((z - self.z_mu) / self.z_sd) * self.y_sd + self.y_mu


def train_head(Z, Y, steps=3000, bs=512, lr=1e-3, seed=0, wd=1e-4):
    torch.manual_seed(seed)
    Z = torch.as_tensor(Z, dtype=torch.float32, device="cuda"); Y = torch.as_tensor(Y, dtype=torch.float32, device="cuda")
    if Y.ndim == 1:
        Y = Y[:, None]
    h = Head(Z.shape[1], Y.shape[1]).cuda()
    h.z_mu.copy_(Z.mean(0)); h.z_sd.copy_(Z.std(0) + 1e-6)
    h.y_mu.copy_(Y.mean(0)); h.y_sd.copy_(Y.std(0) + 1e-6)
    opt = torch.optim.Adam(h.parameters(), lr=lr, weight_decay=wd)
    n = len(Z); g = torch.Generator().manual_seed(seed)
    for it in range(steps):
        i = torch.randint(0, n, (min(bs, n),), generator=g)
        loss = ((h(Z[i]) - Y[i]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    h.eval()
    return h


@torch.no_grad()
def head_np(h, Z):
    return h(torch.as_tensor(Z, dtype=torch.float32, device="cuda")).cpu().numpy()


def r2(y, p):
    y = y.reshape(len(y), -1); p = p.reshape(len(p), -1)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
