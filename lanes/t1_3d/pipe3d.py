"""Pipeline pieces for 3-D arms (lane t1_3d). Copies of robokey/pipeline.py's build_robot / flat_states / anchors,
pointed at env3d + wm3d. Heads, r2 and keys are imported unchanged from the core.

Changes vs the core (all because the world is 3-D):
  * world state = goal(3) + hazard(3) + EE(3) = 9 numbers (2-D: 6), so the keyed world latent is zw=12 (2-D: 8)
    and the per-stream EE latent has 3 dims (streams=3; 2-D: 2).
"""
from __future__ import annotations

import os
import zlib

import numpy as np
import torch

import env3d as E
from robokey.pipeline import Head, head_np, r2, train_head  # noqa: F401  (unchanged core)
from wm3d import eval_world_model, train_world_model

CALIB_TRAIN_SEED = 777  # same convention as the core: whitening set, distinct from key-fit (333) and test (444)
DEFAULTS = dict(zdim=32, iso=1.0, n_traj=1000, T=40, steps=3000, split=True, zw=12, balanced=True, calib_white=True, streams=3)


def build_robot(name, seed, zdim=32, iso=1.0, n_traj=1000, T=40, steps=3000, cache_dir=None, log=None,
                split=True, zw=12, balanced=True, calib_white=True, streams=3):
    """Train (or load) arm `name`'s world model from reward-free play data."""
    path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"{name}_s{seed}_z{zdim}_iso{iso}_n{n_traj}_st{steps}_split{int(split)}_zw{zw}"
                                       f"_bal{int(balanced)}_cw{int(calib_white)}_str{streams}.pt")
    robot = E.make_arm(name)
    rng = np.random.default_rng(1000 * seed + zlib.crc32(name.encode()) % 997)
    data = play_data = E.play_data(robot, n_traj, T, rng)
    test = E.play_data(robot, 200, T, np.random.default_rng(10_000 + 1000 * seed + zlib.crc32(name.encode()) % 997))
    calib_obs = None
    if calib_white:
        calib_obs = E.anchor_obs(robot, E.calibration_set(2048, seed=CALIB_TRAIN_SEED), np.random.default_rng(seed + 99))[0]
    if path and os.path.exists(path):
        blob = torch.load(path, weights_only=False)
        model, info = blob["model"], blob["info"]
    else:
        model, info = train_world_model(data, robot.n, zdim=zdim, iso=iso, steps=steps, seed=seed, log=log,
                                        split=(2 * robot.n if split else None), zw=zw,
                                        groups=(robot.groups if balanced else None), calib_obs=calib_obs,
                                        streams=streams, ee_dim=3)
        if path:
            torch.save({"model": model, "info": info}, path)
    info = dict(info, **eval_world_model(model, test), play_ik_ok=float(play_data["ik_ok"].mean()))
    return dict(name=name, robot=robot, model=model, data=data, test=test, info=info, seed=seed)


def flat_states(data):
    """All states of a play dataset with their world-state labels."""
    obs = data["obs"].reshape(-1, data["obs"].shape[-1])
    T1 = data["obs"].shape[1]
    ee = data["ee"].reshape(-1, 3)
    goal = np.repeat(data["goal"], T1, 0); haz = np.repeat(data["haz"], T1, 0)
    v, clr, succ = E.labels(ee, goal, haz)
    world = np.concatenate([goal, haz, ee], 1).astype(np.float32)
    return dict(obs=obs, ee=ee, goal=goal, haz=haz, v=v, clr=clr, succ=succ, world=world)


def anchors(R, calib, seed, world_only=False):
    o, ok, q = E.anchor_obs(R["robot"], calib, np.random.default_rng(seed))
    Z = R["model"].encode_np(o)
    return (Z[:, :R["model"].zw] if world_only else Z), ok
