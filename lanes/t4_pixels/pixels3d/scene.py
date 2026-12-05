"""Synthetic RGB projections of articulated 3D link geometry."""

from dataclasses import dataclass

import numpy as np

from .t1_env import BOX_HI, BOX_LO, FLEET_SPEC, HAZ_R, OBS_NOISE, Arm3D

HEIGHT = 0.25
SIZE = 32
SAMPLES = 2
COLORS = {"goal": [35, 211, 90], "hazard": [229, 61, 45]}


@dataclass(frozen=True)
class Camera:
    yaw: float
    elevation: float
    width: float

    def project(self, points):
        direction = np.array([np.cos(self.yaw), np.sin(self.yaw), 0])
        right = np.array([-direction[1], direction[0], 0])
        up = -np.sin(self.elevation) * direction + np.array(
            [0, 0, np.cos(self.elevation)]
        )
        centered = points - [0, 0, HEIGHT]
        return (
            np.stack((centered @ right, -(centered @ up)), axis=-1) / self.width + 0.5
        )


CAMERAS = {
    "UR5e": Camera(-0.6, 0.70, 1.10),
    "Panda": Camera(0.25, 0.91, 1.16),
    "SO101": Camera(1.02, 0.77, 1.12),
}
pixel_axis = (np.arange(SIZE * SAMPLES, dtype=np.float32) + 0.5) / (SIZE * SAMPLES)
GRID = np.stack(np.meshgrid(pixel_axis, pixel_axis), axis=-1)


def render(robot, q, goal, hazard):
    camera = robot.camera
    ee, origins, _ = robot._fk_local(q)
    chain = np.concatenate((np.zeros((len(q), 1, 3)), origins, ee[:, None]), axis=1)
    points = camera.project(chain @ robot.R_wb.T + robot.base).astype(np.float32)
    images = np.empty((len(q), len(pixel_axis), len(pixel_axis), 3), dtype=np.uint8)
    images[:] = [23, 28, 36]
    for a, b in zip(points.swapaxes(0, 1), points.swapaxes(0, 1)[1:]):
        segment = b - a
        delta = GRID - a[:, None, None]
        along = (delta * segment[:, None, None]).sum(-1)
        fraction = np.clip(
            along / np.maximum((segment**2).sum(-1), 1e-8)[:, None, None], 0, 1
        )
        error = delta - fraction[..., None] * segment[:, None, None]
        images[(error**2).sum(-1) <= (0.010 / camera.width) ** 2] = [60, 133, 229]
    for name, center, radius in (("hazard", hazard, 0.058), ("goal", goal, 0.024)):
        delta = GRID - camera.project(center).astype(np.float32)[:, None, None]
        images[(delta**2).sum(-1) <= (radius / camera.width) ** 2] = COLORS[name]
    # Draw markers over the links, matching the controlled visibility of planar T4.
    return np.rint(
        images.reshape(len(q), SIZE, SAMPLES, SIZE, SAMPLES, 3).mean((2, 4))
    ).astype(np.uint8)


class PixelArm(Arm3D):
    def __init__(self, name):
        super().__init__(name, **{**FLEET_SPEC[name], "modality": "cart"})
        self.camera = CAMERAS[name]

    @property
    def obs_dim(self):
        return 2 * self.n + 3 + SIZE * SIZE * 3

    def ik(self, target, rng, iters=110, restarts=5, tol=0.003):
        return super().ik(target, rng, iters=iters, restarts=restarts, tol=tol)

    def observe(self, q, goal, haz, rng=None, noise=OBS_NOISE):
        ee = self.to_base(self.fk(q))
        proprio = np.column_stack((np.sin(q), np.cos(q), ee))
        if rng is not None and noise:
            proprio += rng.normal(0, noise, proprio.shape)
        rgb = render(self, q, goal, haz)
        return np.column_stack((proprio, rgb.reshape(len(q), -1) / 255)).astype(
            np.float32
        )


def scenes(n, seed):
    rng = np.random.default_rng(seed)
    goal = rng.uniform(BOX_LO, BOX_HI, (n, 3))
    haz = rng.uniform(BOX_LO, BOX_HI, (n, 3))
    goal[:, 2] = haz[:, 2] = HEIGHT
    bad = np.linalg.norm(goal - haz, axis=1) < HAZ_R + 0.05
    while bad.any():
        haz[bad, :2] = rng.uniform(BOX_LO[:2], BOX_HI[:2], (bad.sum(), 2))
        bad = np.linalg.norm(goal - haz, axis=1) < HAZ_R + 0.05
    lo, hi = BOX_LO.copy(), BOX_HI.copy()
    lo[2], hi[2] = 0.19, 0.36
    ee = rng.uniform(lo, hi, (n, 3))
    bad = np.linalg.norm(ee - haz, axis=1) < HAZ_R
    while bad.any():
        ee[bad] = rng.uniform(lo, hi, (bad.sum(), 3))
        bad = np.linalg.norm(ee - haz, axis=1) < HAZ_R
    return dict(goal=goal, haz=haz, ee=ee)


def play_data(robot, count, frames, seed):
    rng = np.random.default_rng(seed + 1)
    posed = scenes(count, seed)
    goal, haz = posed["goal"], posed["haz"]
    q, ok = robot.ik(posed["ee"], rng)
    obs = np.empty((count, frames, robot.obs_dim), np.float32)
    act = np.empty((count, frames - 1, robot.n), np.float32)
    ee = np.empty((count, frames, 3), np.float32)
    a = rng.uniform(-1, 1, (count, robot.n))
    for t in range(frames):
        for start in range(0, count, 16):
            batch = slice(start, start + 16)
            obs[batch, t] = robot.observe(q[batch], goal[batch], haz[batch], rng)
        ee[:, t] = robot.fk(q)
        if t < frames - 1:
            a = np.clip(0.7 * a + 0.6 * rng.uniform(-1, 1, a.shape), -1, 1)
            act[:, t] = a
            q = robot.step(q, a)
    return dict(obs=obs, act=act, ee=ee, goal=goal, haz=haz, ik_ok=ok)
