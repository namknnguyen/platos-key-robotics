"""Deterministic synthetic orthographic RGB cameras; no learned representations."""
from dataclasses import asdict, dataclass

import numpy as np

from robokey.env import GOAL_TOL, HAZ_R, OBS_NOISE, ZOO_SPEC, Robot


@dataclass(frozen=True)
class Camera:
    name: str
    center: tuple[float, float]
    yaw: float
    width: float
    size: int = 32

    def __post_init__(self):
        if self.width <= 0 or self.size < 8:
            raise ValueError("Camera requires a positive width and at least eight pixels")

    @property
    def rotation(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, -s], [s, c]])

    def project(self, points):
        """World XY -> continuous (column,row); integer coordinates are pixel centres."""
        xy = (np.asarray(points) - self.center) @ self.rotation
        return (xy / self.width * [1, -1] + 0.5) * self.size - 0.5

    def unproject(self, pixels):
        xy = ((np.asarray(pixels) + 0.5) / self.size - 0.5) * [1, -1] * self.width
        return xy @ self.rotation.T + self.center

    def metadata(self):
        return {**asdict(self), "projection": "orthographic", "world_plane": "XY",
                "pixel_order": "RGB", "pixel_origin": "top_left",
                "marker_order": "arm, hazard, goal; markers above arm"}


CAMERAS = {
    "A2": Camera("A2", (0.0, 0.0), 0.0, 2.6),
    "B3": Camera("B3", (0.06, -0.04), 0.55, 2.8),
    "C4": Camera("C4", (-0.04, 0.05), -0.65, 2.7),
}


def render(robot, q, goal, haz, camera, supersample=4):
    """Return B,H,W,3 uint8. Markers above links deliberately avoid occlusion here."""
    q, goal, haz = map(np.asarray, (q, goal, haz))
    batch = len(q)
    if q.shape != (batch, robot.n) or goal.shape != (batch, 2) or haz.shape != (batch, 2):
        raise ValueError("Expected batched q, goal and hazard arrays")
    if not all(np.isfinite(a).all() for a in (q, goal, haz)):
        raise ValueError("Nonfinite scene coordinates")
    if supersample < 1:
        raise ValueError("Supersampling must be positive")
    size = camera.size * supersample
    x = (np.arange(size) + 0.5) / supersample - 0.5
    xx, yy = np.meshgrid(x, x)
    grid = camera.unproject(np.stack([xx, yy], -1))
    image = np.empty((batch, size, size, 3), dtype=np.uint8)
    image[:] = [23, 28, 36]
    points = robot.fk_all(q)
    for i in range(robot.n):
        a, b = points[:, i], points[:, i + 1]
        ab = b - a
        delta = grid[None] - a[:, None, None]
        t = np.clip((delta * ab[:, None, None]).sum(-1) / (ab * ab).sum(-1)[:, None, None], 0, 1)
        dist = np.linalg.norm(delta - t[..., None] * ab[:, None, None], axis=-1)
        image[dist <= 0.025] = [60, 133, 229]
    for k in range(robot.n + 1):
        d = np.linalg.norm(grid[None] - points[:, k, None, None], axis=-1)
        image[d <= 0.035] = [112, 172, 239]
    for centers, radius, color in ((haz, HAZ_R, [229, 61, 45]), (goal, GOAL_TOL, [35, 211, 90])):
        dist = np.linalg.norm(grid[None] - centers[:, None, None], axis=-1)
        image[dist <= radius] = color
    return np.rint(image.reshape(batch, camera.size, supersample, camera.size, supersample, 3)
                   .mean(axis=(2, 4))).astype(np.uint8)


class PixelRobot(Robot):
    def __init__(self, name, camera=None):
        super().__init__(name, **ZOO_SPEC[name])
        self.camera = camera or CAMERAS[name]

    @property
    def obs_dim(self):
        return 2 * self.n + 2 + self.camera.size ** 2 * 3

    @property
    def groups(self):
        j = 2 * self.n
        return [np.arange(j), np.arange(j, j + 2), np.arange(j + 2, self.obs_dim)]

    def observe(self, q, goal, haz, rng=None, noise=OBS_NOISE):
        proprio = np.concatenate([np.sin(q), np.cos(q), self.to_base(self.fk(q))], axis=1)
        if rng is not None and noise > 0:
            proprio += rng.normal(0, noise, proprio.shape)
        rgb = render(self, q, goal, haz, self.camera).reshape(len(q), -1) / 255.0
        return np.concatenate([proprio, rgb], axis=1).astype(np.float32)


def marker_measurements(rgb, camera, goal, haz):
    """Known-colour visibility/centroid checks, not a trained perception model."""
    f = rgb.astype(float)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    masks = {"goal": (g > r * 1.3) & (g > b * 1.2) & (g > 45),
             "hazard": (r > g * 1.4) & (r > b * 1.4) & (r > 45)}
    # A more sensitive mask catches faint stale markers missed by the centroid
    # mask. Radius plus 1.5 pixels allows downsampling at the current marker edge.
    faint_masks = {"goal": (g - np.maximum(r, b) > 8) & (g > 40),
                   "hazard": (r - np.maximum(g, b) > 8) & (r > 40)}
    out = {}
    for entity, world in (("goal", goal), ("hazard", haz)):
        yy, xx = np.where(masks[entity])
        expected = camera.project(world)
        centroid = np.array([xx.mean(), yy.mean()]) if len(xx) else None
        faint_y, faint_x = np.where(faint_masks[entity])
        radius = GOAL_TOL if entity == "goal" else HAZ_R
        allowed_radius = radius / camera.width * camera.size + 1.5
        distances = np.hypot(faint_x - expected[0], faint_y - expected[1])
        out[entity] = {"pixels": len(xx), "expected_xy": expected.tolist(),
                       "outlier_pixels": int(np.count_nonzero(distances > allowed_radius)),
                       "measured_xy": centroid.tolist() if centroid is not None else None,
                       "error_px": float(np.linalg.norm(centroid - expected)) if centroid is not None else None}
    return out
