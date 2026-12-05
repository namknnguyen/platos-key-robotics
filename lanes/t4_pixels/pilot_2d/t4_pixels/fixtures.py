"""Shared, canonical pilot scene states and matched per-body IK poses."""
import hashlib
import json
import zlib

import numpy as np

from robokey.env import calibration_set
from t4_pixels.camera import CAMERAS, PixelRobot


def make_fixtures(seed=40, count=3):
    if seed != 40:
        raise ValueError("This plumbing check is pilot-only: use seed 40")
    states = calibration_set(count, seed=seed)
    ids = [hashlib.sha256(json.dumps({k: v[i].tolist() for k, v in states.items()},
                                    sort_keys=True).encode()).hexdigest()[:16] for i in range(count)]
    fleet = {}
    for name in CAMERAS:
        robot = PixelRobot(name)
        rng = np.random.default_rng(seed * 1000 + zlib.crc32(name.encode()) % 997)
        q, ok = robot.ik(states["ee"], rng)
        fleet[name] = {"robot": robot, "q": q, "ik_ok": ok,
                       "ee_achieved": robot.fk(q),
                       "ik_error": np.linalg.norm(robot.fk(q) - states["ee"], axis=1)}
    return states, ids, fleet
