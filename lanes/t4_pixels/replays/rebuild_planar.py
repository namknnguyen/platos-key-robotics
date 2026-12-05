"""Populate the T4 replay from verified Antioch predictions and regenerated play."""

import base64
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

from lanes.t4_pixels.camera import CAMERAS, PixelRobot
from robokey.env import GOAL_TOL, HAZ_R, labels, play_data

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
CONFIRM = LANE / "runs"
PILOT_SHA = "0a0018f106fb88b661b5ae065e1e4810d4ac09fa3b25f28f29e81fcca15362f3"
FRAMES = 17
POSE_BATCH = 16
TOLERANCE = 2e-5


class Recorder(PixelRobot):
    def __init__(self, name):
        super().__init__(name)
        self.joints = []

    def observe(self, q, goal, haz, rng=None):
        self.joints.append(q.copy())
        return super().observe(q, goal, haz, rng)


def replay_case(archive, seed, name, stage):
    robot = Recorder(name)
    play_seed = seed * 1000 + zlib.crc32(name.encode()) % 997 + 20000
    data = play_data(robot, POSE_BATCH, FRAMES - 1, np.random.default_rng(play_seed))
    cost, clearance, _ = labels(
        data["ee"].reshape(-1, 2),
        np.repeat(data["goal"], FRAMES, axis=0),
        np.repeat(data["haz"], FRAMES, axis=0),
    )
    saved = archive[f"task_{name}_truth"].reshape(-1, FRAMES, 2)
    predictions = archive[f"task_{name}_procrustes"].reshape(-1, FRAMES, 2)
    reconstructed = np.column_stack((cost, clearance)).reshape(POSE_BATCH, FRAMES, 2)
    errors = np.abs(reconstructed - saved[:POSE_BATCH]).max(axis=(1, 2))
    # IK can choose a different joint solution across platforms. Include the earliest
    # episode whose reconstructed task labels match the archived labels at every step.
    matches = np.flatnonzero(errors <= TOLERANCE)
    if len(matches) == 0:
        raise ValueError(f"No episode reproduced for {name}, seed {seed}")
    episode = int(matches[0])
    q = np.stack(robot.joints)[:, episode]
    vertices = robot.fk_all(q)
    np.testing.assert_allclose(vertices[:, -1], data["ee"][episode], atol=1e-6)
    images = np.rint(data["obs"][episode, :, -3072:] * 255).astype(np.uint8)
    return {
        "arm": name,
        "seed": seed,
        "stage": stage,
        "episode": episode,
        "goal": data["goal"][episode].tolist(),
        "hazard": data["haz"][episode].tolist(),
        "links": vertices.tolist(),
        "rgb": [base64.b64encode(image.tobytes()).decode("ascii") for image in images],
        "actual": saved[episode].astype(float).tolist(),
        "borrowed": predictions[episode].astype(float).tolist(),
        "label_error": float(errors[episode]),
    }


def main():
    pilot = LANE / "pilot_2d/runs/antioch_6373f8a9bfc14510a333d0f94f63b9ba/predictions.npz"
    if hashlib.sha256(pilot.read_bytes()).hexdigest() != PILOT_SHA:
        raise ValueError("Pilot archive fingerprint differs from the verified hazard replay")
    with np.load(pilot, allow_pickle=False) as archive:
        first = replay_case(archive, 40, "B3", "pilot")
    if first["episode"] != 0:
        raise ValueError("The pilot hazard episode could not be reconstructed")
    cases = [first]
    for seed in (41, 42):
        path = CONFIRM / f"seed{seed}"
        config = json.loads((path / "config.json").read_text())["config"]
        camera = CONFIRM.parents[0] / "camera.py"
        if hashlib.sha256(camera.read_bytes()).hexdigest() != config["source_sha256"]["camera.py"]:
            raise ValueError(f"The original camera source has changed for seed {seed}")
        with np.load(path / "predictions.npz", allow_pickle=False) as archive:
            cases.extend(replay_case(archive, seed, name, "confirmation") for name in CAMERAS)

    payload = {"cases": cases, "goal_radius": GOAL_TOL, "hazard_radius": HAZ_R}
    viewer = HERE / "source/planar.fragment.html"
    template = viewer.read_text()
    opening = '<script id="t4-planar-data" type="application/json">'
    left, rest = template.split(opening, 1)
    _, right = rest.split("</script>", 1)
    viewer.write_text(left + opening + json.dumps(payload, separators=(",", ":")) + "</script>" + right)
    print([(case["seed"], case["arm"], case["episode"], case["label_error"]) for case in cases])


if __name__ == "__main__":
    main()
