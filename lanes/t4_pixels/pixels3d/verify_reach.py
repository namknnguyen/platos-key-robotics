"""Verify the native Isaac recording and export the measured Alloy chart rows."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

FILES = (
    "trajectory.csv",
    "isaac_rgb.npz",
    "so101-reach.gif",
    "so101-reach.png",
    "measurements.json",
)


def verify(folder):
    record = json.loads((folder / "scenario.json").read_text())
    if record["outcome"] != "passed":
        raise ValueError(f"Expected a passed scenario, got {record['outcome']}")
    for filename in FILES:
        if (
            hashlib.sha256((folder / filename).read_bytes()).hexdigest()
            != record["artifacts"][filename]["sha256"]
        ):
            raise ValueError(f"Artifact fingerprint changed: {filename}")
    meta = json.loads((folder / "measurements.json").read_text())
    if meta["scenario_run_id"] != record["scenario_run_id"]:
        raise ValueError("Mismatched scenario run IDs")
    with (folder / "trajectory.csv").open() as file:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]
    xyz = np.array([[r[f"gripper_{axis}_m"] for axis in "xyz"] for r in rows])
    with np.load(folder / "isaac_rgb.npz", allow_pickle=False) as raw:
        rgb = raw["rgb"]
        goal = raw["goal"]
        hazard = raw["hazard"]
        radius = float(raw["radius_m"])
        timestamps = raw["sim_seconds"]
    nframes = meta["camera_frames"]
    if (
        rgb.shape != (nframes, 384, 512, 3)
        or rgb.dtype != np.uint8
        or len(rows) != nframes
    ):
        raise ValueError("Invalid or incomplete RGB evidence")
    if float(np.abs(rgb[-1].astype(float) - rgb[0]).mean()) <= 0.1:
        raise ValueError("First and last images too similar")
    with Image.open(folder / "so101-reach.gif") as animation:
        if animation.n_frames != nframes:
            raise ValueError("GIF frame count differs from the recorded trajectory")
    np.testing.assert_allclose(timestamps, [r["sim_seconds"] for r in rows])
    clearance = np.linalg.norm(xyz - hazard, axis=1) - radius
    distance = np.linalg.norm(xyz - goal, axis=1)
    np.testing.assert_allclose(clearance, [r["clearance_m"] for r in rows], atol=1e-7)
    np.testing.assert_allclose(
        distance, [r["goal_distance_m"] for r in rows], atol=1e-7
    )
    np.testing.assert_allclose(clearance.min(), meta["minimum_clearance_m"], atol=1e-7)
    np.testing.assert_allclose(distance[-1], meta["final_goal_distance_m"], atol=1e-7)
    if clearance.min() <= 0 or distance[-1] >= meta["goal_tolerance_m"]:
        raise ValueError("Recorded gripper failed the scripted reach criterion")
    chart = [
        dict(
            seconds=round(t, 4),
            clearance_mm=round(c * 1000, 2),
            goal_distance_mm=round(d * 1000, 2),
        )
        for t, c, d in zip(timestamps, clearance, distance)
    ]
    (folder / "alloy_trajectory.json").write_text(json.dumps(chart, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
