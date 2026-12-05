"""Install T4 scenario wrappers into a prepared checkout of the pinned starter."""

import argparse
import os
import shutil
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
REPO = LANE.parents[1]


def prepare(starter, core):
    manifest = starter / "antioch.yaml"
    if not manifest.is_file() or not (core / "env.py").is_file():
        raise ValueError("Provide an initialized Antioch starter and the reference robokey directory")
    config = yaml.safe_load(manifest.read_text())
    sources = [
        (starter / "sim", "sim", []),
        (core, "robokey", ["__pycache__/**"]),
        (
            LANE, "lanes/t4_pixels",
            ["runs/**", "pilot_2d/**", "pixels3d/**", "replays/**", "**/__pycache__/**"],
        ),
        (LANE / "pilot_2d/t4_pixels", "t4_pixels", ["runs/**", "tests/**", "__pycache__/**"]),
        (LANE / "pixels3d", "lanes/t4_pixels3d", ["runs/**", "__pycache__/**"]),
        (
            LANE / "replays/b3_hazard", "t4_hazard_replay",
            ["*.gif", "*.mp4", "*.png", "*.csv", "*.usda", "scenario.json", "measurements.json"],
        ),
    ]
    mapped = []
    for local, target, exclude in sources:
        entry = {"source": os.path.relpath(local, starter), "target": "/workspace/project/" + target}
        if exclude:
            entry["exclude"] = exclude
        mapped.append(entry)
    targets = {entry["target"] for entry in mapped}
    synced = config["services"]["sim"].get("sync", [])
    config["services"]["sim"]["sync"] = [
        entry for entry in synced if entry["target"] not in targets
    ] + mapped
    wrappers = {path.name: path for path in sorted((HERE / "scenarios").glob("*.py"))}
    wrappers["t4_confirm.py"] = LANE / "scenario.py"
    (starter / "sim").mkdir(exist_ok=True)
    for name, path in wrappers.items():
        shutil.copyfile(path, starter / "sim" / name)
    config["scenario_paths"] = list(dict.fromkeys([
        *config.get("scenario_paths", []), *(f"sim/{name}" for name in wrappers),
    ]))
    manifest.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Installed {len(wrappers)} T4 scenario wrappers and mapped the reference core")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("starter", type=Path)
    parser.add_argument("--core", type=Path, default=REPO / "robokey")
    args = parser.parse_args()
    prepare(args.starter.resolve(), args.core.resolve())
