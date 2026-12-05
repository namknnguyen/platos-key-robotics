"""Verify a downloaded pilot against Antioch's recorded hashes, then extract its CSVs."""
import argparse
import csv
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(download, record, destination, core):
    def check(condition, message):
        if not condition:
            raise ValueError(message)

    run_id = record["scenario_run_id"]
    check(record["outcome"] == "passed", "Antioch did not record a pass")
    bodies = ("A2", "B3", "C4")
    archive = download / "pilot_evidence.zip"
    checkpoints = [download / f"{name}_pilot40.pt" for name in bodies]
    for path in [archive, *checkpoints]:
        check(digest(path) == record["artifacts"][path.name]["sha256"], f"Hash mismatch for {path.name}")
    with zipfile.ZipFile(archive) as bundle:
        expected = {"config.json", "events.csv", "summary.json"}
        expected.update(f"csv/{body}_{kind}.csv" for body in bodies
                        for kind in ("calibration", "training", "heldout"))
        check(set(bundle.namelist()) == expected and len(bundle.namelist()) == len(expected),
              "Unexpected pilot archive layout")
        config = json.loads(bundle.read("config.json"))["config"]
        check(config["scenario_run_id"] == run_id and config["seed"] == 40, "Wrong run or seed")
        pilot = Path(__file__).resolve().parents[1]
        for name, fingerprint in config["source_hashes"].items():
            source = (core if name in {"wm.py", "env.py"} else pilot / "t4_pixels") / name
            check(digest(source) == fingerprint, f"Source differs from run for {name}")
        def rows(body, kind):
            data = bundle.read(f"csv/{body}_{kind}.csv").decode()
            return list(csv.DictReader(io.StringIO(data)))
        summaries = {s["robot"]: s for s in json.loads(bundle.read("summary.json"))}
        check(set(summaries) == set(bodies), "Incomplete fleet")
        for body, checkpoint in zip(bodies, checkpoints):
            summary = summaries[body]
            check(digest(checkpoint) == summary["checkpoint_sha256"], f"Wrong {body} checkpoint")
            heldout = rows(body, "heldout")
            check([int(row["episode"]) for row in heldout] == list(range(config["test_episodes"])),
                  f"Incomplete {body} holdout")
            history = rows(body, "training")
            check(int(history[-1]["step"]) == config["steps"] and float(history[0]["cnn_weight_delta"]) > 0,
                  f"Incomplete {body} training")
            anchors = rows(body, "calibration")
            check(len(anchors) == config["calibration_count"] and
                  sum(row["valid"] == "True" for row in anchors) == summary["calibration_ok"],
                  f"Invalid {body} calibration counts")
            for key in heldout[0]:
                if "_mse_" in key:
                    np.testing.assert_allclose(summary[key], np.mean([float(row[key]) for row in heldout]), atol=1e-9)
            for entity in ("goal", "hazard"):
                def positions(prefix):
                    return np.array([[float(row[f"{prefix}{entity}_{axis}"]) for axis in "xy"] for row in heldout])
                truth, pred = positions(""), positions("probe_")
                r2 = 1 - np.square(pred-truth).sum() / np.square(truth - truth.mean(0)).sum()
                np.testing.assert_allclose(r2, summary[f"probe_{entity}_r2"], atol=1e-9)
        destination.mkdir(parents=True, exist_ok=True)
        for name in sorted(expected):
            path = destination / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(bundle.read(name))
    for path in checkpoints:
        shutil.copyfile(path, destination / path.name)
    (destination / "scenario.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Verified {run_id}: {len(bodies)} checkpoints, {len(bodies)*config['test_episodes']} held-out episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("download", type=Path)
    parser.add_argument("record", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--core", type=Path, required=True)
    args = parser.parse_args()
    verify(args.download, json.loads(args.record.read_text()), args.destination, args.core)
