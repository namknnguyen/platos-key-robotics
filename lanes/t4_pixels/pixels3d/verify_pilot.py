"""Recompute the exploratory 3D transfer scores from the Antioch evidence."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

METHODS = ("procrustes", "random_rot", "shuffled", "own")
ARMS = ("UR5e", "Panda", "SO101")


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()


def verify(folder):
    record = json.loads((folder / "scenario.json").read_text())
    archive = folder / "pilot_evidence.zip"
    assert record["outcome"] == "passed"
    assert (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        == record["artifacts"][archive.name]["sha256"]
    )
    with zipfile.ZipFile(archive) as z:
        contents = {n: z.read(n) for n in z.namelist()}
    config = json.loads(contents["config.json"])["config"]
    assert config["scenario_run_id"] == record["scenario_run_id"] and config[
        "seeds"
    ] == [40]
    assert config["synthetic"] and config["phase"] == "pilot"
    weights = json.loads(contents["weights.json"])
    for row in weights:
        name = row["robot"]
        file = folder / f"{name}_s40.pt"
        assert hashlib.sha256(file.read_bytes()).hexdigest() == row["sha256"]
        assert row["sha256"] == record["artifacts"][file.name]["sha256"]
        assert row["cnn_weight_delta"] > 0
    summary = json.loads(contents["summary.json"])
    assert summary["phase"] == "pilot" and summary["synthetic"]

    def table(name):
        return list(csv.DictReader(io.StringIO(contents[f"csv/{name}.csv"].decode())))

    def close(a, b):
        np.testing.assert_allclose(float(a), float(b), rtol=2e-5, atol=1e-6)

    with np.load(io.BytesIO(contents["predictions.npz"]), allow_pickle=False) as raw:
        for split in ("fit", "check"):
            common = np.logical_and.reduce(
                [raw[f"{split}_valid_{arm}"] for arm in ARMS]
            )
            np.testing.assert_array_equal(
                np.flatnonzero(common), raw[f"{split}_indices"]
            )
            assert int(common.sum()) == summary["coverage"][split]
        truth = raw["check_truth"]
        assert truth.shape[1] == 9
        swaps = table("swaps")
        assert len(swaps) == 21
        pair_scores = {}
        for r in swaps:
            a, b, mth = (r[k] for k in ("input_robot", "probe_owner", "method"))
            prediction = raw[f"swap_{a}_{b}_{mth}"]
            close(r["r2"], r2(truth, prediction))
            pair_scores[a, b, mth] = float(r["r2"])
        assert summary["pair_wins"] == sum(
            pair_scores[a, b, "procrustes"]
            > max(pair_scores[a, b, "random_rot"], pair_scores[a, b, "shuffled"])
            for a in ARMS
            for b in ARMS
            if a != b
        )
        gates = table("gates")
        assert len(gates) == 3
        accepted = []
        for r in gates:
            pred = raw[f"gate_{r['robot']}"]
            med = np.median(
                np.linalg.norm((pred - truth).reshape(-1, 3, 3), axis=2), axis=0
            )
            for i, n in enumerate(("goal", "hazard", "ee")):
                close(r[f"{n}_median_m"], med[i])
            ok = bool(med.max() <= config["gate_metres"])
            assert (r["accepted"] == "True") == ok
            if r["kind"] == "target":
                assert ok == summary["deploy"]
            elif ok:
                accepted.append(r["robot"])
        assert (not accepted) == summary["fallback"]
        assert summary["members"] == (accepted or list(ARMS[:2]))
        truth_task = raw["task_truth"]
        n, frames = config["eval_episodes"], config["frames"]
        assert truth_task.shape == (n * frames, 2)
        losses = {}
        tasks = {}
        for row in table("task_scores"):
            mth = row["method"]
            pred = raw[f"task_{mth}"]
            scores = np.array([r2(truth_task[:, i], pred[:, i]) for i in range(2)])
            close(row["value_r2"], scores[0])
            close(row["clearance_r2"], scores[1])
            tasks[mth] = scores
            losses[mth] = ((truth_task - pred) ** 2).reshape(n, frames, 2).mean(1)
        assert set(tasks) == set(METHODS)
        assert summary["useful"] == bool(
            (
                tasks["procrustes"]
                > np.maximum(0, np.maximum(tasks["random_rot"], tasks["shuffled"]))
            ).all()
        )
        ids = {(mth, ep) for ep in range(n) for mth in METHODS}
        for r in table("episodes"):
            mth, ep = r["method"], int(r["episode"])
            ids.remove((mth, ep))
            close(r["value_mse"], losses[mth][ep, 0])
            close(r["clearance_mse"], losses[mth][ep, 1])
        assert not ids
    evidence = folder / "evidence"
    evidence.mkdir(exist_ok=True)
    for name, data in contents.items():
        path = evidence / name
        if path.resolve().parent not in (
            evidence.resolve(),
            (evidence / "csv").resolve(),
        ):
            raise ValueError(f"Unexpected archive member {name}")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
