"""Verify a registered run against its hashes and recompute scores from scene and episode predictions."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np

ROBOTS = ("A2", "B3", "C4")
METHODS = ("procrustes", "random_rot", "shuffled")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b):
    np.testing.assert_allclose(float(a), float(b), rtol=2e-5, atol=1e-6)


def r2(truth, prediction):
    return (
        1 - np.square(prediction - truth).sum() / np.square(truth - truth.mean(0)).sum()
    )


def verify(record, path, out, core, weights=None):
    require(record["outcome"] == "passed", "Scenario did not pass")
    require(
        hashlib.sha256(path.read_bytes()).hexdigest()
        == record["artifacts"]["transfer_evidence.zip"]["sha256"],
        "Archive hash mismatch",
    )
    files = {
        "events.csv",
        "config.json",
        "summary.json",
        "predictions.npz",
        "PREREG.md",
        "training_summary.json",
    }
    files.update(
        "csv/" + n + ".csv"
        for n in ("swaps", "gates", "gate_agreement", "task_scores", "episodes")
    )
    files.update(
        f"csv/{body}_{kind}.csv"
        for body in ROBOTS
        for kind in ("training", "heldout", "calibration")
    )
    with zipfile.ZipFile(path) as archive:
        require(
            sorted(archive.namelist()) == sorted(files),
            "Incomplete or unexpected archive",
        )
        payload = {name: archive.read(name) for name in files}

    def read(name):
        return list(csv.DictReader(io.StringIO(payload[f"csv/{name}.csv"].decode())))

    config = json.loads(payload["config.json"])["config"]
    summary = json.loads(payload["summary.json"])
    require(config["scenario_run_id"] == record["scenario_run_id"], "Run ID mismatch")
    seed = summary["seed"]
    require(
        seed in (41, 42)
        and config["seeds"] == [seed]
        and record["params"] == {"seed": seed},
        "Run/seed mismatch",
    )
    require(
        config["prereg_commit"] == "ff78beba98b5c2aa039d80453c51bce6d7ed7ef1",
        "Wrong registration",
    )
    require(
        hashlib.sha256(payload["PREREG.md"]).hexdigest()
        == "7ded3995904c2c9576a196847ea8db9ac60501426f099fdbec42cbf434d4e9ce",
        "Registration changed",
    )
    here = Path(__file__).resolve().parent
    for name, expected in config["source_sha256"].items():
        source = (
            core
            if name
            in {"pipeline.py", "key.py", "env.py", "wm.py", "keyring.py", "runlog.py"}
            else here
        ) / name
        require(
            hashlib.sha256(source.read_bytes()).hexdigest() == expected,
            f"Source mismatch: {name}",
        )
    models = json.loads(payload["training_summary.json"])
    require({m["robot"] for m in models} == set(ROBOTS), "Missing trained body")
    for model in models:
        name = model["robot"]
        weight = f"{name}_s{seed}.pt"
        require(
            model["checkpoint_sha256"] == record["artifacts"][weight]["sha256"],
            f"Wrong {name} weights",
        )
        if weights is not None:
            digest = hashlib.sha256((weights / weight).read_bytes()).hexdigest()
            require(
                digest == model["checkpoint_sha256"],
                f"Downloaded checkpoint mismatch: {name}",
            )
        require(
            model["first_cnn_weight_change"] > 0 and model["episodes"] == 32,
            "Training sanity check failed",
        )
        history = read(f"{name}_training")
        require(
            int(history[-1]["step"]) == 500 and len(read(f"{name}_heldout")) == 32,
            "Wrong training budget",
        )
    with np.load(io.BytesIO(payload["predictions.npz"]), allow_pickle=False) as raw:
        for group in ("big", "check"):
            common = raw[f"{group}_ik_by_body"].all(axis=0)
            np.testing.assert_array_equal(
                np.flatnonzero(common), raw[f"{group}_valid_indices"]
            )
            close(
                summary["n_fit" if group == "big" else "n_check"],
                common[:512].sum() if group == "big" else common.sum(),
            )
        truth = raw["check_truth"]
        pairs = {}
        swap_rows = read("swaps")
        for row in swap_rows:
            source, owner, method = (
                row[k] for k in ("input_robot", "probe_owner", "method")
            )
            pred = raw[f"swap_{source}_{owner}_{method}"]
            close(row["r2"], r2(truth, pred))
            dist = np.linalg.norm((pred - truth).reshape(-1, 3, 2), axis=2)
            close(row["acc_all3"], (dist < 0.1).all(axis=1).mean())
            for i, entity in enumerate(("goal", "hazard", "ee")):
                sl = slice(2 * i, 2 * i + 2)
                close(row[entity + "_r2"], r2(truth[:, sl], pred[:, sl]))
                close(row[entity + "_mean_error"], dist[:, i].mean())
            pairs.setdefault((source, owner), {})[method] = float(row["r2"])
        wins = 0
        for a, b in itertools.permutations(ROBOTS, 2):
            p = pairs[a, b]
            wins += p["procrustes"] > max(p["shuffled"], p["random_rot"])
        require(
            len(swap_rows) == 21 and all("self" in pairs[r, r] for r in ROBOTS),
            "Incomplete swap coverage",
        )
        close(summary["pair_wins"], wins)
        deploy, members_ok = {}, {}
        gates = read("gates")
        for row in gates:
            label, target, robot = (row[k] for k in ("kind", "target", "robot"))
            pred = raw[f"gate_{label}_{target}_{robot}"]
            medians = np.linalg.norm((pred - truth).reshape(-1, 3, 2), axis=2)
            medians = np.median(medians, axis=0)
            for k, value in zip(("goal", "hazard", "ee"), medians):
                close(row[k], value)
            close(row["worst"], medians.max())
            ok = medians.max() <= 0.10
            require((row["accepted"] == "True") == ok, "Gate decision mismatch")
            if label == "target":
                deploy[target] = ok
            else:
                members_ok[target, robot] = ok
        tasks = read("task_scores")
        episodes = read("episodes")
        mse = {}
        scores = {}
        for row in tasks:
            target, method = row["target"], row["method"]
            truth_task, pred = (
                raw[f"task_{target}_truth"],
                raw[f"task_{target}_{method}"],
            )
            require(
                truth_task.shape == pred.shape == (1088, 2), "Invalid target play set"
            )
            mse[target, method] = (
                ((truth_task - pred) ** 2).reshape(64, 17, 2).mean(axis=1)
            )
            metrics = [r2(truth_task[:, i], pred[:, i]) for i in range(2)]
            close(row["value_r2"], metrics[0])
            close(row["clearance_r2"], metrics[1])
            scores[target, method] = np.array(metrics)
        expected_ids = set(itertools.product(ROBOTS, (*METHODS, "own"), range(64)))
        for row in episodes:
            target, method, idx = row["target"], row["method"], int(row["episode"])
            expected_ids.remove((target, method, idx))
            for i, k in enumerate(("value_mse", "clearance_mse")):
                close(row[k], mse[target, method][idx, i])
        require(not expected_ids, "Missing holdout episodes")
        agreement = read("gate_agreement")
        require(
            len(gates) == 9 and len(tasks) == 12 and len(agreement) == 3,
            "Incomplete target coverage",
        )
        useful = {}
        for row in agreement:
            r = row["target"]
            useful[r] = bool(
                (
                    scores[r, "procrustes"]
                    > np.maximum(
                        0, np.maximum(scores[r, "shuffled"], scores[r, "random_rot"])
                    )
                ).all()
            )
            candidates = [n for n in ROBOTS if n != r]
            accepted = [n for n in candidates if members_ok[r, n]]
            require(
                row["members"].split("+") == (accepted or candidates),
                "Incorrect membership selection",
            )
            require((row["fallback"] == "True") == (not accepted), "Fallback mismatch")
            require((row["deploy"] == "True") == deploy[r], "Deployment mismatch")
            require(
                (row["transfer_useful"] == "True") == useful[r],
                "Independent transfer decision mismatch",
            )
            require(
                (row["agree"] == "True") == (useful[r] == deploy[r]),
                "Gate agreement mismatch",
            )
        close(summary["agreements"], sum(useful[r] == deploy[r] for r in ROBOTS))
        close(summary["useful"], sum(useful.values()))
        close(summary["gate_passes"], sum(deploy.values()))
    out.mkdir(parents=True, exist_ok=True)
    for name, data in payload.items():
        dest = out / name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(data)
    fields = (
        "params",
        "scenario_run_id",
        "sdk_version",
        "source_bundle_id",
        "phase",
        "outcome",
        "results",
        "artifacts",
        "started_at",
        "completed_at",
    )
    public_record = {key: record[key] for key in fields}
    (out / "scenario.json").write_text(json.dumps(public_record, indent=2) + "\n")
    print("Verified synthetic confirmation", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--core",
        type=Path,
        required=True,
        help="robokey directory at the registered core revision",
    )
    parser.add_argument(
        "--weights", type=Path, help="directory with the three downloaded checkpoints"
    )
    args = parser.parse_args()
    verify(
        json.loads(args.record.read_text()),
        args.archive,
        args.out,
        args.core,
        args.weights,
    )
