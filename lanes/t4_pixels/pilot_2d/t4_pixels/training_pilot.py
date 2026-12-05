"""Antioch seed-40 development pilot on synthetic NumPy arm-camera trajectories."""
import csv
import hashlib
import json
import platform
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import torch

from robokey import env, wm
from robokey.runlog import log_event, new_run, save_json, save_table
from t4_pixels import camera, pixel_wm
from t4_pixels.camera import CAMERAS, PixelRobot
from t4_pixels.pixel_wm import PixelWorldModel, evaluate, train

PILOT = dict(seed=40, seeds=[40], lane="t4_pixels", phase="development_pilot", synthetic=True,
             compute="antioch", backend="numpy", steps=500, batch_size=64, rollout=3,
             learning_rate=0.001, train_episodes=192, test_episodes=32, episode_steps=16,
             calibration_pool=2048, calibration_count=384, calibration_seed=777,
             play_batch=16, world_latent=8, ee_latent=2, total_latent=32, hidden=128,
             normalization="training play; per-proprio feature, pooled per RGB channel",
             probe="ridge alpha=1 on standardized six image features, one initial frame per episode")


def collect_play(robot, count, rng, cancel):
    parts = []
    for start in range(0, count, PILOT["play_batch"]):
        cancel()
        parts.append(env.play_data(robot, min(PILOT["play_batch"], count-start),
                                   PILOT["episode_steps"], rng))
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def collect_calibration(robot, scenes, rng):
    # Solve the matched poses together, then render in bounded memory.
    q, valid = robot.ik(scenes["ee"], rng)
    observations = []
    for start in range(0, len(q), PILOT["play_batch"]):
        batch = slice(start, start + PILOT["play_batch"])
        observations.append(robot.observe(q[batch], scenes["goal"][batch], scenes["haz"][batch], rng))
    return np.concatenate(observations)[valid], valid


def table(folder, name, rows):
    try:
        import pandas as pd
    except ImportError:
        with (folder / "csv" / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["run", *rows[0].keys()])
            writer.writeheader()
            writer.writerows(dict(run=folder.name, **row) for row in rows)
    else:
        save_table(str(folder), name, pd.DataFrame.from_records(rows))


def marker_probe(model, play, heldout):
    # Evaluation only. Each goal/hazard pair contributes one independent frame.
    fit = model.encode_w_np(play["obs"][:, 0])[:, 2:].astype(np.float64)
    test = model.encode_w_np(heldout["obs"][:, 0])[:, 2:].astype(np.float64)
    train_y = np.concatenate([play["goal"], play["haz"]], axis=1)
    test_y = np.concatenate([heldout["goal"], heldout["haz"]], axis=1)
    mu, sd = fit.mean(0), fit.std(0) + 1e-6
    fit = (fit - mu) / sd
    coef = np.linalg.solve(fit.T @ fit + np.eye(6), fit.T @ (train_y - train_y.mean(0)))
    pred = (test - mu) / sd @ coef + train_y.mean(0)
    return pred, test_y


def fit_body(run, folder, name, scenes):
    torch.manual_seed(PILOT["seed"])
    robot = PixelRobot(name)
    play_seed = 1000 * PILOT["seed"] + zlib.crc32(name.encode()) % 997
    start = time.monotonic()
    print(f"Synthetic pilot 40: gathering {name} play", flush=True)
    play = collect_play(robot, PILOT["train_episodes"], np.random.default_rng(play_seed),
                        run.raise_if_cancelled)
    heldout = collect_play(robot, PILOT["test_episodes"], np.random.default_rng(play_seed + 10000),
                           run.raise_if_cancelled)
    calibration, valid = collect_calibration(robot, scenes, np.random.default_rng(PILOT["seed"] + 99))
    table(folder, f"{name}_calibration", [dict(robot=name, anchor=i, valid=bool(ok)) for i, ok in enumerate(valid)])
    def tensor(array):
        return torch.as_tensor(array, device="cuda", dtype=torch.float32)
    train_o, train_a = tensor(play["obs"]), tensor(play["act"])
    test_o, test_a = tensor(heldout["obs"]), tensor(heldout["act"])
    model = PixelWorldModel(robot.n).cuda()
    model.fit_normalization(train_o)
    before = evaluate(model.eval(), test_o, test_a)
    data_seconds = time.monotonic() - start

    def progress(row):
        run.raise_if_cancelled()
        print(f"Synthetic pilot 40 {name} step {row['step']} loss {row['loss']:.4f}", flush=True)
        log_event(str(folder), name, "training_step", json.dumps(row))

    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    history = train(model, train_o, train_a, tensor(calibration), PILOT, progress)
    train_seconds = time.monotonic() - start
    table(folder, f"{name}_training", history)
    after = evaluate(model, test_o, test_a)
    pred, truth = marker_probe(model, play, heldout)
    rows = []
    for i in range(len(test_o)):
        row = dict(seed=40, robot=name, episode=i)
        for horizon in (0, 1, 3):
            for kind, scores in (("initial", before["model", horizon]), ("trained", after["model", horizon]),
                                 ("repeat", after["persistence", horizon])):
                for index, group in enumerate(("joint", "ee", "rgb")):
                    row[f"{kind}_{group}_mse_h{horizon}"] = float(scores[i, index])
        for axis, label in enumerate(("goal_x", "goal_y", "hazard_x", "hazard_y")):
            row[label], row[f"probe_{label}"] = truth[i, axis], pred[i, axis]
        rows.append(row)
    table(folder, f"{name}_heldout", rows)
    checkpoint = folder / f"{name}_pilot40.pt"
    torch.save({"architecture": 1, "robot": name, "joints": robot.n, "seed": 40,
                "state_dict": model.state_dict()}, checkpoint)
    restored = load_checkpoint(checkpoint, device="cuda")
    np.testing.assert_array_equal(restored.encode_w_np(heldout["obs"][:, 0]),
                                  model.encode_w_np(heldout["obs"][:, 0]))
    run.add_artifact(checkpoint, description=f"Synthetic seed-40 pilot {name} weights")
    summary = dict(robot=name, data_seconds=data_seconds, train_seconds=train_seconds,
                   play_seed=play_seed, heldout_play_seed=play_seed + 10000,
                   calibration_ok=int(valid.sum()), episodes=len(test_o),
                   first_cnn_weight_change=history[0]["cnn_weight_delta"],
                   max_allocated_bytes=torch.cuda.max_memory_allocated(),
                   checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    for key in rows[0]:
        if "_mse_" in key:
            summary[key] = float(np.mean([row[key] for row in rows]))
    for entity, sl in (("goal", slice(0, 2)), ("hazard", slice(2, 4))):
        target = truth[:, sl]
        summary[f"probe_{entity}_r2"] = float(1 - np.square(target - pred[:, sl]).sum()
                                               / np.square(target - target.mean(0)).sum())
    if not all(np.isfinite(v) for v in summary.values() if isinstance(v, float)):
        raise ValueError(f"Nonfinite pilot measurement for {name}")
    return summary


def load_checkpoint(path, device="cpu"):
    blob = torch.load(path, weights_only=True, map_location=device)
    if blob["architecture"] != 1:
        raise ValueError("Unknown pixel model architecture")
    model = PixelWorldModel(blob["joints"]).to(device)
    model.load_state_dict(blob["state_dict"])
    return model.eval()


def run_pilot(run):
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("This pilot requires an Antioch CUDA session.")
    files = [Path(m.__file__) for m in (env, wm, camera, pixel_wm)] + [Path(__file__)]
    config = dict(PILOT, machine=platform.node(), python=platform.python_version(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, numpy=np.__version__, gpu=torch.cuda.get_device_name(),
                  scenario_run_id=run.scenario_run_id, cameras={k: v.metadata() for k, v in CAMERAS.items()},
                  source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    folder = Path(new_run("outputs/t4_training_pilot", config=config))
    full = env.calibration_set(PILOT["calibration_pool"], seed=PILOT["calibration_seed"])
    scenes = {k: v[:PILOT["calibration_count"]] for k, v in full.items()}
    summaries = []
    for name in CAMERAS:
        summary = fit_body(run, folder, name, scenes)
        summaries.append(summary)
        run.check(f"{name} CUDA CNN update and checkpoint round trip", summary["first_cnn_weight_change"] > 0)
    save_json(str(folder), "summary", summaries)
    archive = folder / "pilot_evidence.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in {".json", ".csv"}:
                handle.write(path, path.relative_to(folder))
    run.add_artifact(archive, description="Synthetic pilot configuration, training and held-out episode rows")
    run.add_results(dict(seed=40, synthetic=True, phase="development_pilot", robots=list(CAMERAS),
                         steps_per_body=PILOT["steps"], heldout_episodes_per_body=PILOT["test_episodes"]))
