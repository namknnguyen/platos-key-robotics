"""Train one frozen pixel world model per body for the preregistered synthetic experiment."""

import csv
import hashlib
import json
import time
import zlib

import numpy as np
import torch

from robokey import env
from robokey.runlog import log_event, save_table

from .camera import PixelRobot
from .pixel_wm import PixelWorldModel, evaluate, train

RECIPE = dict(
    lane="t4_pixels",
    phase="confirmatory",
    synthetic=True,
    compute="antioch",
    backend="numpy",
    steps=500,
    batch_size=64,
    rollout=3,
    learning_rate=0.001,
    train_episodes=192,
    test_episodes=32,
    episode_steps=16,
    calibration_pool=2048,
    calibration_count=384,
    calibration_seed=777,
    play_batch=16,
    world_latent=8,
    ee_latent=2,
    total_latent=32,
    hidden=128,
    normalization="training play; per-proprio feature, pooled per RGB channel",
    probe="ridge alpha=1 on standardized six image features, one initial frame per episode",
)


def collect_play(robot, count, rng, cancel):
    parts = []
    for start in range(0, count, RECIPE["play_batch"]):
        cancel()
        parts.append(
            env.play_data(
                robot, min(RECIPE["play_batch"], count - start), RECIPE["episode_steps"], rng
            )
        )
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def collect_calibration(robot, scenes, rng):
    # Solve the matched poses together, then render in bounded memory.
    q, valid = robot.ik(scenes["ee"], rng)
    observations = []
    for start in range(0, len(q), RECIPE["play_batch"]):
        batch = slice(start, start + RECIPE["play_batch"])
        observations.append(
            robot.observe(q[batch], scenes["goal"][batch], scenes["haz"][batch], rng)
        )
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


def fit_body(run, folder, name, scenes, seed):
    torch.manual_seed(seed)
    robot = PixelRobot(name)
    play_seed = 1000 * seed + zlib.crc32(name.encode()) % 997
    start = time.monotonic()
    print(f"Synthetic confirmation {seed}: gathering {name} play", flush=True)
    play = collect_play(
        robot, RECIPE["train_episodes"], np.random.default_rng(play_seed), run.raise_if_cancelled
    )
    heldout = collect_play(
        robot,
        RECIPE["test_episodes"],
        np.random.default_rng(play_seed + 10000),
        run.raise_if_cancelled,
    )
    calibration, valid = collect_calibration(robot, scenes, np.random.default_rng(seed + 99))
    table(
        folder,
        f"{name}_calibration",
        [dict(robot=name, anchor=i, valid=bool(ok)) for i, ok in enumerate(valid)],
    )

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
        print(
            f"Synthetic confirmation {seed} {name} step {row['step']} loss {row['loss']:.4f}",
            flush=True,
        )
        log_event(str(folder), name, "training_step", json.dumps(row))

    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    history = train(model, train_o, train_a, tensor(calibration), dict(RECIPE, seed=seed), progress)
    train_seconds = time.monotonic() - start
    table(folder, f"{name}_training", history)
    after = evaluate(model, test_o, test_a)
    pred, truth = marker_probe(model, play, heldout)
    rows = []
    for i in range(len(test_o)):
        row = dict(seed=seed, robot=name, episode=i)
        for horizon in (0, 1, 3):
            for kind, scores in (
                ("initial", before["model", horizon]),
                ("trained", after["model", horizon]),
                ("repeat", after["persistence", horizon]),
            ):
                for index, group in enumerate(("joint", "ee", "rgb")):
                    row[f"{kind}_{group}_mse_h{horizon}"] = float(scores[i, index])
        for axis, label in enumerate(("goal_x", "goal_y", "hazard_x", "hazard_y")):
            row[label], row[f"probe_{label}"] = truth[i, axis], pred[i, axis]
        rows.append(row)
    table(folder, f"{name}_heldout", rows)
    checkpoint = folder / f"{name}_s{seed}.pt"
    torch.save(
        {
            "architecture": 1,
            "robot": name,
            "joints": robot.n,
            "seed": seed,
            "state_dict": model.state_dict(),
        },
        checkpoint,
    )
    restored = load_checkpoint(checkpoint, device="cuda")
    np.testing.assert_array_equal(
        restored.encode_w_np(heldout["obs"][:, 0]), model.encode_w_np(heldout["obs"][:, 0])
    )
    run.add_artifact(checkpoint, description=f"Synthetic confirmatory seed {seed} {name} weights")
    summary = dict(
        robot=name,
        data_seconds=data_seconds,
        train_seconds=train_seconds,
        play_seed=play_seed,
        heldout_play_seed=play_seed + 10000,
        calibration_ok=int(valid.sum()),
        episodes=len(test_o),
        first_cnn_weight_change=history[0]["cnn_weight_delta"],
        max_allocated_bytes=torch.cuda.max_memory_allocated(),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )
    for key in rows[0]:
        if "_mse_" in key:
            summary[key] = float(np.mean([row[key] for row in rows]))
    for entity, sl in (("goal", slice(0, 2)), ("hazard", slice(2, 4))):
        target = truth[:, sl]
        summary[f"probe_{entity}_r2"] = float(
            1 - np.square(target - pred[:, sl]).sum() / np.square(target - target.mean(0)).sum()
        )
    if not all(np.isfinite(v) for v in summary.values() if isinstance(v, float)):
        raise ValueError(f"Nonfinite training measurement for {name}")
    return summary


def load_checkpoint(path, device="cpu"):
    blob = torch.load(path, weights_only=True, map_location=device)
    if blob["architecture"] != 1:
        raise ValueError("Unknown pixel model architecture")
    model = PixelWorldModel(blob["joints"]).to(device)
    model.load_state_dict(blob["state_dict"])
    return model.eval()
