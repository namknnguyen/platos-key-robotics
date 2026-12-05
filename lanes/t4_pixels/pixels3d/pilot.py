"""Seed-40 synthetic 3D RGB transfer pilot. Runs on Antioch."""

import hashlib
import itertools
import platform
import zipfile
import zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from lanes.t4_pixels.training import table

from lanes.t4_pixels import pixel_wm
from robokey import key, pipeline, runlog, wm

from . import scene, t1_env
from .model import PixelWorldModel3D

SEED = 40
TARGET = "SO101"
METHODS = ("procrustes", "random_rot", "shuffled")
ENTITIES = ("goal", "hazard", "ee")
FIT_COUNT, CHECK_COUNT, WHITE_COUNT = 256, 256, 192
TRAIN_EPISODES, EVAL_EPISODES, FRAMES = 96, 32, 17
PROBE_STEPS, HEAD_STEPS = 600, 900
GATE_METRES = 0.05
RECIPE = dict(seed=SEED, steps=400, batch_size=64, rollout=3, learning_rate=0.001)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observe_poses(robot, poses, seed):
    rng = np.random.default_rng(seed)
    joints, ok = robot.ik(poses["ee"], rng)
    obs = np.concatenate(
        [
            robot.observe(
                joints[i : i + 16],
                poses["goal"][i : i + 16],
                poses["haz"][i : i + 16],
                rng,
            )
            for i in range(0, len(joints), 16)
        ]
    )
    return obs, ok, joints


def body_data(run, folder, robot, poses, groups, raw):
    name = robot.name
    seed = SEED * 1000 + zlib.crc32(name.encode()) % 997
    print(f"Synthetic 3D pilot: gathering RGB play for {name}", flush=True)
    play = scene.play_data(robot, TRAIN_EPISODES, FRAMES, seed)
    held = scene.play_data(robot, EVAL_EPISODES, FRAMES, seed + 20000)
    calibration, ok, _ = observe_poses(robot, groups["whiten"], SEED + 99)
    if ok.sum() < 64:
        raise ValueError(f"Too few reachable whitening poses for {name}: {ok.sum()}")
    runlog.log_event(str(folder), name, "train_start_ik_ok", int(play["ik_ok"].sum()))
    runlog.log_event(str(folder), name, "heldout_start_ik_ok", int(held["ik_ok"].sum()))
    runlog.log_event(str(folder), name, "whiten_ik_ok", int(ok.sum()))
    torch.manual_seed(SEED)
    model = PixelWorldModel3D(robot.n).cuda()

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float32, device="cuda")

    def progress(row):
        run.raise_if_cancelled()
        print(
            f"Synthetic 3D pilot {name} step {row['step']} loss {row['loss']:.4f}",
            flush=True,
        )
        runlog.log_event(str(folder), name, "optimizer_step", row["step"])

    obs, act = tensor(play["obs"]), tensor(play["act"])
    model.fit_normalization(obs)
    history = pixel_wm.train(model, obs, act, tensor(calibration[ok]), RECIPE, progress)
    table(folder, f"{name}_training", history)
    checkpoint = folder / f"{name}_s{SEED}.pt"
    torch.save(
        {
            "robot": name,
            "joints": robot.n,
            "seed": SEED,
            "state_dict": model.state_dict(),
        },
        checkpoint,
    )
    run.add_artifact(
        checkpoint,
        description=f"Synthetic exploratory {name} 3D RGB world-model weights",
    )
    body = {}
    for k, states in poses.items():
        x, valid, q = observe_poses(robot, states, 1 if k == "fit" else 2)
        body[k] = model.encode_w_np(x)
        raw[f"{k}_valid_{name}"] = valid
        raw[f"{k}_actual_ee_{name}"] = robot.fk(q)
        if k == "check":
            frame = x[0, -3 * scene.SIZE**2 :]
            raw[f"camera_{name}"] = np.rint(
                frame.reshape(scene.SIZE, scene.SIZE, 3) * 255
            ).astype(np.uint8)
    body["play"], body["world"], body["labels"] = encode_play(model, play)
    body["eval"], _, body["eval_labels"] = encode_play(model, held)
    raw[f"episode_ik_ok_{name}"] = held["ik_ok"]
    return body, {
        "robot": name,
        "sha256": sha(checkpoint),
        "cnn_weight_delta": history[-1]["cnn_weight_delta"],
    }


def encode_play(model, data):
    frames = data["obs"].shape[1]
    goal = np.repeat(data["goal"], frames, axis=0)
    haz = np.repeat(data["haz"], frames, axis=0)
    ee = data["ee"].reshape(-1, 3)
    v, clr, _ = t1_env.labels(ee, goal, haz)
    z = model.encode_w_np(data["obs"].reshape(-1, model.obs_dim))
    return z, np.column_stack((goal, haz, ee)), np.column_stack((v, clr))


def swap_scores(fleet, truth, raw):
    rows = []
    for owner, body in fleet.items():
        probe = pipeline.train_head(
            body["play"], body["world"], steps=PROBE_STEPS, seed=SEED
        )
        for source, other in fleet.items():
            for method in ("self",) if source == owner else METHODS:
                z = other["check"]
                if method != "self":
                    rotation = key.fit_key(
                        method, other["fit"], body["fit"], np.random.default_rng(SEED)
                    )
                    z = rotation(z)
                pred = pipeline.head_np(probe, z)
                raw[f"swap_{source}_{owner}_{method}"] = pred
                err = np.linalg.norm((pred - truth).reshape(-1, 3, 3), axis=2)
                rows.append(
                    dict(
                        seed=SEED,
                        input_robot=source,
                        probe_owner=owner,
                        method=method,
                        r2=pipeline.r2(truth, pred),
                        **{
                            f"{name}_mean_m": float(err[:, i].mean())
                            for i, name in enumerate(ENTITIES)
                        },
                    )
                )
    return rows


def test_target(fleet, fit_truth, check_truth, raw):
    target = fleet[TARGET]
    sources = tuple(n for n in fleet if n != TARGET)
    gate_rows = []

    def library(names):
        maps, consensus = key.gpa([fleet[n]["fit"] for n in names])
        z_fit = np.concatenate([m(fleet[n]["fit"]) for n, m in zip(names, maps)])
        probe = pipeline.train_head(
            z_fit, np.tile(fit_truth, (len(names), 1)), steps=PROBE_STEPS, seed=SEED
        )
        return maps, consensus, probe

    def gate(name, candidates, true_target):
        maps, consensus, probe = library(candidates)
        data = fleet[name]
        mapping = key.procrustes(data["fit"], consensus)
        pred = pipeline.head_np(probe, mapping(data["check"]))
        raw[f"gate_{name}"] = pred
        med = np.median(
            np.linalg.norm((pred - check_truth).reshape(-1, 3, 3), axis=2), axis=0
        )
        ok = bool(med.max() <= GATE_METRES)
        gate_rows.append(
            dict(
                seed=SEED,
                robot=name,
                kind="target" if true_target else "member",
                sources="+".join(candidates),
                accepted=ok,
                **{f"{key}_median_m": float(v) for key, v in zip(ENTITIES, med)},
            )
        )
        return ok, maps, consensus

    accepted = tuple(
        n
        for n in sources
        if gate(n, tuple(other for other in sources if other != n), False)[0]
    )
    members = accepted or sources
    deploy, maps, consensus = gate(TARGET, members, True)
    train_z = np.concatenate([m(fleet[n]["play"]) for n, m in zip(members, maps)])
    train_y = np.concatenate([fleet[n]["labels"] for n in members])
    head = pipeline.train_head(train_z, train_y, steps=HEAD_STEPS, seed=SEED)
    own = pipeline.train_head(
        target["play"], target["labels"], steps=HEAD_STEPS, seed=SEED
    )
    scores, episodes = [], []
    truth = target["eval_labels"]
    raw["task_truth"] = truth
    for method in (*METHODS, "own"):
        if method == "own":
            pred = pipeline.head_np(own, target["eval"])
        else:
            rotation = key.fit_key(
                method, target["fit"], consensus, np.random.default_rng(SEED)
            )
            pred = pipeline.head_np(head, rotation(target["eval"]))
        raw[f"task_{method}"] = pred
        scores.append(
            dict(
                seed=SEED,
                robot=TARGET,
                method=method,
                value_r2=pipeline.r2(truth[:, 0], pred[:, 0]),
                clearance_r2=pipeline.r2(truth[:, 1], pred[:, 1]),
            )
        )
        mse = ((truth - pred) ** 2).reshape(EVAL_EPISODES, FRAMES, 2).mean(1)
        episodes.extend(
            dict(
                seed=SEED,
                robot=TARGET,
                method=method,
                episode=i,
                start_ik_ok=bool(raw[f"episode_ik_ok_{TARGET}"][i]),
                value_mse=float(e[0]),
                clearance_mse=float(e[1]),
            )
            for i, e in enumerate(mse)
        )
    useful = all(
        scores[0][field] > max(0, scores[1][field], scores[2][field])
        for field in ("value_r2", "clearance_r2")
    )
    return (
        gate_rows,
        scores,
        episodes,
        dict(
            deploy=deploy, fallback=not accepted, useful=useful, members=list(members)
        ),
    )


def run_pilot(run):
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("The 3D pilot requires CUDA on Antioch")
    print(
        "Synthetic exploratory pilot: 3D kinematics with rendered RGB cameras, no hardware",
        flush=True,
    )
    src = [Path(__file__), Path(__file__).with_name("model.py")]
    src += [
        Path(m.__file__) for m in (scene, t1_env, pixel_wm, key, pipeline, runlog, wm)
    ]
    config = dict(
        lane="t4_pixels",
        seeds=[SEED],
        phase="pilot",
        synthetic=True,
        compute="antioch",
        machine=platform.node(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        gpu=torch.cuda.get_device_name(),
        scenario_run_id=run.scenario_run_id,
        t1_commit="38fa672d0e46d04fc40ad11c52fe30762914a1d4",
        so101_scale=2,
        world="3D robot kinematics, fixed-height goal and hazard, EE-only spherical clearance",
        recipe=RECIPE,
        train_episodes=TRAIN_EPISODES,
        eval_episodes=EVAL_EPISODES,
        frames=FRAMES,
        cameras={n: asdict(c) for n, c in scene.CAMERAS.items()},
        probe_steps=PROBE_STEPS,
        head_steps=HEAD_STEPS,
        gate_metres=GATE_METRES,
        scene_seeds={"fit": 333, "check": 444, "whiten": 777},
        scene_counts={"fit": FIT_COUNT, "check": CHECK_COUNT, "whiten": WHITE_COUNT},
        source_sha256={p.name: sha(p) for p in src},
    )
    folder = Path(runlog.new_run("outputs/t4_pixels3d_pilot", config=config))
    groups = {
        "fit": scene.scenes(FIT_COUNT, 333),
        "check": scene.scenes(CHECK_COUNT, 444),
        "whiten": scene.scenes(WHITE_COUNT, 777),
    }
    poses = {k: groups[k] for k in ("fit", "check")}
    raw, fleet, weights = {}, {}, []
    for name in scene.CAMERAS:
        run.raise_if_cancelled()
        fleet[name], weight = body_data(
            run, folder, scene.PixelArm(name), poses, groups, raw
        )
        weights.append(weight)
    runlog.save_json(str(folder), "weights", weights)
    coverage = {}
    for k, states in poses.items():
        valid = np.logical_and.reduce([raw[f"{k}_valid_{name}"] for name in fleet])
        coverage[k] = int(valid.sum())
        if coverage[k] < 128:
            raise ValueError(f"Too few shared reachable {k} poses: {coverage[k]}")
        raw[f"{k}_truth"] = np.column_stack(
            (states["goal"], states["haz"], states["ee"])
        )[valid]
        raw[f"{k}_indices"] = np.flatnonzero(valid)
        for arm in fleet.values():
            arm[k] = arm[k][valid]
        runlog.log_event(str(folder), "calibration", k, coverage[k])
    print("Synthetic 3D pilot: evaluating transfer to SO-101", flush=True)
    swaps = swap_scores(fleet, raw["check_truth"], raw)
    gates, scores, episodes, decision = test_target(
        fleet, raw["fit_truth"], raw["check_truth"], raw
    )
    for name, rows in (
        ("swaps", swaps),
        ("gates", gates),
        ("task_scores", scores),
        ("episodes", episodes),
    ):
        table(folder, name, rows)
    values = {(r["input_robot"], r["probe_owner"], r["method"]): r["r2"] for r in swaps}
    wins = sum(
        values[a, b, METHODS[0]] > max(values[a, b, m] for m in METHODS[1:])
        for a, b in itertools.permutations(fleet, 2)
    )
    summary = dict(
        seed=SEED,
        synthetic=True,
        phase="pilot",
        pair_wins=wins,
        coverage=coverage,
        **decision,
    )
    runlog.save_json(str(folder), "summary", summary)
    if any(not np.isfinite(arr).all() for arr in raw.values()):
        raise ValueError("Nonfinite predictions")
    np.savez_compressed(folder / "predictions.npz", **raw)
    archive_path = folder / "pilot_evidence.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix in {".json", ".csv", ".npz"}:
                archive.write(p, p.relative_to(folder))
    run.add_artifact(
        archive_path, description="Synthetic exploratory 3D SO-101 transfer evidence"
    )
    run.check(
        "complete exploratory scores",
        len(swaps) == 21 and len(gates) == 3 and len(episodes) == 128,
    )
    run.add_results(summary)
