"""Preregistered synthetic pixel transfer. Each invocation owns one seed and one run folder."""

import hashlib
import itertools
import platform
import zipfile
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from robokey import env, key, keyring, pipeline, runlog, wm
from robokey.keyring import world_of
from robokey.runlog import log_event, new_run, save_json

from . import camera, pixel_wm, training
from .camera import PixelRobot
from .training import RECIPE, collect_play, fit_body, load_checkpoint, table

METHODS = ("procrustes", "random_rot", "shuffled")
ENTITIES = ("goal", "hazard", "ee")
GATE = 0.10
PREREG_COMMIT = "ff78beba98b5c2aa039d80453c51bce6d7ed7ef1"
PREREG_DIGEST = "7ded3995904c2c9576a196847ea8db9ac60501426f099fdbec42cbf434d4e9ce"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_body(run, model, name, fit, check, seed):
    robot = PixelRobot(name)
    body = {}
    for label, scenes, rng_seed in (("big", fit, 1), ("check", check, 2)):
        rng = np.random.default_rng(rng_seed)
        q, ok = robot.ik(scenes["ee"], rng)
        encoded = []
        for start in range(0, len(q), 16):
            ix = slice(start, start + 16)
            obs = robot.observe(q[ix], scenes["goal"][ix], scenes["haz"][ix], rng)
            encoded.append(model.encode_w_np(obs))
        body[label] = np.concatenate(encoded)
        body[label + "_ok"] = ok
    base = 1000 * seed + zlib.crc32(name.encode()) % 997
    for label, count, play_seed in (("play", 192, base), ("eval", 64, base + 20000)):
        play = collect_play(robot, count, np.random.default_rng(play_seed), run.raise_if_cancelled)
        states = pipeline.flat_states(play)
        body[label] = model.encode_w_np(states["obs"])
        body[label + "_world"] = states["world"]
        body[label + "_tasks"] = np.column_stack((states["v"], states["clr"]))
    return body


def score_swap(truth, pred):
    err = np.linalg.norm((pred - truth).reshape(-1, 3, 2), axis=2)
    scores = dict(r2=pipeline.r2(truth, pred), acc_all3=float((err < GATE).all(1).mean()))
    for i, name in enumerate(ENTITIES):
        sl = slice(2 * i, 2 * i + 2)
        scores[name + "_r2"] = pipeline.r2(truth[:, sl], pred[:, sl])
        scores[name + "_mean_error"] = float(err[:, i].mean())
    return scores


def swap(fleet, truth, raw, seed):
    rows = []
    for owner, body in fleet.items():
        probe = pipeline.train_head(body["play"], body["play_world"], steps=3000, seed=seed)
        for source, other in fleet.items():
            for method in ("self",) if source == owner else METHODS:
                z = other["check"]
                if method != "self":
                    transform = key.fit_key(
                        method, other["fit"], body["fit"], np.random.default_rng(seed)
                    )
                    z = transform(z)
                pred = pipeline.head_np(probe, z)
                raw[f"swap_{source}_{owner}_{method}"] = pred
                rows.append(
                    dict(
                        seed=seed,
                        input_robot=source,
                        probe_owner=owner,
                        method=method,
                        n_test=len(truth),
                        **score_swap(truth, pred),
                    )
                )
    return rows


def gate_row(label, target, robot, members, pred, truth, raw, seed):
    raw[f"gate_{label}_{target}_{robot}"] = pred
    errors = np.linalg.norm((pred - truth).reshape(-1, 3, 2), axis=2)
    medians = np.median(errors, axis=0)
    worst = float(medians.max())
    return dict(
        seed=seed,
        kind=label,
        target=target,
        robot=robot,
        members="+".join(members),
        **dict(zip(ENTITIES, map(float, medians))),
        worst=worst,
        accepted=worst <= GATE,
    )


def train_tasks(z, labels, seed):
    return [pipeline.train_head(z, labels[:, i], steps=3000, seed=seed) for i in range(2)]


def evaluate_tasks(target, data, method, z, heads, raw, ep_rows, seed):
    pred = np.column_stack([pipeline.head_np(h, z)[:, 0] for h in heads])
    truth = data["eval_tasks"]
    raw[f"task_{target}_{method}"] = pred
    err = np.square(pred - truth).reshape(64, 17, 2).mean(1)
    ep_rows.extend(
        dict(
            seed=seed,
            target=target,
            episode=i,
            method=method,
            value_mse=float(e[0]),
            clearance_mse=float(e[1]),
        )
        for i, e in enumerate(err)
    )
    return dict(
        target=target,
        method=method,
        value_r2=pipeline.r2(truth[:, 0], pred[:, 0]),
        clearance_r2=pipeline.r2(truth[:, 1], pred[:, 1]),
    )


def rings(run, fleet, big_world, check_world, raw, seed):
    @lru_cache(maxsize=None)
    def build(names):
        transforms, consensus = key.gpa([fleet[n]["fit"] for n in names])
        aligned = np.concatenate([k(fleet[n]["big"]) for k, n in zip(transforms, names)])
        probe = pipeline.train_head(
            aligned, np.tile(big_world, (len(names), 1)), steps=2000, seed=seed
        )
        return transforms, consensus, probe

    gates, tasks, episodes, agreements = [], [], [], []
    for target, body in fleet.items():
        run.raise_if_cancelled()
        print(f"Synthetic confirmation: checking library for {target}", flush=True)
        candidates = tuple(n for n in fleet if n != target)
        accepted = []
        for candidate in candidates:
            rest = tuple(n for n in candidates if n != candidate)
            _, consensus, probe = build(rest)
            k = key.procrustes(fleet[candidate]["fit"], consensus)
            pred = pipeline.head_np(probe, k(fleet[candidate]["check"]))
            row = gate_row("member", target, candidate, rest, pred, check_world, raw, seed)
            gates.append(row)
            if row["accepted"]:
                accepted.append(candidate)
        members = tuple(accepted) or candidates
        transforms, consensus, probe = build(members)
        mapping = key.procrustes(body["fit"], consensus)
        pred = pipeline.head_np(probe, mapping(body["check"]))
        decision = gate_row("target", target, target, members, pred, check_world, raw, seed)
        gates.append(decision)
        library_feats = np.concatenate([k(fleet[n]["play"]) for k, n in zip(transforms, members)])
        library_labels = np.concatenate([fleet[n]["play_tasks"] for n in members])
        borrowed = train_tasks(library_feats, library_labels, seed)
        scores = {}
        raw[f"task_{target}_truth"] = body["eval_tasks"]
        for method in METHODS:
            transform = key.fit_key(method, body["fit"], consensus, np.random.default_rng(seed))
            score = evaluate_tasks(
                target, body, method, transform(body["eval"]), borrowed, raw, episodes, seed
            )
            tasks.append(score)
            scores[method] = score
        own = train_tasks(body["play"], body["play_tasks"], seed)
        tasks.append(evaluate_tasks(target, body, "own", body["eval"], own, raw, episodes, seed))
        useful = all(
            scores["procrustes"][metric]
            > max(0, scores["random_rot"][metric], scores["shuffled"][metric])
            for metric in ("value_r2", "clearance_r2")
        )
        agreements.append(
            dict(
                target=target,
                members="+".join(members),
                fallback=not accepted,
                deploy=decision["accepted"],
                transfer_useful=useful,
                agree=useful == decision["accepted"],
            )
        )
    return gates, tasks, episodes, agreements


def run_confirm(run, seed):
    if seed not in (41, 42):
        raise ValueError("The registered seeds are 41 and 42")
    torch.set_num_threads(1)
    here = Path(__file__).parent
    protocol = here / "PREREG.md"
    if sha(protocol) != PREREG_DIGEST:
        raise ValueError("Preregistration hash mismatch")
    paths = [
        Path(m.__file__)
        for m in (env, pipeline, key, wm, keyring, runlog, camera, pixel_wm, training)
    ]
    paths += [Path(__file__), protocol]
    config = dict(
        lane="t4_pixels",
        phase="confirmatory",
        synthetic=True,
        seeds=[seed],
        compute="antioch",
        machine=platform.node(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        gpu=torch.cuda.get_device_name(),
        source_sha256={p.name: sha(p) for p in paths},
        training_recipe=RECIPE,
        prereg_commit=PREREG_COMMIT,
        cameras={k: v.metadata() for k, v in camera.CAMERAS.items()},
        scenario_run_id=run.scenario_run_id,
        gate=GATE,
        fit_seed=333,
        fit_pool=1024,
        fit_count=512,
        check_seed=444,
        check_count=1000,
        readback_probe_steps=2000,
        play_head_steps=3000,
        episodes=64,
        frames_per_episode=17,
        membership_fallback="use both candidates when neither qualifies, per core",
    )
    folder = Path(new_run(f"outputs/t4_confirm_s{seed}", config=config))
    (folder / protocol.name).write_bytes(protocol.read_bytes())
    big = env.calibration_set(1024, seed=333)
    check = env.calibration_set(1000, seed=444)
    fleet, raw = {}, {}
    full = env.calibration_set(RECIPE["calibration_pool"], seed=RECIPE["calibration_seed"])
    whitening = {k: v[: RECIPE["calibration_count"]] for k, v in full.items()}
    summaries = []
    for name in camera.CAMERAS:
        run.raise_if_cancelled()
        summary = fit_body(run, folder, name, whitening, seed)
        summaries.append(summary)
        checkpoint = folder / f"{name}_s{seed}.pt"
        model = load_checkpoint(checkpoint, device="cuda")
        fleet[name] = prepare_body(run, model, name, big, check, seed)
        log_event(str(folder), "encoded", name, summary["checkpoint_sha256"])
    save_json(str(folder), "training_summary", summaries)

    for label, scenes in (("big", big), ("check", check)):
        masks = np.stack([b[label + "_ok"] for b in fleet.values()])
        common = masks.all(0)
        raw[label + "_ik_by_body"] = masks
        raw[label + "_valid_indices"] = np.flatnonzero(common)
        raw[label + "_truth"] = world_of(scenes)[common]
        for body in fleet.values():
            if label == "big":
                body["fit"] = body[label][:512][common[:512]]
            body[label] = body[label][common]
        log_event(str(folder), "common_ik", label, int(common.sum()))
    print("Synthetic confirmation: six ordered swaps", flush=True)
    swaps = swap(fleet, raw["check_truth"], raw, seed)
    gates, tasks, episodes, agreements = rings(
        run, fleet, raw["big_truth"], raw["check_truth"], raw, seed
    )
    for name, rows in (
        ("swaps", swaps),
        ("gates", gates),
        ("task_scores", tasks),
        ("episodes", episodes),
        ("gate_agreement", agreements),
    ):
        table(folder, name, rows)
    wins = 0
    for source, owner in itertools.permutations(fleet, 2):
        vals = {
            r["method"]: r["r2"]
            for r in swaps
            if r["input_robot"] == source and r["probe_owner"] == owner
        }
        wins += int(vals["procrustes"] > max(vals["shuffled"], vals["random_rot"]))
    for name, arr in raw.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite raw array {name}")
    np.savez_compressed(folder / "predictions.npz", **raw)
    summary = dict(
        seed=seed,
        synthetic=True,
        pair_wins=wins,
        pairs=6,
        n_fit=len(fleet["A2"]["fit"]),
        n_check=len(raw["check_truth"]),
        gate_passes=sum(r["deploy"] for r in agreements),
        useful=sum(r["transfer_useful"] for r in agreements),
        agreements=sum(r["agree"] for r in agreements),
    )
    save_json(str(folder), "summary", summary)
    archive_path = folder / "transfer_evidence.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix in {".json", ".csv", ".md", ".npz"}:
                archive.write(p, p.relative_to(folder))
    run.add_artifact(
        archive_path, description=f"Synthetic confirmatory seed {seed}, all targets and controls"
    )
    run.check(
        "complete numerical comparisons",
        len(swaps) == 21
        and len(gates) == 9
        and len(tasks) == 12
        and len(episodes) == 768
        and len(agreements) == 3,
    )
    run.add_results(summary)
