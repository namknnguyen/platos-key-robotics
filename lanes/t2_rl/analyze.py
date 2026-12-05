"""Verify three complete, registered runs and plot their learning curves."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LANE = Path(__file__).resolve().parent
NAMES = {"scratch": "Scratch PPO", "keyed": "Keyed shaping", "random": "Random-key shaping",
         "own": "Target-label shaping"}


def summarize(paths, rejected=(), pending=(), phase="confirmatory", figure_dir=None):
    curves = []
    for path in paths:
        config = json.loads((path / "config.json").read_text())["config"]
        if config["phase"] != phase or set(config["variants"]) != set(NAMES):
            raise ValueError(f"Incomplete design in {path}")
        gate = pd.read_csv(LANE / "runs" / config["prepare_run"] / "csv" / "gate.csv")
        if not (gate.accepted.all() and gate.seed.eq(config["seed"]).all()
                and gate.target.eq(config["target"]).all()):
            raise ValueError(f"Invalid gate for {path}")
        for variant in NAMES:
            rows = pd.read_csv(path / "csv" / f"curve_{variant}.csv")
            episodes = pd.read_csv(path / "csv" / f"episodes_{variant}.csv")
            key = ["env_steps", "episode"]
            expected = np.arange(0, config["updates"] + 1, 8) * config["envs"] * config["rollout"]
            if (episodes.duplicated(key).any() or (episodes.success & episodes.hazard_hit).any()
                    or not episodes.groupby("env_steps").size().eq(config["test_tasks"]).all()
                    or not np.array_equal(rows.env_steps, expected)
                    or not rows.seed.eq(config["seed"]).all() or not rows.variant.eq(variant).all()):
                raise ValueError(f"Invalid evaluation data in {path} ({variant})")
            means = episodes.groupby("env_steps")[["success", "hazard_hit"]].mean()
            np.testing.assert_array_equal(means.index, rows.env_steps)
            np.testing.assert_allclose(means, rows[["success", "hazard_rate"]])
            curves.append(rows)
    all_rows = pd.concat(curves)
    missing = set(rejected) | set(pending)
    if (set(all_rows.seed) != {21, 22, 23}.difference(missing) or all_rows.target.nunique() != 1
            or all_rows.duplicated(["seed", "env_steps", "variant"]).any()
            or not all_rows.groupby(["seed", "variant"]).env_steps.max().eq(131072).all()):
        raise ValueError("Expected three matched 131072-step runs on one robot")
    folder = Path(figure_dir) if figure_dir is not None else LANE / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True, sharey="row")
    for column, seed in enumerate((21, 22, 23)):
        axes[0, column].set_title(f"Seed {seed}")
        if seed in missing:
            label = "Gate rejected" if seed in rejected else "Incomplete at cutoff"
            axes[0, column].text(0.5, 0.5, label, ha="center", transform=axes[0, column].transAxes)
            continue
        for variant, name in NAMES.items():
            trace = all_rows[(all_rows.seed == seed) & (all_rows.variant == variant)]
            for ax, metric in zip(axes[:, column], ["success", "hazard_rate"]):
                ax.plot(trace.env_steps / 1000, 100 * trace[metric], label=name, linewidth=1.8)
                ax.grid(axis="y", alpha=0.25)
        axes[1, column].set_xlabel("Training steps (thousands)")
    axes[0, 0].set_ylabel("Safe success (%)")
    axes[1, 0].set_ylabel("Hazard contact (%)")
    target = all_rows.target.iloc[0]
    run_label = " · Antioch CUDA rerun" if phase == "gpu_rerun" else ""
    fig.suptitle(f"{target} simulated reach task{run_label} · 128 held-out episodes per checkpoint")
    first = next(i for i, seed in enumerate((21, 22, 23)) if seed not in missing)
    fig.legend(*axes[0, first].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(folder / f"{target}_learning_curves.png", dpi=160)
    plt.close(fig)
    final = all_rows[all_rows.env_steps == 131072].sort_values(["seed", "variant"])
    print(final[["seed", "variant", "success", "hazard_rate", "seconds"]].to_string(index=False))
    paired = final.pivot(index="seed", columns="variant", values="success")
    print("Keyed minus scratch:", (paired.keyed - paired.scratch).to_dict())
    return all_rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs=3)
    summarize(p.parse_args().runs)
