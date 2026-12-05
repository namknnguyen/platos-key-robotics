"""Plot verified scores and illustrate the three NumPy camera views at a matched pose."""

import csv
import sys
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def read(seed, name):
    with (HERE / "runs" / f"seed{seed}" / "csv" / f"{name}.csv").open() as handle:
        return list(csv.DictReader(handle))


def main():
    for parent in HERE.parents:
        if (parent / "robokey/env.py").is_file():
            sys.path.insert(0, str(parent))
            break
    from camera import CAMERAS, PixelRobot, render

    from robokey.env import calibration_set

    fig = plt.figure(figsize=(10, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 6, height_ratios=[1, 1.45])
    fig.suptitle("Cross-robot transfer from synthetic camera observations", fontsize=17)
    scenes = calibration_set(3, seed=40)
    for i, name in enumerate(CAMERAS):
        robot = PixelRobot(name)
        rng = np.random.default_rng(40000 + zlib.crc32(name.encode()) % 997)
        q, _ = robot.ik(scenes["ee"], rng)
        image = render(robot, q[:1], scenes["goal"][:1], scenes["haz"][:1], robot.camera)[0]
        ax = fig.add_subplot(grid[0, 2 * i : 2 * i + 2])
        ax.imshow(image, interpolation="nearest")
        ax.set_title(f"{name} camera · {robot.n} joints", fontsize=11)
        ax.axis("off")
    gate = fig.add_subplot(grid[1, :3])
    task = fig.add_subplot(grid[1, 3:])
    ticks = np.arange(6)
    colors = ("#226858", "#B04235", "#345EA1")
    for idx, (label, key) in enumerate(
        (("Goal", "goal"), ("Hazard", "hazard"), ("End effector", "ee"))
    ):
        values = [
            float(r[key]) for seed in (41, 42) for r in read(seed, "gates") if r["kind"] == "target"
        ]
        gate.scatter(ticks + (idx - 1) * 0.13, values, color=colors[idx], label=label, s=36)
    gate.axhline(0.1, color="#444444", linestyle="--", linewidth=1.3, label="Gate threshold")
    gate.set(
        title="Calibration readback", ylabel="Median position error (world units)", ylim=(0, None)
    )
    for idx, (label, key) in enumerate((("Cost-to-go", "value_r2"), ("Clearance", "clearance_r2"))):
        values = [
            float(r[key])
            for seed in (41, 42)
            for r in read(seed, "task_scores")
            if r["method"] == "procrustes"
        ]
        task.scatter(ticks + (idx - 0.5) * 0.15, values, color=colors[idx], label=label, s=40)
    task.axhline(0, color="#444444", linestyle="--", linewidth=1.3, label="Mean predictor")
    task.set(title="Borrowed heads on fresh play", ylabel="Held-out R²")
    for ax in (gate, task):
        ax.set_xticks(ticks, [f"{n}\ns{s}" for s in (41, 42) for n in CAMERAS])
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8, frameon=False
        )
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "transfer.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
