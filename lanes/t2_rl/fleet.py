"""Verify the CPU and Antioch PPO evidence, including observed threshold crossings."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from analyze import LANE, summarize


def fleet(through, snapshot=False, output_root=LANE):
    protocol = json.loads((LANE / "protocol.json").read_text())
    targets = protocol["targets"][:protocol["targets"].index(through) + 1]
    cases, evaluations = {}, {}
    for path in sorted((LANE / "runs").glob("*/config.json")):
        config = json.loads(path.read_text())["config"]
        if config["phase"] not in ("confirmatory", "gpu_rerun"):
            continue
        if config["phase"] == "gpu_rerun" and (
                config["target"] != "F6" or config["compute"] != "antioch" or config["device"] != "cuda"):
            raise ValueError(f"Unexpected GPU run: {path}")
        case = config["phase"], config["target"], config["seed"]
        if config["stage"] == "prepare":
            if case in cases:
                raise ValueError(f"Duplicate preparation: {case}")
            cases[case] = path.parent
        if config["stage"] == "ppo":
            if case in evaluations:
                raise ValueError(f"Duplicate evaluation: {case}")
            evaluations[case] = path.parent
    rows, final_counts = [], []
    for target in targets:
        paths, rejected, pending = [], [], []
        phase = "gpu_rerun" if target == "F6" and not snapshot else "confirmatory"
        for seed in protocol["seeds"]:
            case = phase, target, seed
            if case not in cases:
                raise ValueError(f"Missing preparation: {case}")
            prep = cases[case]
            gate_file = prep / "csv" / "gate.csv"
            row = dict(target=target, seed=seed, prepare_run=prep.name, accepted=None,
                       readback=np.nan, status="fit incomplete", evaluation_run=None, scratch_steps80=np.nan,
                       keyed_steps80=np.nan, step_ratio=np.nan, keyed_minus_scratch_pp=np.nan, phase=phase)
            rows.append(row)
            if snapshot and not gate_file.exists():
                pending.append(seed)
                continue
            gate = pd.read_csv(gate_file).iloc[0]
            row.update(accepted=gate.accepted, readback=gate.gate, status="gate rejected")
            if not gate.accepted:
                if case in evaluations:
                    raise ValueError(f"Rejected case entered PPO: {case}")
                rejected.append(seed)
                continue
            path = evaluations.get(case)
            if snapshot and (path is None or not (path / "csv" / "episodes_own.csv").exists()):
                row.update(status="PPO incomplete", evaluation_run=path.name if path else None)
                pending.append(seed)
                continue
            if path is None:
                raise ValueError(f"Missing registered PPO evaluation: {case}")
            config = json.loads((path / "config.json").read_text())["config"]
            if (config["prepare_run"] != prep.name or config["learning_rate"] != protocol["learning_rate"]
                    or config["updates"] != protocol["updates"]):
                raise ValueError(f"Protocol mismatch: {case}")
            row.update(evaluation_run=path.name, status="complete")
            paths.append(path)
        if not paths:
            continue
        curves = summarize(paths, rejected, pending, phase=phase, figure_dir=output_root / "figures")
        for row in [r for r in rows if r["target"] == target and r["status"] == "complete"]:
            seed_curves = curves[curves.seed == row["seed"]]
            final = seed_curves[seed_curves.env_steps == 131072].set_index("variant")
            for variant in final.index:
                final_counts.append(dict(target=target, seed=row["seed"], variant=variant,
                    run=row["evaluation_run"], episodes=128,
                    safe_reaches=round(128 * final.loc[variant, "success"]),
                    plate_contacts=round(128 * final.loc[variant, "hazard_rate"]), phase=phase))
            row["keyed_minus_scratch_pp"] = 100 * (final.loc["keyed", "success"] - final.loc["scratch", "success"])
            for variant in ("scratch", "keyed"):
                crossing = seed_curves[(seed_curves.variant == variant) & (seed_curves.success >= 0.8)]
                row[f"{variant}_steps80"] = crossing.env_steps.min()
            if row["keyed_steps80"] > 0 and row["scratch_steps80"] > 0:
                row["step_ratio"] = row["scratch_steps80"] / row["keyed_steps80"]
    folder = output_root / "analysis"
    folder.mkdir(parents=True, exist_ok=True)
    paired = pd.DataFrame(rows)
    paired.to_csv(folder / "paired.csv", index=False)
    counts = pd.DataFrame(final_counts)
    counts.to_csv(folder / "final_counts.csv", index=False)
    report = ["# Cross-robot PPO results", "",
              "Each accepted target and seed received 131,072 training steps per variant and "
              "128 paired held-out episodes. Each cell gives **safe reaches / plate contacts**. "
              "All other episodes timed out.", "",
              "| Target | Episodes per variant | Scratch | Keyed | Random key | Target-labelled |",
              "|---|---:|---:|---:|---:|---:|"]
    for target in targets:
        subset = counts[counts.target == target]
        if subset.empty:
            report.append(f"| {target} | 0 | No completed comparison | — | — | — |")
            continue
        totals = subset.groupby("variant")[["episodes", "safe_reaches", "plate_contacts"]].sum()
        cells = [f"{totals.at[v, 'safe_reaches']} / {totals.at[v, 'plate_contacts']}"
                 for v in ("scratch", "keyed", "random", "own")]
        report.append(f"| [{target}](../figures/{target}_learning_curves.png) | "
                      f"{totals.at['scratch', 'episodes']} | " + " | ".join(cells) + " |")
    if not snapshot and "F6" in targets:
        report.extend(["", "D5 and B3 ran on CPU. F6 was a later Antioch CUDA run with regenerated "
                       "A2 donors and the same seeds and budget. The original F6 CPU fits were stopped "
                       "before calibration and contributed no PPO episodes."])
    gain = paired.keyed_minus_scratch_pp.dropna()
    ratios = paired.step_ratio.dropna()
    incomplete = paired[paired.status.str.contains("incomplete")]
    if not incomplete.empty:
        listing = ", ".join(f"{r.target} seed {r.seed} ({r.status})" for r in incomplete.itertuples())
        report.extend(["", f"**Incomplete at the handoff cutoff:** {listing}. "
                       "The table counts completed comparisons."])
    report += ["", f"Keyed shaping beat scratch on **{int((gain > 0).sum())} of {len(gain)}** "
               f"evaluated target–seed pairs. The median paired change in safe success was "
               f"{gain.median():+.2f} percentage points (range {gain.min():+.2f} to {gain.max():+.2f}).",
               "", f"At the 80% safe-success threshold, scratch had {paired.scratch_steps80.count()} "
               f"observed crossings and keyed shaping had {paired.keyed_steps80.count()}. "
               f"{len(gain) - len(ratios)} of {len(gain)} pairs lack a measurable step ratio."]
    if len(ratios):
        report.append(f"The median observed scratch/keyed step ratio was {ratios.median():.2f}× "
                      f"(range {ratios.min():.2f}–{ratios.max():.2f}).")
    report += ["", "These runs use one A2 source and the simulated arm bodies shown above. "
               "The fixed-budget differences describe early task performance. "
               "[Per-seed counts](final_counts.csv) · [Gate decisions, run IDs and threshold crossings](paired.csv) "
               "· [Preregistration](../PREREG.md) · [Verifier](../fleet.py)", ""]
    (folder / "fleet.md").write_text("\n".join(report), encoding="utf-8")
    print(counts.groupby(["target", "variant"])[["safe_reaches", "plate_contacts", "episodes"]].sum())
    print(paired[["target", "seed", "accepted", "keyed_minus_scratch_pp", "step_ratio"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=["D5", "B3", "F6"], default="F6",
                        help="Verify all registered seeds through the last completed target")
    parser.add_argument("--snapshot", action="store_true", help="Use the original pre-Antioch cutoff runs")
    parser.add_argument("--output-root", type=Path, default=LANE,
                        help="Write analysis/ and figures/ here (default: the lane)")
    args = parser.parse_args()
    fleet(args.through, args.snapshot, args.output_root)
