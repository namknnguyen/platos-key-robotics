"""Collect the preregistered three-robot comparisons and censored speed ratios."""
import json
import numpy as np
import pandas as pd

from analyze import LANE, summarize


def fleet():
    protocol = json.loads((LANE / "protocol.json").read_text())
    cases, evaluations = {}, {}
    for path in sorted((LANE / "runs").glob("*/config.json")):
        config = json.loads(path.read_text())["config"]
        if config["phase"] != "confirmatory":
            continue
        case = config["target"], config["seed"]
        if config["stage"] == "prepare":
            if case in cases:
                raise ValueError(f"Duplicate preparation: {case}")
            cases[case] = path.parent
        if config["stage"] == "ppo":
            if case in evaluations:
                raise ValueError(f"Duplicate evaluation: {case}")
            evaluations[case] = path.parent
    rows, final_counts = [], []
    for target in protocol["targets"]:
        paths, rejected = [], []
        for seed in protocol["seeds"]:
            case = target, seed
            prep = cases[case]
            gate = pd.read_csv(prep / "csv" / "gate.csv").iloc[0]
            row = dict(target=target, seed=seed, prepare_run=prep.name, accepted=gate.accepted,
                       readback=gate.gate, evaluation_run=None, scratch_steps80=np.nan,
                       keyed_steps80=np.nan, step_ratio=np.nan, keyed_minus_scratch_pp=np.nan)
            rows.append(row)
            if not gate.accepted:
                if case in evaluations:
                    raise ValueError(f"Rejected case entered PPO: {case}")
                rejected.append(seed)
                continue
            path = evaluations[case]
            config = json.loads((path / "config.json").read_text())["config"]
            if (config["prepare_run"] != prep.name or config["learning_rate"] != protocol["learning_rate"]
                    or config["updates"] != protocol["updates"]):
                raise ValueError(f"Protocol mismatch: {case}")
            row["evaluation_run"] = path.name
            paths.append(path)
        if not paths:
            continue
        curves = summarize(paths, rejected)
        for row in [r for r in rows if r["target"] == target and r["accepted"]]:
            seed_curves = curves[curves.seed == row["seed"]]
            final = seed_curves[seed_curves.env_steps == 131072].set_index("variant")
            for variant in final.index:
                final_counts.append(dict(target=target, seed=row["seed"], variant=variant,
                    run=row["evaluation_run"], episodes=128,
                    safe_reaches=round(128 * final.loc[variant, "success"]),
                    plate_contacts=round(128 * final.loc[variant, "hazard_rate"])))
            row["keyed_minus_scratch_pp"] = 100 * (final.loc["keyed", "success"] - final.loc["scratch", "success"])
            for variant in ("scratch", "keyed"):
                crossing = seed_curves[(seed_curves.variant == variant) & (seed_curves.success >= 0.8)]
                row[f"{variant}_steps80"] = crossing.env_steps.min()
            if row["keyed_steps80"] > 0 and row["scratch_steps80"] > 0:
                row["step_ratio"] = row["scratch_steps80"] / row["keyed_steps80"]
    folder = LANE / "analysis"
    folder.mkdir(exist_ok=True)
    paired = pd.DataFrame(rows)
    paired.to_csv(folder / "paired.csv", index=False)
    counts = pd.DataFrame(final_counts)
    counts.to_csv(folder / "final_counts.csv", index=False)
    print(counts.groupby(["target", "variant"])[["safe_reaches", "plate_contacts", "episodes"]].sum())
    print(paired[["target", "seed", "accepted", "keyed_minus_scratch_pp", "step_ratio"]])


if __name__ == "__main__":
    fleet()
