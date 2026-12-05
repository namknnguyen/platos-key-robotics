"""Verify complete D5 critic pairs and label missing pairs at the handoff."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

LANE = Path(__file__).resolve().parent


def summarize():
    report = ["# Exploratory critic initialization", "",
              "The critic learns the borrowed cost estimate before PPO practice. Both policies then "
              "receive the ordinary task reward. Times include online training and evaluation; the "
              "warm start also includes distillation. Other experiment processes shared the laptop.", "",
              "| Seed | Initial critic | Safe reaches / 128 | Contacts / 128 | Wall seconds | GPU minutes |",
              "|---:|---|---:|---:|---:|---:|"]
    completed, observed, rows = set(), set(), []
    core_counts = pd.read_csv(LANE / "analysis" / "final_counts.csv")
    for path in sorted((LANE / "runs").glob("*/config.json")):
        cfg = json.loads(path.read_text())["config"]
        if cfg["stage"] != "critic_stretch":
            continue
        run, seed = path.parent, cfg["seed"]
        if seed in observed:
            raise ValueError(f"Duplicate stretch run for seed {seed}")
        observed.add(seed)
        timing = run / "csv" / "timing.csv"
        if not timing.exists():
            continue
        pair = pd.read_csv(timing)
        if len(pair) != 2 or set(pair.variant) != {"scratch", "critic_init"}:
            raise ValueError(f"Incomplete pair in {run}")
        prep_events = pd.read_csv(LANE / "runs" / cfg["prepare_run"] / "events.csv")
        for r in pair.itertuples():
            ep = pd.read_csv(run / "csv" / f"episodes_{r.variant}.csv")
            groups = ep.groupby("env_steps")
            np.testing.assert_array_equal(groups.size().index, np.arange(9) * 16384)
            if (not groups.size().eq(128).all() or ep.duplicated(["env_steps", "episode"]).any()
                    or (ep.success & ep.hazard_hit).any()):
                raise ValueError(f"Invalid episode records in {run}")
            final = groups.get_group(131072)
            reaches, hits = int(final.success.sum()), int(final.hazard_hit.sum())
            np.testing.assert_allclose([reaches / 128, hits / 128], [r.success, r.hazard_rate])
            if r.variant == "scratch":
                original = core_counts.query("target == 'D5' and seed == @seed and variant == 'scratch'").iloc[0]
                if (reaches, hits) != (original.safe_reaches, original.plate_contacts):
                    raise ValueError(f"Scratch reproduction differs for seed {seed}")
            rows.append(dict(seed=seed, run=run.name, variant=r.variant, safe_reaches=reaches, contacts=hits,
                             wall_seconds=r.seconds, gpu_minutes=r.gpu_minutes, seconds_to_80=r.seconds_to_80,
                             prior_model_and_head_fit_seconds=prep_events.loc[
                                 prep_events.key == "fit_seconds", "value"].astype(float).sum()))
            report.append(f"| {seed} | {r.variant} | {reaches} | {hits} | {r.seconds:.1f} | {r.gpu_minutes} |")
        completed.add(seed)
    missing = sorted({21, 22, 23} - completed)
    report += ["", f"Completed {len(completed)} of 3 planned matched pairs."
               + (f" Incomplete seeds: {', '.join(map(str, missing))}." if missing else "")]
    if rows:
        result = pd.DataFrame(rows)
        result.to_csv(LANE / "analysis" / "critic_pairs.csv", index=False)
        times = result.pivot(index="seed", columns="variant", values="seconds_to_80").dropna()
        if times.empty:
            report.append("No completed pair established time saved to 80% safe success.")
        else:
            report.append(f"Median wall seconds saved to 80% among {len(times)} matched crossings: "
                          f"{(times.scratch-times.critic_init).median():.1f}.")
        report += ["", "The source and target model/head fits were already available. Their original elapsed "
                   "times are listed separately from online training. [Verified timing rows and run IDs](critic_pairs.csv)"]
    report += ["", "[Stretch protocol](../PREREG.md) · [Runner](../critic.py)", ""]
    (LANE / "analysis" / "critic.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    summarize()
