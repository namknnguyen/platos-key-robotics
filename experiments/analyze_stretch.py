"""Summary of the stretch run (PREREGISTRATION.md addendum B, exploratory).
usage: python3 experiments/analyze_stretch.py <run_dir>   -> analysis/stretch/unpaired_summary.csv (+ pairs copy)"""
import sys, os, glob
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
run = sys.argv[1]
OUT = os.path.join(ROOT, "analysis", "stretch"); os.makedirs(OUT, exist_ok=True)
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(run, "csv", "unpaired_seed*.csv")))], ignore_index=True)
if df.duplicated(["seed", "donor", "recipient", "method"]).any():
    raise SystemExit("duplicated rows")
n_exp = 30 * df.seed.nunique()
for m, g in df.groupby("method"):
    if len(g) != n_exp:
        raise SystemExit(f"{m}: {len(g)} pairs, expected {n_exp}")
df.to_csv(os.path.join(OUT, "unpaired_pairs.csv"), index=False)
summ = df.groupby("method").agg(r2_median=("r2", "median"), r2_min=("r2", "min"), r2_max=("r2", "max"),
                                share_r2_ge_0_9=("r2", lambda x: float((x >= 0.9).mean())),
                                # pairs where, on most held-out states, the decoded goal lies nearer the true hazard than the true goal
                                share_goal_hazard_swapped=("frac_goal_decoded_nearer_hazard", lambda x: float((x > 0.5).mean())),
                                err_goal_median=("err_goal", "median"), err_haz_median=("err_haz", "median"), err_ee_median=("err_ee", "median"),
                                n_pairs=("r2", "size")).reset_index()
summ["run"] = os.path.basename(run.rstrip("/"))
summ.to_csv(os.path.join(OUT, "unpaired_summary.csv"), index=False)
print(summ.to_string())
