"""Summaries for the exploratory addenda C (ablation), D (random-robot sweep) and E (head-start race).
usage: python3 experiments/analyze_extra.py ablation <run_dir> | sweep <run_dir> | race <run_dir>"""
import sys, os, glob, json
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
what, run = sys.argv[1], sys.argv[2]
OUT = os.path.join(ROOT, "analysis", what); os.makedirs(OUT, exist_ok=True)
HEAT = {"C4", "E3"}
csvs = sorted(glob.glob(os.path.join(run, "csv", "*.csv")))

if what == "ablation":
    d = pd.concat([pd.read_csv(f) for f in csvs], ignore_index=True)
    if d.duplicated(["recipe", "seed", "donor", "recipient", "method"]).any(): raise SystemExit("duplicates")
    r = d[d.method == "procrustes"].copy(); r["heat"] = r.donor.isin(HEAT) | r.recipient.isin(HEAT)
    rows = []
    for rec, g in r.groupby("recipe", sort=False):
        rr = d[(d.recipe == rec) & (d.method == "random_rot")]
        rows.append(dict(recipe=rec, n_pairs=len(g), rot_r2_median=g.r2.median(), rot_r2_median_metric_pairs=g[~g.heat].r2.median(),
                         rot_r2_median_heat_pairs=g[g.heat].r2.median(), share_pairs_r2_ge_0_9=(g.r2 >= 0.9).mean(),
                         rot_err_ee_median=g.err_ee.median(), random_rot_r2_median=rr.r2.median(),
                         ridge_r2_median=d[(d.recipe == rec) & (d.method == "ridge")].r2.median()))
    t = pd.DataFrame(rows).set_index("recipe").loc[["plain", "v1", "v2"]].reset_index()
    t["run"] = os.path.basename(run.rstrip("/")); t.to_csv(os.path.join(OUT, "recipe_fresh_seeds.csv"), index=False); print(t.round(3).to_string())

if what == "sweep":
    d = pd.concat([pd.read_csv(f) for f in csvs], ignore_index=True).sort_values("robot")
    d.to_csv(os.path.join(OUT, "robots.csv"), index=False)
    dep = d[d.deploy]
    beats = dep[(dep.keyed_success > dep.random_rot_success) & (dep.keyed_success > dep.straight_success)]
    S = dict(run=os.path.basename(run.rstrip("/")), n_robots=int(len(d)), n_deployed=int(len(dep)), refused=d[~d.deploy].robot.tolist(),
             n_deployed_keyed_beats_both=int(len(beats)),
             mean_success_deployed={c: float(dep[f"{c}_success"].mean()) for c in ["keyed", "random_rot", "straight"]},
             mean_hazard_deployed={c: float(dep[f"{c}_hazard"].mean()) for c in ["keyed", "random_rot", "straight"]},
             mean_success_refused={c: float(d[~d.deploy][f"{c}_success"].mean()) for c in ["keyed", "random_rot", "straight"]} if (~d.deploy).any() else None,
             median_wm_train_s=float(d.wm_train_s.median()), median_calibration_s=float(d.calibration_s.median()),
             median_key_fit_ms=float(d.key_fit_ms.median()), max_key_fit_ms=float(d.key_fit_ms.max()),
             by_modality_deployed=dep.groupby("modality").keyed_success.agg(["count", "mean"]).reset_index().to_dict("records"),
             n_links_range=[int(d.n_links.min()), int(d.n_links.max())], modalities=d.modality.value_counts().to_dict())
    json.dump(S, open(os.path.join(OUT, "sweep_summary.json"), "w"), indent=1, default=float); print(json.dumps(S, indent=1, default=float))

if what == "race":
    d = pd.read_csv(os.path.join(run, "csv", "race.csv")); k = pd.read_csv(os.path.join(run, "csv", "keytimes.csv"))
    zs = d[d.method == "keyed_zeroshot"].set_index(["target", "head"]).r2
    rows = []
    for (tgt, head, method, n), g in d[d.method != "keyed_zeroshot"].groupby(["target", "head", "method", "n_labels"]):
        g = g.sort_values("step"); thr = zs.loc[(tgt, head)]
        hit = g[g.r2 >= thr]
        rows.append(dict(target=tgt, head=head, method=method, n_labels=n, keyed_zeroshot_r2=thr, r2_step0=g.r2.iloc[0],
                         r2_final=g.r2.iloc[-1], steps_final=int(g.step.iloc[-1]), seconds_final=g.seconds.iloc[-1],
                         steps_to_match_keyed=int(hit.step.iloc[0]) if len(hit) else None,
                         seconds_to_match_keyed=float(hit.seconds.iloc[0]) if len(hit) else None, matched=bool(len(hit))))
    t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, "race_per_target.csv"), index=False)
    agg = t.groupby(["head", "method", "n_labels" if t.n_labels.nunique() <= 3 else "n_labels"]).agg(
        n=("target", "size"), matched=("matched", "sum"), keyed_zeroshot_r2_median=("keyed_zeroshot_r2", "median"),
        r2_final_median=("r2_final", "median"), steps_to_match_median=("steps_to_match_keyed", "median"),
        seconds_to_match_median=("seconds_to_match_keyed", "median"), seconds_final_median=("seconds_final", "median")).reset_index()
    agg.to_csv(os.path.join(OUT, "race_summary.csv"), index=False)
    curve = d.groupby(["head", "method", "n_labels", "step"]).r2.median().reset_index(); curve.to_csv(os.path.join(OUT, "race_curve_median.csv"), index=False)
    k.to_csv(os.path.join(OUT, "key_times.csv"), index=False)
    k.median(numeric_only=True).to_frame("median").to_csv(os.path.join(OUT, "key_times_median.csv"))
    print(agg.round(3).to_string()); print(k.round(2).to_string())
