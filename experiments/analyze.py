"""Analysis of the confirmatory runs. Reads only saved per-row CSVs, writes summary tables + stats to
analysis/<tag>/ (JSON + CSV). Every number in the report is taken from these files.

usage: python3 experiments/analyze.py <tag> <run_dir> [<run_dir> ...]
"""
import sys, os, json, glob
import numpy as np, pandas as pd
from scipy.stats import binomtest, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag, runs = sys.argv[1], sys.argv[2:]
OUT = os.path.join(ROOT, "analysis", tag); os.makedirs(OUT, exist_ok=True)


def load(prefix):
    fs = []
    for r in runs:
        fs += glob.glob(os.path.join(r, "csv", f"{prefix}_seed*.csv"))
    return pd.concat([pd.read_csv(f) for f in sorted(fs)], ignore_index=True) if fs else None


S = {"runs": [os.path.basename(r) for r in runs], "checks": {}}


def check_unique(df, keys, name):
    """fail loudly on duplicated rows; record row counts."""
    dup = int(df.duplicated(keys).sum())
    if dup:
        raise SystemExit(f"{name}: {dup} duplicated rows on {keys}")
    S["checks"][name] = dict(rows=int(len(df)), unique_on=keys)

def boot_diff(a, b, n=10000, seed=0, strata=None):
    """paired bootstrap over episodes of mean(a) - mean(b); returns point, 1st and 99th percentile (one-sided 99% bounds)."""
    rng = np.random.default_rng(seed); a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b; idx = np.arange(len(d))
    if strata is None:
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    else:
        groups = [idx[strata == g] for g in np.unique(strata)]
        bs = np.array([np.concatenate([d[rng.choice(g, len(g))] for g in groups]).mean() for _ in range(n)])
    return dict(diff=float(d.mean()), lo99=float(np.percentile(bs, 1)), hi99=float(np.percentile(bs, 99)), n=int(len(d)), resamples=n)


def boot_mean_ci(x, n=10000, seed=0, strata=None):
    rng = np.random.default_rng(seed); x = np.asarray(x, float); idx = np.arange(len(x))
    if strata is None:
        bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    else:
        groups = [idx[strata == g] for g in np.unique(strata)]
        bs = np.array([np.concatenate([x[rng.choice(g, len(g))] for g in groups]).mean() for _ in range(n)])
    return dict(mean=float(x.mean()), lo95=float(np.percentile(bs, 2.5)), hi95=float(np.percentile(bs, 97.5)), n=int(len(x)))


METRIC = {"A2", "B3", "D5", "F6"}; HEAT = {"C4", "E3"}

# ---------------- E1 swap ----------------
sw = load("swap")
if sw is not None:
    check_unique(sw, ["seed", "donor", "recipient", "method"], "swap")
    exp = {"procrustes", "random_rot", "shuffled", "ridge", "mlp", "self"}
    if not exp <= set(sw.method):
        raise SystemExit(f"swap: missing methods {exp - set(sw.method)}")
    sw["pair_type"] = np.where(sw.donor.isin(HEAT) | sw.recipient.isin(HEAT), "involves_heat", "metric_only")
    tab = sw.groupby(["method"]).agg(r2_median=("r2", "median"), r2_mean=("r2", "mean"), acc_all3_median=("acc_all3", "median"),
                                     err_goal_median=("err_goal", "median"), err_haz_median=("err_haz", "median"),
                                     err_ee_median=("err_ee", "median"), n=("r2", "size")).reset_index()
    tab.to_csv(os.path.join(OUT, "swap_by_method.csv"), index=False)
    tab2 = sw.groupby(["method", "pair_type"]).agg(r2_median=("r2", "median"), acc_all3_median=("acc_all3", "median"),
                                                  err_goal_median=("err_goal", "median"), err_haz_median=("err_haz", "median"),
                                                  err_ee_median=("err_ee", "median"), n=("r2", "size")).reset_index()
    tab2.to_csv(os.path.join(OUT, "swap_by_method_pairtype.csv"), index=False)
    rot = sw[sw.method == "procrustes"].set_index(["seed", "donor", "recipient"])
    h1 = {}
    for ctrl in ["random_rot", "shuffled"]:
        c = sw[sw.method == ctrl].set_index(["seed", "donor", "recipient"]).loc[rot.index]
        wins = int((rot.r2.values > c.r2.values).sum()); ties = int((rot.r2.values == c.r2.values).sum()); n = len(rot)
        # ties count as non-wins (conservative); pairs within a seed share models, so p is approximate
        h1[ctrl] = dict(wins=wins, ties=ties, n=n, p_sign_one_sided=float(binomtest(wins, n, 0.5, alternative="greater").pvalue))
    # retention vs self (recipient's own latent at the same calibration state)
    selfr2 = sw[sw.method == "self"].set_index(["seed", "recipient"]).r2
    rot_r = rot.reset_index()
    rot_r["self_r2"] = [selfr2.loc[(s, r)] for s, r in zip(rot_r.seed, rot_r.recipient)]
    rot_r["retention"] = rot_r.r2 / rot_r.self_r2
    rot_r.to_csv(os.path.join(OUT, "swap_rotation_pairs.csv"), index=False)
    h1["retention_median_all"] = float(rot_r.retention.median())
    h1["retention_median_metric_only"] = float(rot_r[rot_r.pair_type == "metric_only"].retention.median())
    h1["r2_median_metric_only"] = float(rot_r[rot_r.pair_type == "metric_only"].r2.median())
    h1["r2_min_metric_only"] = float(rot_r[rot_r.pair_type == "metric_only"].r2.min())
    h1["n_metric_only_pairs"] = int((rot_r.pair_type == "metric_only").sum())
    h1["self_r2_median"] = float(sw[sw.method == "self"].r2.median())
    S["H1_swap"] = h1

# ---------------- gate ----------------
g = load("gate"); FALLBACK = set()
if g is not None:
    g.to_csv(os.path.join(OUT, "gate_all.csv"), index=False)
    tg = g[g.kind == "target"][["seed", "robot", "readback_median_err", "accepted", "members"]].copy()
    # experiments/main.py falls back to all five candidates when no candidate passes leave-one-out (ERRATA 3)
    loo = g[g.kind == "member_loo"].groupby(["seed", "target"]).accepted.sum().rename("n_candidates_passing_loo")
    tg = tg.join(loo, on=["seed", "robot"])
    tg["ring_fallback_all_candidates"] = tg.n_candidates_passing_loo == 0
    tg.to_csv(os.path.join(OUT, "gate_targets.csv"), index=False)
    S["gate_targets"] = tg.to_dict("records")
    S["gate_fallback_targets"] = [f"seed{a}_{b}" for a, b in tg[tg.ring_fallback_all_candidates][["seed", "robot"]].values]
    FALLBACK = set(S["gate_fallback_targets"])

# ---------------- E3 control ----------------
ct = load("control")
if ct is not None:
    check_unique(ct, ["seed", "target", "condition", "episode"], "control")
    exp = {"keyring_procrustes", "keyring_random_rot", "keyring_shuffled", "keyring_ridge", "keyring_mlp",
           "keyring_ungated_procrustes", "own_labels_full", "own_labels_1000", "own_labels_100", "straight_line_privileged"}
    for (s_, t_), d_ in ct.groupby(["seed", "target"]):
        miss = exp - set(d_.condition)
        if miss:
            raise SystemExit(f"control seed {s_} {t_}: missing conditions {miss}")
        if d_.groupby("condition").size().nunique() != 1:
            raise SystemExit(f"control seed {s_} {t_}: unequal episode counts")
    ct["stratum"] = ct.seed.astype(str) + "_" + ct.target
    summ = ct.groupby(["condition", "deploy"]).agg(success=("success", "mean"), hazard_hit=("hazard_hit", "mean"), n=("success", "size")).reset_index()
    summ.to_csv(os.path.join(OUT, "control_by_condition_deploy.csv"), index=False)
    per_t = ct.groupby(["seed", "target", "condition"]).agg(success=("success", "mean"), hazard_hit=("hazard_hit", "mean"),
                                                            hard_success=("success", lambda x: x[ct.loc[x.index, "hard"]].mean()),
                                                            n=("success", "size")).reset_index()
    per_t.to_csv(os.path.join(OUT, "control_per_target.csv"), index=False)
    dep = ct[ct.deploy]
    h2 = {"n_deploy_target_seeds": int(dep.stratum.nunique())}
    piv = dep.pivot_table(index=["stratum", "episode"], columns="condition", values="success").reset_index()
    strata = piv.stratum.values
    for cond in sorted(dep.condition.unique()):
        h2[f"ci_{cond}"] = boot_mean_ci(piv[cond].values, strata=strata)
        h2[f"hazard_{cond}"] = float(dep[dep.condition == cond].hazard_hit.mean())
    for ctrl in ["keyring_random_rot", "keyring_shuffled", "straight_line_privileged"]:
        h2[f"diff_vs_{ctrl}"] = boot_diff(piv["keyring_procrustes"].values, piv[ctrl].values, strata=strata)
    for other in ["own_labels_100", "own_labels_1000", "own_labels_full", "keyring_ridge", "keyring_mlp", "keyring_ungated_procrustes"]:
        if other in piv:
            h2[f"diff_vs_{other}"] = boot_diff(piv["keyring_procrustes"].values, piv[other].values, strata=strata)
    h2["retention_vs_own_full"] = float(piv["keyring_procrustes"].mean() / piv["own_labels_full"].mean())
    # sensitivity (not pre-registered): drop deploy targets whose ring used the all-candidates fallback
    keep = ~np.array([f"seed{x}" in FALLBACK for x in piv.stratum])
    h2["sensitivity_excluding_fallback_rings"] = dict(
        n_strata=int(pd.Series(strata[keep]).nunique()),
        **{f"diff_vs_{c}": boot_diff(piv["keyring_procrustes"].values[keep], piv[c].values[keep], strata=strata[keep])
           for c in ["keyring_random_rot", "keyring_shuffled", "straight_line_privileged"]}) if keep.sum() else None
    S["H2_control"] = h2
    # H4 descriptive
    S["H4_gate"] = ct[ct.condition == "keyring_procrustes"].groupby("deploy").success.mean().to_dict()
    S["H4_gate"] = {str(k): float(v) for k, v in S["H4_gate"].items()}
    S["H4_gate_per_target"] = per_t[per_t.condition == "keyring_procrustes"][["seed", "target", "success"]].to_dict("records")

# ---------------- E2 heads ----------------
hd = load("heads")
if hd is not None:
    check_unique(hd, ["seed", "target", "source", "method", "n_labels_target"], "heads")
    hd.to_csv(os.path.join(OUT, "heads_all.csv"), index=False)
    ring = hd[hd.source == "keyring"]
    ring.groupby(["method", "deploy"])[["value_r2", "clear_r2", "danger_auc", "success_auc"]].median().reset_index().to_csv(os.path.join(OUT, "heads_ring_by_method.csv"), index=False)
    own = hd[hd.source == "own"]
    own.groupby("n_labels_target")[["value_r2", "clear_r2", "danger_auc", "success_auc"]].median().reset_index().to_csv(os.path.join(OUT, "heads_own_budget_median.csv"), index=False)
    # H3: keyed zero-shot value R2 vs own head with 100 labels, on deploy targets
    kr = ring[(ring.method == "procrustes")].set_index(["seed", "target"])
    o100 = own[own.n_labels_target == 100].set_index(["seed", "target"])
    j = kr[["value_r2", "deploy"]].join(o100[["value_r2"]], rsuffix="_own100")
    jd = j[j.deploy]
    S["H3_headstart"] = dict(wins=int((jd.value_r2 > jd.value_r2_own100).sum()), n=int(len(jd)),
                             keyed_value_r2_median=float(jd.value_r2.median()), own100_value_r2_median=float(jd.value_r2_own100.median()))
    # label-equivalent: smallest own budget whose value R2 >= keyed zero-shot, per deploy target-seed
    eq = []
    for (s, t), row in jd.iterrows():
        o = own[(own.seed == s) & (own.target == t)].sort_values("n_labels_target")
        ok = o[o.value_r2 >= row.value_r2]
        eq.append(dict(seed=s, target=t, keyed_value_r2=row.value_r2, label_equivalent=int(ok.n_labels_target.iloc[0]) if len(ok) else None))
    pd.DataFrame(eq).to_csv(os.path.join(OUT, "label_equivalent.csv"), index=False)
    S["label_equivalent"] = eq
    # single-source vs ring
    single = hd[(hd.source != "keyring") & (hd.source != "own") & (hd.method == "procrustes")]
    single.to_csv(os.path.join(OUT, "heads_single_source_rotation.csv"), index=False)

# ---------------- E4 anchors ----------------
DEP = g[g.kind == "target"][["seed", "robot", "accepted"]].rename(columns={"robot": "target", "accepted": "deploy"}) if g is not None else None
an = load("anchors")
if an is not None:
    an.groupby(["method", "n_anchor"])[["value_r2", "clear_r2"]].median().reset_index().to_csv(os.path.join(OUT, "anchors_median.csv"), index=False)
    # added 14:05 (descriptive): the same medians over targets that pass the gate only
    ad = an.merge(DEP, on=["seed", "target"]); ad = ad[ad.deploy]
    ad.groupby(["method", "n_anchor"])[["value_r2", "clear_r2"]].median().reset_index().to_csv(os.path.join(OUT, "anchors_median_deploy.csv"), index=False)

# ---------------- E6 ring size ----------------
rg = load("ring")
if rg is not None:
    rg["metric_target"] = rg.target.isin(METRIC)
    rg["n_heat_sources"] = rg.sources.apply(lambda s: sum(x in HEAT for x in s.split("+")))
    rg.groupby(["metric_target", "ring_size"]).value_r2.median().reset_index().to_csv(os.path.join(OUT, "ring_size_median.csv"), index=False)
    rg[rg.n_heat_sources == 0].groupby(["metric_target", "ring_size"]).value_r2.median().reset_index().to_csv(os.path.join(OUT, "ring_size_median_metric_sources.csv"), index=False)
    m = rg[rg.metric_target & (rg.n_heat_sources == 0)]
    rho, p = spearmanr(m.ring_size, m.value_r2)
    S["ring_size_spearman_metric_targets_metric_sources"] = dict(rho=float(rho), p=float(p), n=int(len(m)))

# ---------------- E7 finetune ----------------
ft = load("finetune")
if ft is not None:
    ft.groupby(["head", "method", "n_labels_target"]).r2.median().reset_index().to_csv(os.path.join(OUT, "finetune_median.csv"), index=False)
    # added 14:05 (descriptive): targets that pass the gate only
    fd = ft.merge(DEP, on=["seed", "target"]); fd = fd[fd.deploy]
    fd.groupby(["head", "method", "n_labels_target"]).r2.median().reset_index().to_csv(os.path.join(OUT, "finetune_median_deploy.csv"), index=False)
    S["finetune_deploy_n_target_seeds"] = int(fd[["seed", "target"]].drop_duplicates().shape[0])

json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
print(json.dumps(S, indent=1, default=float)[:6000])
