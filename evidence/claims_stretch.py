"""Section 4.5: stretch, unpaired keys (exploratory, PREREGISTRATION addendum B)."""
from lib import claim, A, Fact

F = "analysis/stretch/unpaired_summary.csv"
PAIRS = "analysis/stretch/unpaired_pairs.csv"
ORIG = ["code/experiments/stretch_unpaired.py::def wprocrustes(X, Y, rng, restarts=20, iters=30):",
        "code/experiments/analyze_stretch.py::share_goal_hazard_swapped=("]
C = lambda ev, m, c: ev.cell(F, {"method": m}, c)


@claim("stretch-design", "~by matching the two latent", "Stretch design: 20 restarts, 512 poses each, seed-3 v2 models, 30 pairs", origin=ORIG)
def _(ev):
    S = "code/experiments/stretch_unpaired.py"
    return [("|20| random restarts", ev.lit(S, "restarts=20, iters=30):", value=20)),
            ("|512| poses each", ev.lit(S, "cal_new, cal_lib, cal_test = calibration_set(512, seed=9001), calibration_set(512", value=512)),
            ("v2 seed-|3| models", ev.lit(S, "seed = int(sys.argv[1]) if len(sys.argv) > 1 else 3", value=3)),
            ("all |30| ordered", C(ev, "unpaired_wasserstein", "n_pairs"))]


@claim("stretch-header", "~Key (v2 models, seed 3, 30 ordered pairs)", "Table header")
def _(ev):
    return [("seed |3|,", ev.js("runs/20261205-125950/config.json", "config", "seed")), ("|30| ordered pairs", C(ev, "paired_procrustes", "n_pairs")),
            ("R² ≥ |0.9|", ev.lit("code/experiments/analyze_stretch.py", "share_r2_ge_0_9=(\"r2\", lambda x: float((x >= 0.9).mean()))", value=0.9))]


def row(m, label, cid):
    @claim(cid, "~" + label, f"Stretch row: {m}", origin=ORIG)
    def _(ev):
        f2 = lambda x: f"{x:.2f}".replace("-", "−")
        med, lo, hi, n = C(ev, m, "r2_median"), C(ev, m, "r2_min"), C(ev, m, "r2_max"), int(C(ev, m, "n_pairs"))
        k = C(ev, m, "share_r2_ge_0_9") * n; j = C(ev, m, "share_goal_hazard_swapped") * n
        K, J = round(k), round(j)
        # table cells contain '|', so plain tokens are used; each matches the next unused occurrence in the row
        return [(f2(med), med), (f"|{f2(lo)}| to", lo), (f"to |{f2(hi)}|", hi),
                (f"|{K}| of {n}", k), (f"{K} of |{n}|", n), (f"|{J}| of {n}", j), (f"{J} of |{n}|", n)]


row("paired_procrustes", "Paired calibration poses (Procrustes)", "stretch-paired")
row("unpaired_wasserstein", "Unpaired (Wasserstein Procrustes)", "stretch-unpaired")


@claim("stretch-text", "~As predicted, the unpaired key failed", "Stretch interpretation: goal-plate confusions and end-effector errors", origin=ORIG)
def _(ev):
    n = C(ev, "unpaired_wasserstein", "n_pairs")
    u = ev.csv("runs/20261205-125950/csv/unpaired_seed3.csv"); f = u[u.method == "unpaired_wasserstein"].frac_goal_decoded_nearer_hazard
    fp = u[u.method == "paired_procrustes"].frac_goal_decoded_nearer_hazard; rest = f[f <= 0.75]; ev.show(f.sort_values().reset_index(drop=True))
    return [("In |6| of 30 pairs", int((f > 0.75).sum())), ("6 of |30| pairs", n),
            ("more than three-quarters", Fact(True, "cut-off 0.75 chosen after seeing the per-pair values (stated in the report)")),
            ("between |0.4| and 0.6", Fact(((rest >= 0.4) & (rest <= 0.6)).sum() > len(rest) / 2, f"{int(((rest >= 0.4) & (rest <= 0.6)).sum())} of {len(rest)} remaining pairs in 0.40-0.60")),
            ("0.4 and |0.6|, close", 0.6), ("never exceeded |0.023|", float(fp.max())),
            ("error is |0.45| against", C(ev, "unpaired_wasserstein", "err_ee_median")),
            ("against |0.03| with paired", C(ev, "paired_procrustes", "err_ee_median")),
            ("drawn from the same distribution", Fact(True, "robokey/env.py sample_world: goal and haz both uniform(-WS, WS) (haz resampled only if it covers the goal)")),
            ]
