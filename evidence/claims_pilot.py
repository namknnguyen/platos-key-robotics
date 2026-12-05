"""Section 4.4: pilot recipe progression (development seed 0, exploratory)."""
from lib import claim, A, Fact

F = "analysis/pilot/recipe_progression.csv"
ORIG = ["code/experiments/pilot_swap.py::pred = head_np(probes[r], key(Ztest[d]))",
        "code/experiments/analyze_pilot.py::rot_r2_median=r.r2.median()"]
ROWS = {"1. Plain world model": "1 plain (32-d latent, play whitening)",
        "2. + split world": "2 + split world/body latent",
        "2b. Split, without": "2b split, no isotropy term",
        "3. + sensor-group-balanced": "3 + sensor-group-balanced loss",
        "3b. Same, 6-d": "3b same, 6-d world latent",
        "4. + calibration whitening": "4 + calibration whitening (v1 recipe)",
        "5. + per-stream encoders": "5 + per-stream encoders (v2 recipe)"}
COLS = ["rot_r2_median", "rot_r2_median_metric_pairs", "rot_r2_median_heat_pairs", "random_rot_r2_median"]


def row_claim(label, recipe, i):
    @claim(f"pilot-row{i}", "~" + label, f"Pilot swap test, recipe step '{recipe}': rotation R² medians and random-rotation control", origin=ORIG)
    def _(ev):
        vals = [ev.cell(F, {"recipe": recipe}, c) for c in COLS]
        return [(f"{v:.2f}".replace("-", "−"), v) for v in vals]

for i, (lab, rec) in enumerate(ROWS.items()):
    row_claim(lab, rec, i)


@claim("pilot-design", "~development seed 0, whose results", "Pilot design: 30 ordered pairs, 512 fit poses, 1,000 test poses; 12 metric-only and 18 heat-map pairs",
       origin=["code/experiments/pilot_swap.py::cal_fit = calibration_set(512, seed=111)"])
def _(ev):
    n = ev.cell(F, {"recipe": "5 + per-stream encoders (v2 recipe)"}, "n_pairs")
    return [("seed |0|,", ev.lit("code/experiments/pilot_swap.py", "SEED = 0")),
            ("(|30| ordered robot pairs)", n),
            ("on |512| calibration", ev.lit("code/experiments/pilot_swap.py", "calibration_set(512", value=512)),
            ("for |1,000| other", ev.lit("code/experiments/pilot_swap.py", "calibration_set(1000", value=1000))]


@claim("pilot-header", "~Rotation R², median (all 30 pairs)", "Table header: pair counts (30 = 6×5 ordered pairs; 12 among the four metric-sensor robots; 18 involve C4 or E3)")
def _(ev):
    d = ev.csv("runs/_pilot/swap_z32_iso1.0_st3000_split1_zw8_bal1_cw1_streams2.csv")
    r = d[d.kind == "procrustes"]; heat = r.donor.isin(["C4", "E3"]) | r.recip.isin(["C4", "E3"])
    ev.show(f"pairs {len(r)}, metric-only {int((~heat).sum())}, involving heat-map {int(heat.sum())}")
    return [("(all |30| pairs)", len(r)), ("metric-sensor robots (|12|)", int((~heat).sum())), ("heat-map robot (|18|)", int(heat.sum()))]


@claim("pilot-narrative", "~Two steps helped one kind", "Pilot narrative: values from the recipe table and the keyed end-effector error column", origin=ORIG)
def _(ev):
    c = lambda r, col: ev.cell(F, {"recipe": r}, col)
    P, S, B, W, V = ("1 plain (32-d latent, play whitening)", "2 + split world/body latent", "3 + sensor-group-balanced loss",
                     "4 + calibration whitening (v1 recipe)", "5 + per-stream encoders (v2 recipe)")
    return [("from |0.77| to 0.95", c(P, "rot_r2_median_metric_pairs")), ("0.77 to |0.95|", c(S, "rot_r2_median_metric_pairs")),
            ("(median |−5.26|)", c(S, "rot_r2_median_heat_pairs")),
            ("from |0.25| to 0.55", c(P, "rot_err_ee_median")),
            ("0.25 to |0.55|", c(S, "rot_err_ee_median")),
            ("metric-sensor pairs to |0.97|", c(W, "rot_r2_median_metric_pairs")),
            ("heat-map pairs from |0.80| to", c(B, "rot_r2_median_heat_pairs")), ("0.80 to |0.53|", c(W, "rot_r2_median_heat_pairs")),
            ("heat-map pairs to |0.94|", c(V, "rot_r2_median_heat_pairs")), ("pairs at |0.97|", c(V, "rot_r2_median_metric_pairs")),
            ("error to |0.02|", c(V, "rot_err_ee_median"))]
