"""Section 4.3: exploratory comparisons across v1 and v2."""
from lib import claim, A, Fact, pct
from res_helpers import MAIN, SWAP, summ, control_row

FT = ["code/experiments/main.py::# ---------------- E7 head start: keyed init + N labels vs scratch", "code/experiments/analyze.py::# added 14:05 (descriptive): targets that pass the gate only"]
AN = ["code/experiments/main.py::# ---------------- E4 anchor-count curve ----------------"]
RG = ["code/experiments/main.py::# ---------------- E6 keyring size ----------------", "code/experiments/analyze.py::rho, p = spearmanr(m.ring_size, m.value_r2)"]


@claim("ex-key", "~Which key?", "Key types: swap R² and task success, v1 and v2", origin=SWAP + MAIN)
def _(ev):
    sw = lambda t, m: ev.cell(f"analysis/{t}/swap_by_method.csv", {"method": m}, "r2_median")
    cs = lambda t, c: pct(control_row(ev, t, c)[0])
    return [("same |512| calibration", ev.js("runs/20261205-121047/config.json", "config", "n_fit")),
            ("median |0.99| (v1)", sw("v1", "mlp")), ("and |1.00| (v2)", sw("v2", "mlp")),
            ("against |0.75| and", sw("v1", "procrustes")), ("0.75 and |0.96| for the rotation", sw("v2", "procrustes")),
            ("and |0.82| and", sw("v1", "ridge")), ("0.82 and |0.97| for ridge", sw("v2", "ridge")),
            ("task success |84.8|% and", cs("v1", "keyring_mlp")), ("and |90.5|%,", cs("v2", "keyring_mlp")),
            ("against |61.8|% and", cs("v1", "keyring_procrustes")), ("and |67.1|% for the rotation", cs("v2", "keyring_procrustes")),
            ("(table in §|4.1|)", Fact(True, "section number"))]


@claim("ex-gate", "~Gating matters when some robots", "Gate ablation v1", origin=MAIN)
def _(ev):
    g, gh = control_row(ev, "v1", "keyring_procrustes"); u, uh = control_row(ev, "v1", "keyring_ungated_procrustes")
    return [("from |61.8|% to", pct(g)), ("to |24.0|%", pct(u)), ("from |14.4|% to", pct(gh)), ("to |50.8|% on", pct(uh))]


def ft_row(n, i):
    import pandas as _pd, os as _os
    _f = _pd.read_csv(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "analysis", "v1", "finetune_median_deploy.csv"))
    _v = float(_f[(_f["head"] == "v") & (_f.method == "scratch") & (_f.n_labels_target == n)].r2.iloc[0])
    @claim(f"ex-ft{i}", f"~{n:,} | {_v:.2f} |", f"Fine-tune row, {n} labels (value head, deploy targets)", origin=FT)
    def _(ev):
        out = [(f"|{n:,}| |", n)]
        for t in ["v1", "v2"]:
            for m in ["scratch", "keyed_zeroshot", "keyed_finetune"]:
                v = ev.cell(f"analysis/{t}/finetune_median_deploy.csv", {"head": "v", "method": m, "n_labels_target": n}, "r2")
                out.append((f"{v:.2f}", v))
        return out
for i, n in enumerate([30, 100, 300, 1000]):
    ft_row(n, i)


@claim("ex-ft-text", "~With 30 labels the keyed head", "Fine-tune reading", origin=FT)
def _(ev):
    c = lambda t, m, n: ev.cell(f"analysis/{t}/finetune_median_deploy.csv", {"head": "v", "method": m, "n_labels_target": n}, "r2")
    ahead = all(min(c(t, "keyed_zeroshot", 30), c(t, "keyed_finetune", 30)) > c(t, "scratch", 30) + 0.25 for t in ["v1", "v2"])
    c1 = c("v1", "scratch", 100) >= c("v1", "keyed_zeroshot", 100)
    c2 = c("v2", "scratch", 100) < c("v2", "keyed_zeroshot", 100) and c("v2", "scratch", 300) >= c("v2", "keyed_zeroshot", 300)
    return [("With |30| labels", 30), ("far ahead of training from scratch", Fact(ahead, "keyed (both) > scratch + 0.25 at 30 labels, v1 and v2")),
            ("keyed head by |100| labels in v1", Fact(c1, f"v1 at 100 labels: scratch {c('v1', 'scratch', 100):.3f} >= keyed {c('v1', 'keyed_zeroshot', 100):.3f}")),
            ("by |300| in v2", Fact(c2, f"v2: scratch {c('v2', 'scratch', 100):.3f} < keyed at 100; {c('v2', 'scratch', 300):.3f} >= {c('v2', 'keyed_zeroshot', 300):.3f} at 300")),
            ("on |30| labels slightly", 30), ("(|0.92| against", c("v2", "keyed_finetune", 30)), ("against |0.96| with no labels", c("v2", "keyed_zeroshot", 30))]


@claim("ex-anchors", "~How many calibration poses?", "Anchor curve (rotation, deploy targets)", origin=AN)
def _(ev):
    a = lambda t, n: ev.cell(f"analysis/{t}/anchors_median_deploy.csv", {"method": "procrustes", "n_anchor": n}, "value_r2")
    return [("|0.13| / 0.47 with 8", a("v1", 8)), ("0.13 / |0.47| with 8", a("v2", 8)), ("with |8|", 8), ("|0.78| / 0.87", a("v1", 16)), ("0.78 / |0.87| with 16", a("v2", 16)), ("with |16|", 16),
            ("|0.86| / 0.91", a("v1", 32)), ("0.86 / |0.91| with 32", a("v2", 32)), ("with |32|", 32),
            ("|0.92| / 0.93", a("v1", 512)), ("0.92 / |0.93| with 512", a("v2", 512)), ("with |512|", 512),
            ("(ERRATA |4|)", Fact(True, "ERRATA item number"))]


@claim("ex-ring", "~Bigger rings?", "Ring size Spearman, v1 and v2", origin=RG)
def _(ev):
    k = "ring_size_spearman_metric_targets_metric_sources"
    return [("ρ = |0.35|", summ(ev, "v1", k, "rho")), ("p = |0.009|", summ(ev, "v1", k, "p")), ("|56| rings", summ(ev, "v1", k, "n")),
            ("ρ = |0.22|", summ(ev, "v2", k, "rho")), ("p = |0.10|)", summ(ev, "v2", k, "p"))]
