"""Section 4.4, replication of the recipe ablation on fresh seeds (addendum C, Antioch)."""
from lib import claim, A, Fact, pct

F = "analysis/ablation/recipe_fresh_seeds.csv"
ORIG = ["code/experiments/ablation_swap.py::key = fit_key(kind, Zfit[d], Zfit[r], np.random.default_rng(seed))",
        "code/experiments/analyze_extra.py::if what == \"ablation\":"]
C = lambda ev, r, c: ev.cell(F, {"recipe": r}, c)


@claim("abl-design", "~Replication on fresh seeds (pre-registered", "Ablation design and environment", origin=ORIG)
def _(ev):
    cfg = "runs/20261205-033455/config.json"
    return [("on seeds |5| and 6", ev.js(cfg, "config", "seeds")[0]), ("seeds 5 and |6|", ev.js(cfg, "config", "seeds")[1]),
            ("(|60| pair-seeds per recipe)", C(ev, "v2", "n_pairs")),
            ("(Python |3.12|", ev.js(cfg, "env", "python")[:4]), ("torch |2.11|)", ev.js(cfg, "config", "torch")[:4]),
            ("one Antioch cloud session", Fact(ev.js(cfg, "config", "compute") == "antioch", "config compute = antioch")),
            ]


@claim("abl-header", "~Recipe (seeds 5 and 6, 60 pair-seeds)", "Table header")
def _(ev):
    return [("(seeds |5| and 6", 5), ("5 and |6|,", 6), ("|60| pair-seeds)", C(ev, "v1", "n_pairs")), ("R² ≥ |0.9|", 0.9)]


def row(lab, rec, i):
    @claim(f"abl-row{i}", "~" + lab + " |", f"Ablation row {rec}", origin=ORIG)
    def _(ev):
        f2 = lambda x: f"{x:.2f}"
        out = [(f2(C(ev, rec, c)), C(ev, rec, c)) for c in ["rot_r2_median", "rot_r2_median_metric_pairs", "rot_r2_median_heat_pairs"]]
        sh = C(ev, rec, "share_pairs_r2_ge_0_9"); out.append((f"{100 * sh:.0f}%", pct(sh)))
        return out
for i, (lab, rec) in enumerate([("Plain world model", "plain"), ("v1 recipe", "v1"), ("v2 recipe", "v2")]):
    row(lab, rec, i)
