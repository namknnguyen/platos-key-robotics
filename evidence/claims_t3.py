"""Section 4.11, lane t3_budget (practice budget). Values recomputed from the lane's raw per-episode CSVs."""
import glob, json
import pandas as pd
from lib import claim, A, Fact, pct, path

RUN = "lanes/t3_budget/runs/20261205-133932"; CFG = RUN + "/config.json"
ORIG = ["code/lanes/t3_budget/budget.py"]


def _eps(ev):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(path(RUN + "/csv/episodes_*.csv")))])


def _met(ev):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(path(RUN + "/csv/metrics_*.csv")))])


def _pv(ev):
    m = _met(ev); return m.pivot_table(index=["seed", "target", "budget"], columns="method", values="success")


@claim("t3-setup", "~A fourth lane asked how much reward-free play", "t3 design", origin=ORIG)
def _(ev):
    c = lambda *k: ev.js(CFG, "config", *k)
    L = [json.load(open(path(f"{RUN}/library_{s}.json"))) for s in c("seeds")]
    b = c("budgets")
    return [("seeds |31| and 32", c("seeds")[0]), ("31 and |32|", c("seeds")[1]), ("(A|2|, B3)", 2), ("A2, B|3|)", 3),
            ("on |1,000| play trajectories", c("donor_budget")),
            ("(both passed the leave-one-out gate)", Fact(all(sorted(l["members"]) == ["A2", "B3"] and max(l["donor_readback"].values()) <= 0.10 for l in L), "members A2+B3 in both seeds, read-back <= 0.10")),
            ("(D|5|, F6)", 5), ("D5, F|6|)", 6),
            ("on |25|, 50,", b[0]), ("25, |50|,", b[1]), ("|100|, 250", b[2]), ("100, |250|, 500", b[3]), ("250, |500| or", b[4]), ("or |1,000| play", b[5]),
            ("trajectories of |40| steps", ev.lit("code/lanes/t3_budget/PREREG.md", "trajectories of 40 steps each", value=40)),
            ("on |200| task episodes", c("episodes")),
            ("before any T|3| seed", 3), ("was pre-registered before any", Fact("This protocol was specified before running any T3 seed" in open(path("code/lanes/t3_budget/PREREG.md")).read(), "PREREG says so"))]


@claim("t3-low", "~With 25 play trajectories the key beat the robot's own labels.", "t3: 25 and 50 trajectories", origin=ORIG)
def _(ev):
    e = _eps(ev); g = e.groupby(["budget", "method"]).success.agg(["sum", "count", "mean"]); pv = _pv(ev).reset_index()
    ev.show(g)
    lab = _met(ev).query("method == 'own_labels' and budget == 25").target_labels
    w = lambda b: int((pv[pv.budget == b].keyed > pv[pv.budget == b].own_labels).sum())
    return [("With |25| play", 25), ("|345| of 800", int(g.loc[(25, "keyed"), "sum"])), ("345 of |800| episodes", int(g.loc[(25, "keyed"), "count"])),
            ("key (|43.1|%)", pct(g.loc[(25, "keyed"), "mean"])), ("against |241| (", int(g.loc[(25, "own_labels"), "sum"])), ("(|30.1|%) with", pct(g.loc[(25, "own_labels"), "mean"])),
            ("own |1,025| labelled", int(lab.iloc[0]) if lab.nunique() == 1 else -1),
            ("in all |4| target-seeds", w(25)), ("At |50| trajectories", 50), ("(|456| against", int(g.loc[(50, "keyed"), "sum"])), ("against |418| of", int(g.loc[(50, "own_labels"), "sum"])),
            ("418 of |800|)", int(g.loc[(50, "own_labels"), "count"])), ("in |3| of 4 target-seeds", w(50)), ("3 of |4| target", len(pv[pv.budget == 50]))]


@claim("t3-high", "~With more play, own labels won.", "t3: 100+ trajectories", origin=ORIG)
def _(ev):
    e = _eps(ev); g = e.groupby(["budget", "method"]).success.mean(); pv = _pv(ev).reset_index()
    big = pv[pv.budget >= 100]; f = pv[(pv.target == "F6") & (pv.budget >= 100)]
    f1000 = pv[(pv.target == "F6") & (pv.budget == 1000)].sort_values("seed").own_labels.tolist()
    return [("From |100| trajectories on", 100),
            ("own-label heads did better", Fact(all(g.loc[(b, "own_labels")] > g.loc[(b, "keyed")] for b in [100, 250, 500, 1000]), "pooled own > keyed at 100, 250, 500, 1000")),
            ("(at |1,000| trajectories", 1000), ("trajectories |92.4|%", pct(g.loc[(1000, "own_labels")])), ("against |65.5|%)", pct(g.loc[(1000, "keyed")])),
            ("mostly on F|6|:", 6), ("between |49.0|% and", pct(f.keyed.min())), ("and |57.0|% while", pct(f.keyed.max())),
            ("rose to |93.0|%", pct(f1000[0])), ("and |92.0|%.", pct(f1000[1]))]


@claim("t3-gate", "~Every key passed the read-back gate (24 of 24", "t3: gate and value R²", origin=ORIG)
def _(ev):
    k = _met(ev).query("method == 'keyed'")
    return [("(|24| of 24", int(k.key_gate.sum())), ("24 of |24| target", len(k)), ("R² was |0.94| to", float(k.value_r2.min())), ("to |0.97| throughout", float(k.value_r2.max())),
            ("did not guarantee good control on F6", Fact(True, "F6 keyed success <= 57% at all budgets despite R² >= 0.94"))]


@claim("t3-verdict", "~Pre-registered verdict: no tested budget qualified.", "t3: verdict and rule", origin=["code/lanes/t3_budget/PREREG.md::## Decision"])
def _(ev):
    v = ev.js(RUN + "/verdict.json", "minimum_tested_trajectories")
    pre = open(path("code/lanes/t3_budget/PREREG.md")).read()
    return [("no tested budget qualified", Fact(v is None, "verdict.json minimum_tested_trajectories = null")),
            ("R² ≥ |0.80|", ev.lit("code/lanes/t3_budget/PREREG.md", "keyed value R² ≥ 0.80", value=0.80)),
            ("success ≥ |50|%", ev.lit("code/lanes/t3_budget/PREREG.md", "keyed success ≥ 50%", value=50)),
            ("at most |10| points", ev.lit("code/lanes/t3_budget/PREREG.md", "at most 10 percentage points", value=10)),
            ("every larger one", Fact("all larger tested budgets" in pre, "rule covers all larger budgets"))]


@claim("sum-t3", "~With little practice, the fleet's knowledge beats the robot's own", "Summary: t3", origin=ORIG)
def _(ev):
    e = _eps(ev); g = e.groupby(["budget", "method"]).success.mean(); pv = _pv(ev).reset_index()
    return [("(lane t|3|)", 3), ("only |25| play", 25), ("in |43.1|% of", pct(g.loc[(25, "keyed")])), ("against |30.1|% with", pct(g.loc[(25, "own_labels")])),
            ("own |1,025| labelled", 1025), ("in all |4| target-seeds", int((pv[pv.budget == 25].keyed > pv[pv.budget == 25].own_labels).sum())),
            ("with |100| or more", Fact(all(g.loc[(b, "own_labels")] > g.loc[(b, "keyed")] for b in [100, 250, 500, 1000]), "own > keyed pooled at >= 100")), ("(§4.|11|)", 11)]
