"""Section 4.13, lane t2_rl (keyed reward shaping for PPO). Values recomputed from the lane's raw per-episode CSVs
(final checkpoint, env_steps == 131072) of the six evaluation runs listed in lanes/t2_rl/analysis/paired.csv."""
import pandas as pd
from lib import claim, A, Fact, pct, path

L = "lanes/t2_rl"; ORIG = ["code/lanes/t2_rl/ppo.py", "code/lanes/t2_rl/fleet.py"]


def _pairs(ev):
    return pd.read_csv(path(L + "/analysis/paired.csv"))


def _final(ev):
    P = _pairs(ev); out = []
    for _, r in P.iterrows():
        for v in ["scratch", "keyed", "random", "own"]:
            e = pd.read_csv(path(f"{L}/runs/{r.evaluation_run}/csv/episodes_{v}.csv"))
            out.append(e[e.env_steps == e.env_steps.max()])
    f = pd.concat(out); ev.show(f.groupby(["target", "variant"])[["success", "hazard_hit"]].agg(["sum", "count"]))
    return f


@claim("t2-setup", "~A fifth lane asked whether the fleet's keyed knowledge", "t2 design", origin=ORIG)
def _(ev):
    f = _final(ev); P = _pairs(ev)
    steps = int(f.env_steps.max()); n = f.groupby(["target", "seed", "variant"]).size()
    return [("for |131,072| environment steps", steps), ("seeds |21| to 23", int(P.seed.min())), ("21 to |23|", int(P.seed.max())),
            ("|128| held-out episodes", int(n.min()) if n.nunique() == 1 else -1),
            ("Arms D|5|", 5), ("and B|3|, seeds", 3), ("from A|2|", 2), ("after the |15|:45 results", ev.lit("code/lanes/t2_rl/RESULTS.md", "after the 15:45 AEDT results freeze", value=15)),
            ("after the 15:|45| results", ev.lit("code/lanes/t2_rl/RESULTS.md", "after the 15:45 AEDT results freeze", value=45)),
            ("passed the read-back gate", Fact(bool(P.accepted.all() and (P.readback <= 0.10).all()), "all 6 target-seeds accepted, read-back <= 0.10")),
            ("(read-back |0.027| to", round(P.readback.min(), 3)), ("to |0.066|)", round(P.readback.max(), 3))]


@claim("t2-d5", "~D5 (pre-registered): keyed shaping met the criterion", "t2: D5 result", origin=ORIG)
def _(ev):
    f = _final(ev).query("target == 'D5'"); g = f.groupby("variant")[["success", "hazard_hit"]].sum(); n = f.groupby("variant").size()
    per = f.groupby(["seed", "variant"]).success.sum().unstack()
    return [("on all |3| seeds", int((per.keyed > per.scratch).sum())), ("|14| of 384", int(g.loc["keyed", "success"])), ("14 of |384|", int(n["keyed"])),
            ("(|3.6|%)", pct(g.loc["keyed", "success"] / n["keyed"])), ("against |2| (", int(g.loc["scratch", "success"])),
            ("(|0.5|%) for scratch", pct(g.loc["scratch", "success"] / n["scratch"])),
            ("random key |3|,", int(g.loc["random", "success"])), ("own labels |16|.", int(g.loc["own", "success"])),
            ("plate in |94| episodes", int(g.loc["keyed", "hazard_hit"])), ("against |24| for scratch", int(g.loc["scratch", "hazard_hit"])),
            ("two-of-|three| criterion", Fact(int((per.keyed > per.scratch).sum()) >= 2, "keyed > scratch on >= 2 of 3 seeds"))]


@claim("t2-b3", "~B3 (exploratory extension): no advantage.", "t2: B3 result", origin=ORIG)
def _(ev):
    f = _final(ev).query("target == 'B3'"); g = f.groupby("variant")[["success", "hazard_hit"]].sum(); n = f.groupby("variant").size()
    return [("Keyed |3| of 384", int(g.loc["keyed", "success"])), ("3 of |384|", int(n["keyed"])), ("random key |3|,", int(g.loc["random", "success"])),
            ("scratch |2|,", int(g.loc["scratch", "success"])), ("own labels |6|;", int(g.loc["own", "success"])),
            ("contacts |78| keyed", int(g.loc["keyed", "hazard_hit"])), ("against |28| for scratch", int(g.loc["scratch", "hazard_hit"]))]


@claim("t2-limit", "~No variant came near 80% safe success", "t2: scope", origin=ORIG)
def _(ev):
    f = _final(ev); mx = f.groupby(["target", "seed", "variant"]).success.mean().max()
    return [("near |80|% safe", Fact(mx < 0.8, f"best final safe-success rate {mx:.3f}")), ("The F|6| extension", 6)]
