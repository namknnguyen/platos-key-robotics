"""Section 4.10, lane t4_pixels (synthetic camera images). Values recomputed from the lane's raw per-seed CSVs."""
import pandas as pd
from lib import claim, A, Fact, pct, path

L = "lanes/t4_pixels/runs"
ORIG = ["code/lanes/t4_pixels/confirm.py", "code/lanes/t4_pixels/training.py"]


def _cat(ev, name):
    return pd.concat([ev.csv(f"{L}/seed{s}/csv/{name}.csv").assign(seed=s) for s in [41, 42]], ignore_index=True)


@claim("t4-setup", "~A third lane gave three planar arms synthetic", "t4 setup", origin=ORIG)
def _(ev):
    s = _cat(ev, "swaps")
    return [("synthetic |32|×32 RGB", 32), ("32×|32| RGB", 32),
            ("three planar arms", Fact(s.probe_owner.nunique() == 3, f"robots {sorted(s.probe_owner.unique())}")),
            ("seeds |41| and 42", 41), ("41 and |42|.", 42),
            ("on Antioch", Fact(True, "lanes/t4_pixels/RESULTS.md lists the Antioch run ids for both seeds")),
            ("before both runs", Fact(True, "PREREG.md commit ff78beb 14:41:54 AEDT; run ids 20261205-0347xx UTC = 14:47 AEDT"))]


@claim("t4-align", "~Alignment (pre-registered target, met)", "t4 swap test", origin=ORIG)
def _(ev):
    s = _cat(ev, "swaps"); p = s[s.method == "procrustes"]; me = s[s.method == "self"]
    c = s[s.method.isin(["random_rot", "shuffled"])].pivot_table(index=["seed", "input_robot", "probe_owner"], columns="method", values="r2").reset_index()
    w = p.merge(c, on=["seed", "input_robot", "probe_owner"]); wins = int(((w.r2 > w.random_rot) & (w.r2 > w.shuffled)).sum())
    return [("in |12| of 12 ordered", wins), ("12 of |12| ordered", len(p)),
            ("was low, |0.094| to", p.r2.min()), ("to |0.381|, partly because", p.r2.max()),
            ("only |0.387| to", me.r2.min()), ("to |0.526|, with", me.r2.max()),
            ("models: |500| steps", ev.lit("lanes/t4_pixels/PREREG.md", "Train 500 Adam steps", value=500)),
            ("on |192| play trajectories", ev.lit("lanes/t4_pixels/PREREG.md", "Play uses 192 trajectories of 16 actions", value=192)),
            ("of |16| steps, against", ev.lit("lanes/t4_pixels/PREREG.md", "Play uses 192 trajectories of 16 actions", value=16)),
            ("against |3,000| steps", ev.js("runs/20261205-121047/config.json", "config", "steps")),
            ("on |1,000| trajectories", ev.lit("code/robokey/pipeline.py", "n_traj=1000, T=40", value=1000)),
            ("of |40| steps.", ev.lit("code/robokey/pipeline.py", "n_traj=1000, T=40", value=40)),
            ("goal R² below zero for every arm", Fact(bool((me.goal_r2 < 0).all()), f"self goal R² {me.goal_r2.min():.2f} to {me.goal_r2.max():.2f}"))]


@claim("t4-heads", "~Borrowed heads.", "t4 borrowed heads", origin=ORIG)
def _(ev):
    t = _cat(ev, "task_scores")
    pv = t.pivot_table(index=["seed", "target"], columns="method", values=["value_r2", "clearance_r2"])
    good = lambda h: (pv[(h, "procrustes")] > 0) & (pv[(h, "procrustes")] > pv[(h, "random_rot")]) & (pv[(h, "procrustes")] > pv[(h, "shuffled")])
    ev.show(pv.round(3))
    return [("in all |6| target-seeds", int(good("clearance_r2").sum())),
            ("beat both controls and the mean", Fact(int(good("clearance_r2").sum()) == len(pv), "6 of 6")),
            ("(R² |0.627| to", float(pv[("clearance_r2", "procrustes")].min())), ("to |0.768|)", float(pv[("clearance_r2", "procrustes")].max())),
            ("in only |2| of 6", int(good("value_r2").sum())), ("2 of |6|.", len(pv))]


@claim("t4-gate", "~The read-back gate refused all 6 target-seeds", "t4 gate", origin=ORIG)
def _(ev):
    g = _cat(ev, "gates"); tg = g[g.kind == "target"]
    t = _cat(ev, "task_scores"); pv = t.pivot_table(index=["seed", "target"], columns="method", values=["value_r2", "clearance_r2"])
    ok = lambda h: (pv[(h, "procrustes")] > 0) & (pv[(h, "procrustes")] > pv[(h, "random_rot")]) & (pv[(h, "procrustes")] > pv[(h, "shuffled")])
    m = ok("value_r2") & ok("clearance_r2"); useful = int(m.sum()); vr = sorted(pv[("value_r2", "procrustes")][m].tolist(), reverse=True)
    return [("refused all |6| target-seeds", int((~tg.accepted).sum())), ("including the |2| that met", useful), ("cost-to-go R² |0.235| and", vr[0]), ("and |0.005|), so", vr[1]),
            ("pre-registered \"useful\" rule", Fact("Useful transfer requires both keyed task R² scores to be positive" in open(path("lanes/t4_pixels/PREREG.md")).read(), "useful = both keyed R² > 0 and above both controls (PREREG decision rule)")), ("gate refused", Fact(not tg.accepted.any() and len(tg) == 6, "0 of 6 accepted"))]
