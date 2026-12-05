"""Section 4.2: recipe v2 (per-stream encoders), seeds 3 and 4 (analysis/v2/)."""
from lib import claim, A, Fact, pct
from res_helpers import MAIN, SWAP, GATE, HEADS, summ, control_row

T = "v2"


@claim("v2-h1", "~H1, v2 (swap test)", "H1 v2: sign tests; every pair ≥ 0.9; heat-map pairs vs v1", origin=SWAP)
def _(ev):
    w = summ(ev, T, "H1_swap", "random_rot", "wins"); w2 = summ(ev, T, "H1_swap", "shuffled", "wins"); n = summ(ev, T, "H1_swap", "random_rot", "n")
    r = ev.csv(f"analysis/{T}/swap_rotation_pairs.csv")
    F = f"analysis/{T}/swap_by_method_pairtype.csv"; F1 = "analysis/v1/swap_by_method_pairtype.csv"
    return [("|60| of 60 pair-seeds each", Fact(w == w2 == 60, f"wins {w}, {w2}")), ("60 of |60| pair-seeds each", n),
            ("p = |8.7e-19|", summ(ev, T, "H1_swap", "random_rot", "p_sign_one_sided")),
            ("Every one of the |60| pair-seeds", Fact(len(r) == 60 and (r.r2 >= 0.9).all(), f"{int((r.r2 >= 0.9).sum())} of {len(r)} pairs with R² ≥ 0.9")),
            ("R² ≥ |0.9|", 0.9), ("(minimum |0.92|)", r.r2.min()),
            ("median |0.96| (v1", ev.cell(F, {"method": "procrustes", "pair_type": "involves_heat"}, "r2_median")),
            ("(v1: |0.56|)", ev.cell(F1, {"method": "procrustes", "pair_type": "involves_heat"}, "r2_median")),
            ("against |0.97| between", ev.cell(F, {"method": "procrustes", "pair_type": "metric_only"}, "r2_median"))]


@claim("v2-gate", "~Gate, v2.", "Gate v2: all candidates pass leave-one-out; all targets deployed", origin=GATE)
def _(ev):
    g = ev.csv(f"analysis/{T}/gate_targets.csv"); ev.show(g)
    return [("All five candidates joined every ring", Fact((g.n_candidates_passing_loo == 5).all() and not g.ring_fallback_all_candidates.any(), "n_candidates_passing_loo = 5 for every target-seed")),
            ("all |12| target-seeds", Fact(len(g) == 12 and g.accepted.all(), f"{int(g.accepted.sum())} of {len(g)} deployed")),
            ("(read-back |0.035|–0.079)", g.readback_median_err.min()), ("0.035–|0.079|)", g.readback_median_err.max())]


@claim("v2-h3", "~H3, v2 (head start)", "H3 v2", origin=HEADS)
def _(ev):
    le = ev.csv(f"analysis/{T}/label_equivalent.csv"); ev.show(le)
    return [("on |100| of the robot's", 100),
            ("labels in |11| of 12", summ(ev, T, "H3_headstart", "wins")), ("11 of |12|", summ(ev, T, "H3_headstart", "n")),
            ("(median R² |0.96| vs", summ(ev, T, "H3_headstart", "keyed_value_r2_median")), ("vs |0.91|)", summ(ev, T, "H3_headstart", "own100_value_r2_median")),
            ("worth |300| labels", 300), ("labels in |11| target-seeds", int((le.label_equivalent == 300).sum())),
            ("and |100| in 1", 100), ("100 in |1|", int((le.label_equivalent == 100).sum()))]
