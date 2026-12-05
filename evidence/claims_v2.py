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


@claim("v2-h2", "~H2, v2 (zero-shot control)", "H2 v2: keyed rotation success, controls, bootstrap bounds, heat-map targets, own-label comparisons", origin=MAIN)
def _(ev):
    ci = lambda c, k: summ(ev, T, "H2_control", f"ci_{c}", k)
    dl = lambda c: summ(ev, T, "H2_control", f"diff_vs_{c}", "lo99")
    nd = summ(ev, T, "H2_control", "n_deploy_target_seeds")
    pt = ev.csv(f"analysis/{T}/control_per_target.csv"); p1 = ev.csv("analysis/v1/control_per_target.csv")
    h2 = pt[(pt.condition == "keyring_procrustes") & pt.target.isin(["C4", "E3"])].success
    h1 = p1[(p1.condition == "keyring_procrustes") & p1.target.isin(["C4", "E3"])].success
    ev.show(pt[pt.condition == "keyring_procrustes"][["seed", "target", "success"]])
    A_ = "code/experiments/analyze.py"
    return [("(|95|% interval", ev.lit(A_, "lo95=float(np.percentile(bs, 2.5))", value=95)),
            ("lower |99|% bounds", ev.lit(A_, "lo99=float(np.percentile(bs, 1))", value=99)),
            ("trained on |100| labels", 100), ("(lower |99|% bound", 99),
            ("On all |12| target-seeds", nd), ("× |200| episodes", ci("keyring_procrustes", "n") / nd),
            ("succeeded in |67.1|%", pct(ci("keyring_procrustes", "mean"))),
            ("interval |65.3|–68.9%", pct(ci("keyring_procrustes", "lo95"))), ("65.3–|68.9|%", pct(ci("keyring_procrustes", "hi95"))),
            ("against |1.3|% (random", pct(ci("keyring_random_rot", "mean"))), ("|1.6|% (shuffled", pct(ci("keyring_shuffled", "mean"))),
            ("|35.5|% (privileged", pct(ci("straight_line_privileged", "mean"))),
            ("differences |+63.7|", pct(dl("keyring_random_rot"))), ("|+63.3| and", pct(dl("keyring_shuffled"))), ("and |+28.7| points", pct(dl("straight_line_privileged"))),
            ("success |60|–70% on C4", pct(h2.min())), ("60–|70|% on C4", pct(h2.max())),
            ("(v1: |3|–11%)", pct(h1.min())), ("(v1: 3–|11|%)", pct(h1.max())),
            ("on 100 labels by |23.7| points", pct(summ(ev, T, "H2_control", "diff_vs_own_labels_100", "diff"))),
            ("(lower 99% bound |+20.8|)", pct(dl("own_labels_100"))),
            ("with |1,000| labels still", 1000), ("better (|92.0|%)", pct(ci("own_labels_1000", "mean")))]


@claim("v2-h4", "~H4, v2 (gate validity)", "H4 v2: no refused robot; ungated identical to gated", origin=MAIN)
def _(ev):
    g = ev.csv(f"analysis/{T}/gate_targets.csv")
    d = summ(ev, T, "H2_control", "diff_vs_keyring_ungated_procrustes", "diff")
    return [("the gate refused no robot", Fact(g.accepted.all(), f"{int(g.accepted.sum())} of {len(g)} deployed")),
            ("identical to the gated one", Fact(d == 0.0, f"paired difference gated - ungated = {d}"))]
