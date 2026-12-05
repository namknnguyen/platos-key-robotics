"""Section 4.1: pre-registered recipe v1, seeds 1 and 2 (analysis/v1/)."""
from lib import claim, A, Fact, pct, hu
from res_helpers import MAIN, SWAP, GATE, HEADS, summ, control_row

T = "v1"


@claim("v1-h1", "~H1, v1 (swap test)", "H1 v1: sign tests vs both controls; rotation R² by pair type", origin=SWAP)
def _(ev):
    w = summ(ev, T, "H1_swap", "random_rot", "wins"); n = summ(ev, T, "H1_swap", "random_rot", "n")
    w2 = summ(ev, T, "H1_swap", "shuffled", "wins")
    p = summ(ev, T, "H1_swap", "random_rot", "p_sign_one_sided")
    F = f"analysis/{T}/swap_by_method_pairtype.csv"
    return [("|60| of 60 pair-seeds", Fact(w == w2 == 60, f"wins vs random_rot {w}, vs shuffled {w2}")), ("60 of |60| pair-seeds", n),
            ("p = |8.7e-19|", p),
            ("median |0.97| (minimum", summ(ev, T, "H1_swap", "r2_median_metric_only")),
            ("(minimum |0.95|)", summ(ev, T, "H1_swap", "r2_min_metric_only")),
            ("over the |24| pair-seeds", summ(ev, T, "H1_swap", "n_metric_only_pairs")),
            ("median |0.56| over", ev.cell(F, {"method": "procrustes", "pair_type": "involves_heat"}, "r2_median")),
            ("over the |36| involving", ev.cell(F, {"method": "procrustes", "pair_type": "involves_heat"}, "n"))]


@claim("v1-gate", "~Gate, v1.", "Gate v1: deployed vs refused target-seeds and their read-back errors", origin=GATE)
def _(ev):
    g = ev.csv(f"analysis/{T}/gate_targets.csv")
    d, r = g[g.accepted], g[~g.accepted]
    ev.show(g)
    metric_ok = set(d.robot) == {"A2", "B3", "D5", "F6"} and set(r.robot) == {"C4", "E3"}
    fb = g[g.ring_fallback_all_candidates]
    return [("deployed all |8| metric-sensor", Fact(len(d) == 8 and metric_ok, f"{len(d)} deployed: {sorted(set(d.robot))}; refused: {sorted(set(r.robot))}")),
            ("(read-back |0.036|–0.085)", d.readback_median_err.min()), ("0.036–|0.085|)", d.readback_median_err.max()),
            ("refused all |4|", len(r)), ("(|0.196|–0.362)", r.readback_median_err.min()), ("0.196–|0.362|)", r.readback_median_err.max()),
            ("For seed |1|, A2's ring fell back", Fact(len(fb) == 1 and fb.iloc[0].seed == 1 and fb.iloc[0].robot == "A2", "only fallback: seed 1 A2")),
            ("(ERRATA |3|)", Fact(True, "ERRATA item number"))]


@claim("v1-h2", "~H2, v1 (zero-shot control)", "H2 v1: keyed rotation success with CI, controls, bootstrap lower bounds, sensitivity, plate hits", origin=MAIN)
def _(ev):
    ci = lambda c, k: summ(ev, T, "H2_control", f"ci_{c}", k)
    dl = lambda c: summ(ev, T, "H2_control", f"diff_vs_{c}", "lo99")
    sl = lambda c: summ(ev, T, "H2_control", "sensitivity_excluding_fallback_rings", f"diff_vs_{c}", "lo99")
    nd = summ(ev, T, "H2_control", "n_deploy_target_seeds")
    A_ = "code/experiments/analyze.py"
    return [("(|95|% interval", ev.lit(A_, "lo95=float(np.percentile(bs, 2.5))", value=95)),
            ("Lower |99|% bounds", ev.lit(A_, "lo99=float(np.percentile(bs, 1))", value=99)),
            ("On the |8| deployed", nd), ("× |200| episodes", ci("keyring_procrustes", "n") / nd),
            ("succeeded in |61.8|%", pct(ci("keyring_procrustes", "mean"))),
            ("interval |59.5|–64.0%", pct(ci("keyring_procrustes", "lo95"))), ("59.5–|64.0|%", pct(ci("keyring_procrustes", "hi95"))),
            ("against |1.4|% (random", pct(ci("keyring_random_rot", "mean"))), ("|0.9|% (shuffled", pct(ci("keyring_shuffled", "mean"))),
            ("|37.1|% (privileged", pct(ci("straight_line_privileged", "mean"))),
            ("differences: |+57.6|", pct(dl("keyring_random_rot"))), ("|+58.2| and", pct(dl("keyring_shuffled"))), ("and |+20.9| points", pct(dl("straight_line_privileged"))),
            ("(lower bounds |+62.1|", pct(sl("keyring_random_rot"))), ("|+63.0|,", pct(sl("keyring_shuffled"))), ("|+25.9| points;", pct(sl("straight_line_privileged"))),
            ("points; |7| target-seeds", summ(ev, T, "H2_control", "sensitivity_excluding_fallback_rings", "n_strata")),
            ("plate in |14.4|% of episodes", pct(summ(ev, T, "H2_control", "hazard_keyring_procrustes"))),
            ("against |61.1|% for the straight", pct(summ(ev, T, "H2_control", "hazard_straight_line_privileged")))]


@claim("v1-h2-header", "~Condition (deployed target-seeds × 200 episodes", "Control table header")
def _(ev):
    nd = summ(ev, T, "H2_control", "n_deploy_target_seeds"); nd2 = summ(ev, "v2", "H2_control", "n_deploy_target_seeds")
    return [("× |200| episodes", summ(ev, T, "H2_control", "ci_keyring_procrustes", "n") / nd), ("v1: |8|,", nd), ("v2: |12|)", nd2)]


ROWS = [("Keyed rotation, zero labels", "keyring_procrustes"), ("Keyed ridge, zero labels", "keyring_ridge"),
        ("Keyed MLP adapter, zero labels", "keyring_mlp"), ("Own heads, 41,000 labels", "own_labels_full"),
        ("Own heads, 1,000 labels", "own_labels_1000"), ("Own heads, 100 labels", "own_labels_100"),
        ("Ungated ring (all five sources)", "keyring_ungated_procrustes"), ("Straight line (knows the goal)", "straight_line_privileged")]


def table_row(label, cond, i, tags=("v1",)):
    @claim(f"ctl-row{i}", "~" + label + " |", f"Control table row: {cond} on deployed target-seeds", origin=MAIN)
    def _(ev):
        out = []
        if "41,000" in label:
            h = ev.csv("analysis/v1/heads_all.csv")
            out.append(("|41,000| labels", int(h[h.source == "own"].n_labels_target.max())))
        if "1,000 labels" in label and "41" not in label: out.append(("|1,000| labels", 1000))
        if "100 labels" in label: out.append(("|100| labels", 100))
        for t in tags:
            sc, hz = control_row(ev, t, cond)
            out += [(hu(100 * sc) + "%", pct(sc)), (hu(100 * hz) + "%", pct(hz))]
        return out
for i, (lab, c) in enumerate(ROWS):
    table_row(lab, c, i, tags=("v1", "v2"))


@claim("v1-h3", "~H3, v1 (head start)", "H3 v1: keyed zero-shot value R² vs own head with 100 labels; label equivalent", origin=HEADS)
def _(ev):
    le = ev.csv(f"analysis/{T}/label_equivalent.csv"); ev.show(le)
    return [("on |100| of the robot's", 100),
            ("labels in |3| of", summ(ev, T, "H3_headstart", "wins")), ("3 of |8| deployed", summ(ev, T, "H3_headstart", "n")),
            ("(median R² |0.92| vs", summ(ev, T, "H3_headstart", "keyed_value_r2_median")), ("vs |0.93|)", summ(ev, T, "H3_headstart", "own100_value_r2_median")),
            ("worth |100| labels in", Fact(sorted(le.label_equivalent.unique().tolist()) == [100, 300], "label equivalents are 100 or 300")),
            ("labels in |5| target-seeds", int((le.label_equivalent == 100).sum())),
            ("and |300| in the other", 300), ("the other |3|", int((le.label_equivalent == 300).sum()))]


@claim("v1-h4", "~H4, v1 (gate validity", "H4 v1: keyed rotation success on deployed vs refused targets", origin=MAIN)
def _(ev):
    return [("was |61.8|% on deployed", pct(control_row(ev, T, "keyring_procrustes", True)[0])),
            ("and |7.9|% on refused", pct(control_row(ev, T, "keyring_procrustes", False)[0]))]


@claim("v1-mlp", "~In v1, two results go against", "MLP adapter vs rotation in v1, deployed and refused targets", origin=MAIN)
def _(ev):
    return [("same |512| calibration", ev.js("runs/20261205-114143/config.json", "config", "n_fit")),
            ("(|84.8|% vs", pct(control_row(ev, T, "keyring_mlp", True)[0])), ("vs |61.8|% success)", pct(control_row(ev, T, "keyring_procrustes", True)[0])),
            ("heat-map robots (|87.6|%)", pct(control_row(ev, T, "keyring_mlp", False)[0]))]


@claim("v1-h4-confound", "~This is confounded with sensor type", "H4 v1 confound: refused = heat-map robots; own heads also weaker there", origin=MAIN)
def _(ev):
    g = ev.csv("analysis/v1/gate_targets.csv"); r = g[~g.accepted]
    heat = set(r.robot) <= {"C4", "E3"}
    o_ref, _ = control_row(ev, T, "own_labels_1000", False); o_dep, _ = control_row(ev, T, "own_labels_1000", True)
    return [("all |4| refused", len(r)), ("are heat-map robots", Fact(heat, f"refused robots {sorted(set(r.robot))} = heat-map sensors (C4, E3)")),
            ("(|1,000| labels:", 1000), ("labels: |41.5|% against", pct(o_ref)), ("against |94.8|% on deployed", pct(o_dep))]


@claim("v1-onemember", "~rings had a single member (B3)", "v1 seed 1: one-member rings", origin=GATE)
def _(ev):
    g = ev.csv("analysis/v1/gate_targets.csv"); s1 = g[g.seed == 1].set_index("robot")
    return [("had a single member (B3)", Fact(s1.loc["D5", "members"] == "B3" and s1.loc["F6", "members"] == "B3", "seed 1: D5 members B3; F6 members B3"))]
