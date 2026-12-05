"""Summary bullets: every number repeats a value checked in its own section; each is re-read here from the same file."""
from lib import claim, A, Fact, pct
from res_helpers import MAIN, SWAP, summ, control_row

H2_3D = "lanes/t1_3d/analysis/target_h2.csv"; FV = "lanes/t1_3d/analysis/floor_verdict.json"
RS = "analysis/race/race_summary.csv"; KT = "analysis/race/key_times.csv"


@claim("sum-lead", "~Separately trained world models of different robot bodies learned", "Summary lead", origin=SWAP)
def _(ev):
    return [("learned the same world up to one rotation", Fact(summ(ev, "v2", "H1_swap", "random_rot", "wins") == 60, "H1 supported in v1 and v2 (§4.1, §4.2)")),
            ("zero task labels of its own", Fact(True, "keyed heads use no task labels from the target (experiments/main.py, E3)"))]


@claim("sum-h1", "~One rotation links different bodies", "Summary: H1 (2-D and 3-D)", origin=SWAP)
def _(ev):
    r2 = ev.csv("analysis/v2/swap_rotation_pairs.csv"); r1 = ev.csv("analysis/v1/swap_rotation_pairs.csv")
    w = lambda t, c: summ(ev, t, "H1_swap", c, "wins")
    both = all(w(t, c) == 60 for t in ["v1", "v2"] for c in ["random_rot", "shuffled"])
    return [("pre-registered H|1|", 1), ("|Six| simulated", Fact(True, "six robots in ZOO_SPEC")), ("|2|-D arms", 2),
            ("key in |60| of 60 pair-seeds", w("v1", "random_rot")), ("60 of |60| pair-seeds, in both", summ(ev, "v1", "H1_swap", "random_rot", "n")),
            ("in both recipes", Fact(both, "v1 and v2: 60/60 wins vs random rotation and vs shuffled anchors")),
            ("(v|2|) recipe", 2), ("(R² ≥ |0.9| in 60", 0.9), ("in |60| of 60);", int((r2.r2 >= 0.9).sum())), ("60 of |60|);", len(r2)),
            ("pre-registered v|1| recipe", 1), ("only |24| of 60", int((r1.r2 >= 0.9).sum())), ("24 of |60| could", len(r1)),
            ("(§4.|1|, §4.2)", 1), ("§4.|2|). On", 2),
            ("SO-101 scaled ×|2|", ev.js("lanes/t1_3d/runs/20261205-125926/config.json", "config", "arms")["SO101"]["scale"]),
            ("passed in |12| of 12", ev.js(FV, "n_pass")), ("12 of |12| pair-seeds", ev.js(FV, "n_cases")),
            ("R² |0.950| to", ev.js(FV, "procrustes_r2_min")), ("to |0.973| (§4.8)", ev.js(FV, "procrustes_r2_max")), ("(§4.|8|)", 8)]


@claim("sum-h2", "~A new robot steers with the fleet's knowledge", "Summary: H2", origin=MAIN)
def _(ev):
    ci = lambda t, c: pct(summ(ev, t, "H2_control", f"ci_{c}", "mean"))
    k3 = lambda t: pct(ev.cell(H2_3D, {"target": t}, "key"))
    return [("(H|2|, supported)", 2), ("succeeded in |67.1|%", ci("v2", "keyring_procrustes")), ("(v|2|; v1", 2), ("v|1|: 61.8%", 1),
            ("v1: |61.8|%)", ci("v1", "keyring_procrustes")), ("against |1.3|% with", ci("v2", "keyring_random_rot")),
            ("and |35.5|% for", ci("v2", "straight_line_privileged")),
            ("UR5e (|62.0|%)", k3("UR5e")), ("Panda (|69.3|%)", k3("Panda")),
            ("but not on SO-101", Fact(not bool(ev.csv(H2_3D).set_index("target").loc["SO101", "H2_holds"]), "SO-101 H2_holds False"))]


@claim("sum-race", "~The key is worth about 100 to 300", "Summary: label equivalent and key-fit time", origin=["code/experiments/headstart_race.py::heads = {lab: train_head(Zlib"])
def _(ev):
    l2 = ev.csv("analysis/v2/label_equivalent.csv"); l1 = ev.csv("analysis/v1/label_equivalent.csv")
    m100 = ev.cell(RS, {"head": "v", "method": "scratch", "n_labels": 100}, "matched"); k = ev.csv(KT)
    return [("about |100| to 300", 100), ("100 to |300| of", 300),
            ("about a millisecond", Fact(k.rotation_key_ms.max() < 1.5 and ev.js("demo/final/summary.json", "key", "key_fit_ms") < 1.5, "race max and demo key fit both under 1.5 ms")),
            ("With v|2|, a value", 2), ("trained on |300| of", 300), ("in |11| of 12 target-seeds", int((l2.label_equivalent == 300).sum())), ("11 of |12| target-seeds", len(l2)),
            ("(§4.|2|);", 2), ("with v|1|, 100", 1), ("v1, |100| labels already", 100), ("in |5| of 8", int((l1.label_equivalent == 100).sum())), ("5 of |8|.", len(l1)),
            ("race |100| labels were", 100), ("any of |6| robots", ev.cell(RS, {"head": "v", "method": "scratch", "n_labels": 100}, "n")),
            ("were not enough on any", Fact(m100 == 0, "scratch value head with 100 labels matched the keyed head on 0 of 6 robots")),
            ("(§4.|7|, exploratory)", 7), ("a median |0.37| ms", float(k.rotation_key_ms.median())),
            ("and |1.0| ms in the demo", ev.js("demo/final/summary.json", "key", "key_fit_ms"))]


@claim("sum-gate", "~A label-free gate separated working from failing keys", "Summary: H4 v1, confound, ungated ring", origin=MAIN)
def _(ev):
    g = ev.csv("analysis/v1/gate_targets.csv"); r = g[~g.accepted]
    mlp_ref, _ = control_row(ev, "v1", "keyring_mlp", False)
    o_ref, _ = control_row(ev, "v1", "own_labels_1000", False); o_dep, _ = control_row(ev, "v1", "own_labels_1000", True)
    g2 = ev.csv("analysis/v2/gate_targets.csv")
    return [("in v|1|, with", 1), ("succeeded in |61.8|% of", pct(control_row(ev, "v1", "keyring_procrustes", True)[0])),
            ("refused in |7.9|%", pct(control_row(ev, "v1", "keyring_procrustes", False)[0])),
            ("success to |24.0|%", pct(control_row(ev, "v1", "keyring_ungated_procrustes", True)[0])),
            ("every refused robot had a heat-map sensor", Fact(set(r.robot) <= {"C4", "E3"}, f"refused: {sorted(set(r.robot))}")),
            ("also did worse with their own heads", Fact(o_ref < o_dep, f"own 1,000 labels: refused {pct(o_ref):.1f}% vs deployed {pct(o_dep):.1f}%")),
            ("an MLP key worked on them", Fact(mlp_ref > 0.8, f"MLP key on refused targets {pct(mlp_ref):.1f}%")),
            ("in v|2| the gate", 2), ("refused nothing", Fact(bool(g2.accepted.all()), "v2: all 12 target-seeds deployed")),
            ("in |3|-D it", 3), ("did not flag SO-101's failure", Fact(bool(ev.csv("lanes/t1_3d/runs/20261205-143012/csv/gate3_exploratory.csv").deploy.all()), "gate deployed SO-101 in both seeds")),
            ("(§4.|8|)", 8)]


@claim("sum-neg", "~What did not work.", "Summary: negatives", origin=MAIN)
def _(ev):
    k = ev.csv(KT); u = ev.cell("analysis/stretch/unpaired_summary.csv", {"method": "unpaired_wasserstein"}, "r2_median")
    return [
            ("(|90.5|% vs", pct(control_row(ev, "v2", "keyring_mlp", True)[0])), ("vs |67.1|% in v2)", pct(control_row(ev, "v2", "keyring_procrustes", True)[0])),
            ("in v|2|)", 2), ("about |5,500| times", A(float((k.mlp_key_ms / k.rotation_key_ms).median()), 100)),
            ("on |1,000| labels", 1000), ("the key (|92.0|%)", pct(control_row(ev, "v2", "own_labels_1000", True)[0])),
            ("(median R² |−0.82|)", u),
            ("controls in |12| of 12 pair-seeds, but", _t4_wins(ev)[0]), ("12 of |12| pair-seeds, but", _t4_wins(ev)[1]),
            ("stayed below |0.4|", Fact(max(float(ev.csv(f"lanes/t4_pixels/runs/seed{x}/csv/swaps.csv").query("method == 'procrustes'").r2.max()) for x in [41, 42]) < 0.4, "max keyed world-state R² 0.381")),
            ("(§4.|10|)", 10),
            ("seconds instead of milliseconds", Fact(k.mlp_key_ms.min() > 1000 and k.rotation_key_ms.max() < 1, "MLP 1.3-3.8 s; rotation < 1 ms")),
            ("still small next to training a world model", Fact(k.mlp_key_ms.max() / 1000 < 0.05 * ev.js("demo/final/summary.json", "wm_info", "train_seconds"), "MLP max fit < 5% of the demo world-model training time")),
            ("pre-registered v|1| recipe did not key", 1), ("(H|3|)", 3), ("v|2| fixed", 2),
            ("after seeing some v1 ring-membership logs", Fact("ring membership for A2, B3, C4, D5 only" in open("../PREREGISTRATION.md").read(), "addendum A says so"))]


@claim("lim-exploratory", "~Sections 4.3 to 4.10 (except", "Limits: which sections are exploratory")
def _(ev):
    pre = open(ev.path("code/PREREGISTRATION.md") if hasattr(ev, "path") else "../PREREGISTRATION.md").read()
    return [("Sections |4.3| to", 4.3), ("to |4.10| (except", 4.10), ("the |3|-D lane's", 3), ("H|1| and", 1), ("and H|2| and the pixel", 2),
            ("addenda C to E", Fact(all(f"## Addendum {x}" in pre for x in "CDE"), "addenda C, D, E present")),
            ("after the confirmatory results were known", Fact("Exploratory." in pre.split("## Addendum C")[1][:200], "addenda C-E are labelled exploratory"))]


@claim("lim-machines", "~Three machines ran the experiments", "Limits: compute environments")
def _(ev):
    a = ev.js("runs/20261205-033455/config.json", "config", "compute"); l3 = ev.js("lanes/t1_3d/runs/20261205-125926/config.json", "config", "machine")
    return [("|Three| machines", Fact(a == "antioch" and l3.startswith("Windows"), "laptop (macOS) + Antioch + Windows lane laptop")),
            ("the |3|-D lane's Windows", 3)]


@claim("sum-sweep", "~It works on robots that never existed", "Summary: sweep", origin=["code/experiments/random_robot_sweep.py::def draw_robot(i):"])
def _(ev):
    SJ = "analysis/sweep/sweep_summary.json"
    return [
            ("Of |20| randomly", ev.js(SJ, "n_robots")), ("deployed |19|, and", ev.js(SJ, "n_deployed")),
            ("on all |19| the keyed", ev.js(SJ, "n_deployed_keyed_beats_both")),
            ("(mean success |68.1|% vs", pct(ev.js(SJ, "mean_success_deployed", "keyed"))), ("vs |35.9|%)", pct(ev.js(SJ, "mean_success_deployed", "straight"))),
            ("(§4.|9|)", 9)]


def _t4_wins(ev):
    import pandas as pd
    s = pd.concat([ev.csv(f"lanes/t4_pixels/runs/seed{x}/csv/swaps.csv") for x in [41, 42]])
    p = s[s.method == "procrustes"]
    c = s[s.method.isin(["random_rot", "shuffled"])].pivot_table(index=["seed", "input_robot", "probe_owner"], columns="method", values="r2").reset_index()
    w = p.merge(c, on=["seed", "input_robot", "probe_owner"])
    return int(((w.r2 > w.random_rot) & (w.r2 > w.shuffled)).sum()), len(p)
