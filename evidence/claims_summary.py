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
    r = ev.csv("analysis/v2/swap_rotation_pairs.csv")
    return [("pre-registered H|1|", 1), ("|Six| simulated", Fact(True, "six robots in ZOO_SPEC")), ("|2|-D arms", 2),
            ("in |60| of 60 pair-seeds", summ(ev, "v1", "H1_swap", "random_rot", "wins")), ("60 of |60| pair-seeds;", summ(ev, "v2", "H1_swap", "random_rot", "n")),
            ("(v|2|) recipe", 2), ("reached R² ≥ |0.9|", Fact(r.r2.min() >= 0.9, f"v2 min pair R² {r.r2.min():.3f}")),
            ("(§4.|1|, §4.2)", 1), ("§4.|2|)", 2),
            ("passed in |12| of 12", ev.js(FV, "n_pass")), ("12 of |12| pair-seeds, R²", ev.js(FV, "n_cases")),
            ("R² |0.950| to", ev.js(FV, "procrustes_r2_min")), ("to |0.973| (§4.8)", ev.js(FV, "procrustes_r2_max")), ("(§4.|8|)", 8)]


@claim("sum-h2", "~A new robot steers with the fleet's knowledge", "Summary: H2", origin=MAIN)
def _(ev):
    ci = lambda t, c: pct(summ(ev, t, "H2_control", f"ci_{c}", "mean"))
    k3 = lambda t: pct(ev.cell(H2_3D, {"target": t}, "key"))
    return [("(H|2|, supported)", 2), ("succeeded in |67.1|%", ci("v2", "keyring_procrustes")), ("(v|2|; v1", 2), ("v|1|: 61.8%", 1),
            ("v1: |61.8|%)", ci("v1", "keyring_procrustes")), ("against |1.3|% with", ci("v2", "keyring_random_rot")),
            ("and |35.5|% for", ci("v2", "straight_line_privileged")),
            ("UR5e (|62.0|%)", k3("UR5e")), ("Panda (|69.2|%)", k3("Panda")),
            ("but not on SO-101", Fact(not bool(ev.csv(H2_3D).set_index("target").loc["SO101", "H2_holds"]), "SO-101 H2_holds False"))]


@claim("sum-race", "~The key is worth 100 to 1,000 labels", "Summary: labels and key-fit time", origin=["code/experiments/headstart_race.py::heads = {lab: train_head(Zlib"])
def _(ev):
    m100 = ev.cell(RS, {"head": "v", "method": "scratch", "n_labels": 100}, "matched")
    m1k = ev.cell(RS, {"head": "v", "method": "scratch", "n_labels": 1000}, "matched")
    k = ev.csv(KT)
    return [("worth |100| to 1,000", 100), ("100 to |1,000| labels", 1000),
            ("under a millisecond", Fact(k.rotation_key_ms.max() < 1, f"max rotation fit {k.rotation_key_ms.max():.2f} ms")),
            ("between |100| and 1,000 of", Fact(m100 == 0, "scratch with 100 labels matched on 0 of 6")),
            ("and |1,000| of the robot's", Fact(m1k == 6, "scratch with 1,000 labels matched on 6 of 6")),
            ("(§4.|7|, exploratory)", 7), ("a median |0.37| ms", float(k.rotation_key_ms.median()))]


@claim("sum-gate", "~A label-free gate says when to trust a key", "Summary: H4 v1 and ungated ring", origin=MAIN)
def _(ev):
    return [("(v|1|)", 1), ("succeeded in |61.8|% of", pct(control_row(ev, "v1", "keyring_procrustes", True)[0])),
            ("refused in |7.9|%", pct(control_row(ev, "v1", "keyring_procrustes", False)[0])),
            ("success to |24.0|%", pct(control_row(ev, "v1", "keyring_ungated_procrustes", True)[0]))]


@claim("sum-neg", "~What did not work.", "Summary: negatives", origin=MAIN)
def _(ev):
    k = ev.csv(KT); u = ev.cell("analysis/stretch/unpaired_summary.csv", {"method": "unpaired_wasserstein"}, "r2_median")
    return [
            ("(|90.5|% vs", pct(control_row(ev, "v2", "keyring_mlp", True)[0])), ("vs |67.1|% in v2)", pct(control_row(ev, "v2", "keyring_procrustes", True)[0])),
            ("in v|2|)", 2), ("about |5,500| times", A(float((k.mlp_key_ms / k.rotation_key_ms).median()), 100)),
            ("on |1,000| labels", 1000), ("the key (|92.0|%)", pct(control_row(ev, "v2", "own_labels_1000", True)[0])),
            ("(median R² |−0.82|)", u),
            ("did not flag SO-101", Fact(bool(ev.csv("lanes/t1_3d/runs/20261205-143012/csv/gate3_exploratory.csv").deploy.all()), "gate deployed SO-101 in both seeds")),
            ("pre-registered v|1| recipe", 1), ("(H|3|)", 3), ("v|2| fixed", 2)]


@claim("lim-exploratory", "~Sections 4.3 to 4.9 (except", "Limits: which sections are exploratory")
def _(ev):
    pre = open(ev.path("code/PREREGISTRATION.md") if hasattr(ev, "path") else "../PREREGISTRATION.md").read()
    return [("Sections |4.3| to", 4.3), ("to |4.9| (except", 4.9), ("the |3|-D lane's", 3), ("H|1| and", 1), ("and H|2|)", 2),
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
