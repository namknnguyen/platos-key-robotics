"""Section 4.12, lane t5_body (body transfer, exploratory). Values from lanes/t5_body/analysis/, which
lanes/t5_body/analyze.py computes from the per-episode / per-pair CSVs of runs 20261205-162301, -162302 (2-D) and -162328 (3-D)."""
from lib import claim, Fact, pct

A = "lanes/t5_body/analysis/"; SJ = A + "summary.json"
ORIG = ["code/lanes/t5_body/body.py", "code/lanes/t5_body/analyze.py"]
SB, SIM = "2d/same_body_other_sensor", "2d/similar_body"


@claim("t5-setup", "~The key moves only the world part of the latent; each robot's body part", "t5 design", origin=ORIG)
def _(ev):
    pre = open("../lanes/t5_body/PREREG.md").read(); s = ev.js(SJ, "seeds")
    return [("on the body latents of |512| matched", 512), ("Seeds |50| and 51", s[0]), ("50 and |51|, plan", s[1]),
            ("written before any run", Fact("before any run" in pre, "PREREG header")),
            ("|100| task episodes per", ev.js(SJ, "control", SB, "episodes_per_pair")),
            ("exploratory", Fact("Status: exploratory" in pre, "PREREG status line"))]


@claim("t5-same", "~Same body, other sensor (2-D): the whole world model transfers.", "t5: same body, other sensor", origin=ORIG)
def _(ev):
    c = lambda k: ev.js(SJ, "control", SB, k); r = lambda k: ev.js(SJ, "rollout5", SB, k)
    return [("other sensor (|2|-D): the whole", 2), ("(|6| ordered pairs", Fact(c("n") == 12, "6 ordered pairs x 2 seeds = 12") and 6), ("pairs, |2| seeds)", 2),
            ("succeeded in |59.4|% of", pct(c("mean_borrowed_world_model"))), ("against |34.3|% when", pct(c("mean_borrowed_body_random"))),
            ("|1.4|% with both", pct(c("mean_borrowed_all_random"))), ("and |35.7|% for the straight", pct(c("mean_straight_line"))),
            ("in |12| of 12 pair-seeds and", c("bar_met")), ("12 of |12| pair-seeds and", c("n")),
            ("within |10| points", 10), ("donor heads: |62.8|%)", pct(c("mean_donor_heads_own_dynamics"))),
            ("in |10| of 12. Through", c("within10_of_main_method")), ("10 of |12|. Through", c("n")),
            ("effector |5| steps ahead", 5), ("error of |0.074| workspace", r("mean_borrowed_keyed")),
            ("against |0.737| with random", r("mean_borrowed_all_random")), ("and |0.186| for predicting", r("mean_no_motion")),
            ("(its own model: |0.045|)", r("mean_own_model"))]


@claim("t5-similar", "~Similar but different arms (2-D).", "t5: B3 and E3", origin=ORIG)
def _(ev):
    c = lambda k: ev.js(SJ, "control", SIM, k); b = lambda k: ev.js(SJ, "body_swap", SIM, k)
    return [("different arms (|2|-D).", 2), ("(both |3| links;", 3), ("|2| ordered pairs, 2 seeds", 2), ("ordered pairs, |2| seeds)", 2),
            ("|49.5|% against", pct(c("mean_borrowed_world_model"))), ("against |34.5|% for", pct(c("mean_straight_line"))),
            ("in |4| of 4 pair-seeds", c("bar_met")), ("4 of |4| pair-seeds", c("n")),
            ("R² was |0.91| to", b("r2_min")), ("to |0.96|.", b("r2_max"))]


@claim("t5-so101", "~SO-101 (3-D, seed 50 only).", "t5: SO-101 twin vs cross-body ring", origin=ORIG)
def _(ev):
    s = lambda k: ev.js(SJ, "so101", k)[0]
    return [("(|3|-D, seed 50 only)", 3), ("seed |50| only)", ev.js(SJ, "so101", "seeds")[0]),
            ("succeeded in |66.0|% of", pct(s("twin_heads"))), ("against |60.0|% for heads", pct(s("ring_heads"))),
            ("(one seed, |100| episodes", ev.js(SJ, "control", "3d/same_body_other_sensor", "episodes_per_pair")),
            ("own labels |80.0|%", pct(s("own_labels"))), ("straight line |49.0|%)", pct(s("straight"))),
            ("straight line (|49.0|%)", pct(s("twin_world_model"))),
            ("only matched the straight line", Fact(s("twin_world_model") == s("straight"), "borrowed world model = straight line, 0.49"))]


@claim("t5-neg", "~Where it did not transfer.", "t5: negatives", origin=ORIG)
def _(ev):
    b = lambda g, k: ev.js(SJ, "body_swap", g, k); p = ev.csv(A + "control_pairs.csv")
    u = p[(p.dim == "3d") & (p.group == "similar_body")].borrowed_world_model.sort_values().tolist()
    return [("(R² ≥ |0.9|)", 0.9), ("was missed for the same-body", Fact(b(SB, "bar_met") == 0, "0 of 12 D5 pair-seeds reached 0.9")),
            ("D5 pairs (|0.81| to", b(SB, "r2_min")), ("to |0.86|,", b(SB, "r2_max")),
            ("against |−0.77| or lower", max(b(SB, "random_max"), b(SB, "shuffled_max"))),
            ("real |6|-joint arms", 6), ("(UR5e and xArm6, |3|-D, seed", 3), ("seed |50|) the", 50),
            ("R² |0.17| and", b("3d/similar_body", "r2_min")), ("0.17 and |0.18|)", b("3d/similar_body", "r2_max")),
            ("failed (|1|% and", pct(u[0])), ("and |2|% success)", pct(u[1])),
            ("overloaded: |3|-D used", 3), ("3-D used seed |50| only", 50), ("and |2|-D used", 2), ("2-D used |100| episodes", 100), ("instead of |200|.", 200),
            ("decided before any result existed", Fact("before any result existed" in open("../lanes/t5_body/PREREG.md").read(), "PREREG deviations note"))]
