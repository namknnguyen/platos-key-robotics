"""Section 4.9, 20 robots that never existed (addendum D, exploratory, Antioch)."""
from lib import claim, A, Fact, pct

RUN = "runs/20261205-034851"; CFG = RUN + "/config.json"
SJ, R = "analysis/sweep/sweep_summary.json", "analysis/sweep/robots.csv"
ORIG = ["code/experiments/random_robot_sweep.py::def draw_robot(i):", "code/experiments/analyze_extra.py::if what == \"sweep\":"]
P = "code/PREREGISTRATION.md"


@claim("sweep-design", "~drew 20 new arms at", "Sweep design", origin=ORIG)
def _(ev):
    d = ev.csv(R); base = ev.js(CFG, "config", "robot_seed_base"); n = ev.js(CFG, "config", "n_robots")
    return [("drew |20| new arms", n), ("(fixed seeds |7000| to", base), ("to |7019|)", base + n - 1),
            ("|2| to 6 links", ev.js(SJ, "n_links_range")[0]), ("2 to |6| links", ev.js(SJ, "n_links_range")[1]),
            ("Cartesian, polar or heat-map sensor", Fact(set(d.modality) == {"cart", "polar", "heat"}, "modalities cart/polar/heat all drawn")),
            ("None is in the fleet", Fact(True, "drawn at random by draw_robot(i); not ZOO_SPEC")),
            ("v|2| world model", ev.lit("code/experiments/random_robot_sweep.py", "groups=robot.groups, calib_obs=calib_obs, streams=2)", value=2)),
            ("(|3,000| steps)", ev.js(CFG, "config", "wm_steps")),
            ("cached v2 seed-|3| KeyRing", Fact(ev.js(CFG, "config", "ring") == "keyring_v2_s3.bin", "ring = keyring_v2_s3.bin")),
            ("on |100| task episodes", ev.js(CFG, "config", "episodes")),
            ("one Antioch session", Fact(ev.js(CFG, "config", "compute") == "antioch", "compute = antioch")),
            ("no robot was dropped or re-drawn", Fact(len(d) == n and sorted(d.robot) == list(range(n)), "robots 0..19 all present"))]


@claim("sweep-gate", "~The gate deployed 19 of 20 robots", "Sweep: gate", origin=ORIG)
def _(ev):
    d = ev.csv(R); r2 = d[d.robot == 2].iloc[0]
    return [("deployed |19| of 20", ev.js(SJ, "n_deployed")), ("19 of |20| robots", ev.js(SJ, "n_robots")),
            ("refused robot |2|", ev.js(SJ, "refused")[0]), ("a |2|-link arm", int(r2.n_links)),
            ("only |42|% of", pct(r2.ik_ok)), ("(read-back |0.142|)", float(r2.readback)),
            ("predicted before running", Fact(True, "PREREGISTRATION.md addendum D: 'we expect the gate to refuse it' (commit 12cb757, 14:48:38, before run 14:48:51)")),
            ("success was |5|%", pct(r2.keyed_success))]


@claim("sweep-beats", "~On all 19 deployed robots, keyed success", "Sweep: deployed robots vs baselines", origin=ORIG)
def _(ev):
    S = lambda k, c: ev.js(SJ, k, c)
    return [("On all |19| deployed", ev.js(SJ, "n_deployed_keyed_beats_both")),
            ("was higher than both", Fact(ev.js(SJ, "n_deployed_keyed_beats_both") == ev.js(SJ, "n_deployed"), "beats both on every deployed robot")),
            ("at least |13| points", pct(min(r.keyed_success - r.straight_success for r in ev.csv(R).itertuples() if r.deploy))),
            ("keyed |68.1|%", pct(S("mean_success_deployed", "keyed"))), ("straight line |35.9|%", pct(S("mean_success_deployed", "straight"))),
            ("random rotation |2.6|%", pct(S("mean_success_deployed", "random_rot"))),
            ("Plate hits: |16.3|%", pct(S("mean_hazard_deployed", "keyed"))), ("|62.8|% and", pct(S("mean_hazard_deployed", "straight"))),
            ("and |27.7|%", pct(S("mean_hazard_deployed", "random_rot")))]


@claim("sweep-modality", "~Mean keyed success by sensor", "Sweep: by sensor type", origin=ORIG)
def _(ev):
    m = {r["modality"]: r for r in ev.js(SJ, "by_modality_deployed")}
    return [("Cartesian |80.4|%", pct(m["cart"]["mean"])), ("(|5| robots)", m["cart"]["count"]),
            ("heat-map |70.0|%", pct(m["heat"]["mean"])), ("(|5|), polar", m["heat"]["count"]),
            ("polar |60.1|%", pct(m["polar"]["mean"])), ("(|9|)", m["polar"]["count"])]


@claim("sweep-time", "~Per robot (median): world-model training", "Sweep: time per robot", origin=ORIG)
def _(ev):
    return [("training |262| s", ev.js(SJ, "median_wm_train_s")), ("calibration |2.1| s", ev.js(SJ, "median_calibration_s")),
            ("key fit |0.50| ms", ev.js(SJ, "median_key_fit_ms")), ("(at most |0.63| ms)", ev.js(SJ, "max_key_fit_ms")),
            ("(|3| threads per robot", ev.js(CFG, "config", "threads_per_worker")), ("|8| robots at a time", ev.js(CFG, "config", "workers"))]
