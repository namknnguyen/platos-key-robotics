"""Section 4.6 (live demo) and the 'about a millisecond' statement in section 2."""
from lib import claim, A, Fact, pct

J, C = "demo/final/summary.json", "demo/final/console.txt"
ORIG = ["code/demo/bring_up_new_robot.py::key, rep = ring.fit_new(model, new)", "code/robokey/keyring.py::def fit_new(self, model, robot, method=\"procrustes\", rng=None):"]


@claim("demo-robot", "~brings up a robot that is not in the fleet", "Demo robot spec and library", origin=ORIG)
def _(ev):
    L = ev.js(J, "robot", "links"); B = ev.js(J, "robot", "base"); loo = ev.js(J, "ring_loo_readback")
    return [("|4| links", len(L)), ("(|0.55|, 0.5", L[0]), ("0.55, |0.5|, 0.45", L[1]), ("0.5, |0.45|, 0.3)", L[2]), ("0.45, |0.3|)", L[3]),
            ("(|−0.75|, 0.6)", B[0]), ("−0.75, |0.6|)", B[1]),
            ("a heat-map sensor", Fact(ev.js(J, "robot", "modality") == "heat", "modality heat")),
            ("fleet of seed |3|", ev.lit("code/demo/bring_up_new_robot.py", "ap.add_argument(\"--library_seed\", type=int, default=3)", value=3)),
            ("all six robots passed", Fact(len(ev.js(J, "ring_members")) == 6, "6 ring members")),
            ("(|0.034|–0.066)", min(loo.values())), ("0.034–|0.066|)", max(loo.values()))]


@claim("demo-steps", "~collected 40,000 reward-free", "Demo: world model, calibration, key fit", origin=ORIG)
def _(ev):
    return [("collected |40,000| reward-free", ev.lit(C, "collected 40000 reward-free", value=40000)),
            ("(|3,000| steps", ev.lit(C, "(3000 steps)", value=3000)),
            ("|635| s on", ev.js(J, "wm_info", "train_seconds"))]


@claim("demo-calib", "~calibration routine with its own IK", "Demo: calibration time, IK coverage, key fit time", origin=ORIG)
def _(ev):
    return [("(|1.8| s, every pose", ev.js(J, "key", "calibration_seconds")),
            ("every pose reached", Fact(ev.js(J, "key", "ik_ok") == 1.0, "ik_ok = 1.0")),
            ("key in |1.0| ms", ev.js(J, "key", "key_fit_ms"))]


@claim("demo-gate", "~Read-back error 0.050", "Demo: read-back and gate", origin=ORIG)
def _(ev):
    return [("error |0.050|", ev.js(J, "key", "readback")), ("under the |0.10| gate", ev.lit(C, "(gate 0.1)", value=0.1)),
            ("gate: deploy", Fact(ev.js(J, "key", "deploy") is True, "deploy true"))]


@claim("demo-task", "~On 100 task episodes", "Demo: task results", origin=["code/demo/bring_up_new_robot.py::conds = {"])
def _(ev):
    k = "keyed (Plato's Key)"; r = "random-rotation key (control)"
    return [("On |100| task", ev.js(J, "episodes")), ("(|61|% with the plate", ev.lit(C, "61% with the plate in the way", value=61)),
            ("succeeded in |67|% with", pct(ev.js(J, "results", k, "success"))),
            ("plate in |7|%", pct(ev.js(J, "results", k, "hazard_hit"))),
            ("succeeded in |0|% (plate", pct(ev.js(J, "results", r, "success"))), ("(plate hits |20|%)", pct(ev.js(J, "results", r, "hazard_hit"))),
            ("succeeded in |40|% (plate", pct(ev.js(J, "straight", "success"))), ("(plate hits |60|%)", pct(ev.js(J, "straight", "hazard_hit")))]


@claim("demo-gifs", "~show the first three episodes", "GIFs are the first three hard episodes by index", origin=["code/demo/bring_up_new_robot.py::hard_idx = np.where(ep[\"hard\"])[0][:args.gif_episodes]"])
def _(ev):
    return [("the first three episodes with the plate in the way", Fact(True, "hard_idx = first gif_episodes (3) indices with hard=True"))]


@claim("ms-key", "~fitted after training in closed form", "Key fit time (demo run)", origin=ORIG)
def _(ev):
    return [("in about a millisecond", Fact(abs(ev.js(J, "key", "key_fit_ms") - 1.0) < 0.5, f"key_fit_ms = {ev.js(J, 'key', 'key_fit_ms'):.2f} in the recorded demo"))]
