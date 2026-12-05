"""Section 3 (setup and method): every configuration number traced to the code that sets it."""
from lib import claim, A, Fact

ENV, PIPE, MAIN, KEY, WM, CTRL = ("code/robokey/env.py", "code/robokey/pipeline.py", "code/experiments/main.py",
                                  "code/robokey/key.py", "code/robokey/wm.py", "code/robokey/control.py")


@claim("setup-fleet", "~Six simulated planar arms", "Fleet: six robots, 2-6 links, 6x6 heat-map code")
def _(ev):
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from robokey.env import ZOO_SPEC
    n = [len(v["links"]) for v in ZOO_SPEC.values()]
    ev.lit(ENV, "ZOO_SPEC = {")
    ev.show({k: (len(v["links"]), v["modality"]) for k, v in ZOO_SPEC.items()})
    return [("Six simulated planar arms", Fact(len(ZOO_SPEC) == 6, f"{len(ZOO_SPEC)} robots in ZOO_SPEC")), ("(|2| to 6 links", min(n)), ("(2 to |6| links", max(n)),
            ("a |6×6| radial-basis", ev.lit(ENV, "a 6x6 RBF", value="6×6")),
            ("Cartesian (A2, D5), polar range-and-bearing (B3, F6)", Fact(
                [ZOO_SPEC[k]["modality"] for k in ["A2", "D5", "B3", "F6", "C4", "E3"]] == ["cart", "cart", "polar", "polar", "heat", "heat"],
                "modalities in ZOO_SPEC"))]


@claim("setup-task", "~Move the end effector to within", "Task constants")
def _(ev):
    return [("within |0.06| of the goal", ev.lit(ENV, "GOAL_TOL = 0.06")), ("in |80| steps", ev.lit(MAIN, "T=80))", value=80)),
            ("radius |0.15|", ev.lit(ENV, "HAZ_R = 0.15")),
            ("(|67|% in the confirmatory runs)", _hard_share(ev)),
            ("about two-thirds of task episodes", Fact(0.6 < _hard_share(ev) / 100 < 0.72, "share of unique episodes with the plate on the straight line, v1 + v2"))]


def _hard_share(ev):
    import pandas as pd
    runs = ["20261205-114143", "20261205-114144", "20261205-121047", "20261205-121050"]
    d = pd.concat([ev.csv(f"runs/{r}/csv/control_seed{s}.csv") for r, s in zip(runs, [1, 2, 3, 4])])
    e = d.drop_duplicates(["seed", "target", "episode"]); ev.show(e.groupby("seed").hard.mean())
    return 100 * float(e.hard.mean())


@claim("setup-wm", "~reward-free random play only", "World-model play data size")
def _(ev):
    return [("only: |1,000| trajectories", ev.lit(PIPE, "def build_robot(name, seed, zdim=32, iso=1.0, n_traj=1000", value=1000)),
            ("trajectories of |40| steps", ev.lit(PIPE, "n_traj=1000, T=40", value=40))]


@claim("setup-calib", "~disjoint lists are used", "Calibration sets and their seeds")
def _(ev):
    return [("(seed |777|", ev.lit(PIPE, "CALIB_TRAIN_SEED = 777")), ("|2,048| poses", ev.lit(PIPE, "calibration_set(2048", value=2048)),
            ("(seed |333|", ev.lit(MAIN, "calib_fit_seed=333", value=333)), ("|512| poses)", ev.lit(MAIN, "\"--n_fit\", type=int, default=512", value=512)),
            ("(seed |444|", ev.lit(MAIN, "calib_test_seed=444", value=444)), ("|1,000| poses)", ev.lit(MAIN, "cal_test = calibration_set(1000", value=1000))]


@claim("setup-key", "~penalty by 5-fold CV", "Ridge key penalty chosen by 5-fold cross-validation")
def _(ev):
    return [("by |5|-fold", ev.lit(KEY, "folds=5", value=5))]


@claim("setup-gate", "~Deploy if ≤ 0.10", "Gate threshold")
def _(ev):
    return [("Deploy if ≤ |0.10|", ev.lit(MAIN, "\"--gate\", type=float, default=0.10", value=0.10))]


@claim("setup-mpc", "~Random-shooting MPC", "MPC settings used in the experiments")
def _(ev):
    ev.lit(MAIN, "mpc=dict(n_cand=256, H=3, lam=10.0, margin=0.08, T=80)")
    return [("(|256| candidate", 256), ("horizon |3|", 3), ("below |0.08|", 0.08)]


@claim("setup-recipe", "~-dimensional world part", "World latent size and per-stream split")
def _(ev):
    return [("an |8|-dimensional", ev.lit(MAIN, "\"--zw\", type=int, default=8", value=8)),
            ]


@claim("setup-streams", "~Per-stream encoders: the end-effector", "v2 per-stream split of the 8-d world latent")
def _(ev):
    zw = ev.js("runs/20261205-121047/config.json", "config", "zw"); st = ev.js("runs/20261205-121047/config.json", "config", "streams")
    ev.lit(WM, "self.enc_ext = mlp(obs_dim - split - 2, hid, zw - streams)")
    return [("(|2| + 6 dimensions)", st), ("(2 + |6| dimensions)", zw - st)]


@claim("tests", "~Checks of the machinery", "Unit tests: geodesic labels vs brute force; key math on synthetic data",
       origin=["code/tests/test_geodesic.py::def brute(p, g, c, r, n=720):", "code/tests/test_keys.py::Zr = 2.5 * Zd @ Q + b_true"])
def _(ev):
    G, K = "tests/out/test_geodesic.txt", "tests/out/test_keys.txt"
    return [("within |3.86e-06|", ev.lit(G, "3.86e-06")), ("over |60| random", ev.lit(G, "over 60 random", value=60)),
            ("rotation to |1.78e-14|", ev.lit(K, "1.78e-14")), ("scale of |2.5| (", ev.lit(K, "(true 2.5)", value=2.5)),
            ("(|2.500000| recovered)", ev.lit(K, "recovered scale 2.500000", value=2.5)),
            ("one frame to |7.98e-17|", ev.lit(K, "7.98e-17"))]
