"""Shared helpers for the confirmatory results claims (v1 and v2 use the same analysis files)."""
from lib import Fact

MAIN = ["code/experiments/main.py::# ---------------- E3 zero-shot control", "code/experiments/analyze.py::# ---------------- E3 control ----------------"]
SWAP = ["code/experiments/main.py::# ---------------- E1 swap test ----------------", "code/experiments/analyze.py::# ---------------- E1 swap ----------------"]
GATE = ["code/experiments/main.py::# calibration read-back probe: trained only on calibration states", "code/experiments/analyze.py::# ---------------- gate ----------------"]
HEADS = ["code/experiments/main.py::# ---------------- E2 zero-shot head transfer ----------------", "code/experiments/analyze.py::# H3: keyed zero-shot value R2 vs own head with 100 labels"]

p1 = lambda x: f"{100 * x:.1f}"


def summ(ev, tag, *keys):
    return ev.js(f"analysis/{tag}/summary.json", *keys)


def control_row(ev, tag, cond, deploy=True):
    f = f"analysis/{tag}/control_by_condition_deploy.csv"
    return ev.cell(f, {"condition": cond, "deploy": str(deploy)}, "success"), ev.cell(f, {"condition": cond, "deploy": str(deploy)}, "hazard_hit")
