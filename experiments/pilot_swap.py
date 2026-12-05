"""PILOT (exploratory, development seeds only): does a Plato's-Key rotation between two robots'
world-model latents let the recipient read the donor's world state?  Not a confirmatory result."""
import sys, os, time, json, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from robokey.env import ZOO, calibration_set
from robokey.pipeline import build_robot, flat_states, anchors, train_head, head_np, r2
from robokey.key import fit_key, key_residual

zdim = int(sys.argv[1]) if len(sys.argv) > 1 else 32
iso = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
split = bool(int(sys.argv[4])) if len(sys.argv) > 4 else False
zw = int(sys.argv[5]) if len(sys.argv) > 5 else 8
bal = bool(int(sys.argv[6])) if len(sys.argv) > 6 else False
cw = bool(int(sys.argv[7])) if len(sys.argv) > 7 else False
str_ = int(sys.argv[8]) if len(sys.argv) > 8 else 0
import torch; torch.set_num_threads(int(os.environ.get('NT', '4')))
SEED = 0  # development seed
cache = "runs/_cache_pilot"
t0 = time.time()
R = {}
for nm in ZOO:
    R[nm] = build_robot(nm, SEED, zdim=zdim, iso=iso, steps=steps, cache_dir=cache, split=split, zw=zw, balanced=bal, calib_white=cw, streams=str_)
    print(nm, {k: round(v, 4) for k, v in R[nm]["info"].items()}, f"{time.time()-t0:.0f}s", flush=True)

cal_fit = calibration_set(512, seed=111)
cal_test = calibration_set(1000, seed=222)
world_test = np.concatenate([cal_test["goal"], cal_test["haz"], cal_test["ee"]], 1)
Zfit, Ztest, probes = {}, {}, {}
for nm in ZOO:
    Zfit[nm], _ = anchors(R[nm], cal_fit, 1, world_only=split)
    Ztest[nm], _ = anchors(R[nm], cal_test, 2, world_only=split)
    fs = flat_states(R[nm]["data"])
    Zs = R[nm]["model"].encode_np(fs["obs"])
    if split: Zs = Zs[:, :R[nm]["model"].zw]
    probes[nm] = train_head(Zs, fs["world"], steps=2000)

def acc(world_pred, world_true, tol=0.1):
    err = np.linalg.norm((world_pred - world_true).reshape(len(world_true), 3, 2), axis=2)
    return float((err < tol).all(1).mean()), err.mean(0)

rows = []
for d, r in itertools.permutations(ZOO, 2):
    for kind in ["procrustes", "ridge", "random_rot", "shuffled"]:
        key = fit_key(kind, Zfit[d], Zfit[r], np.random.default_rng(0))
        pred = head_np(probes[r], key(Ztest[d]))
        a, e = acc(pred, world_test)
        rows.append(dict(donor=d, recip=r, kind=kind, acc=a, r2=r2(world_test, pred), err_goal=e[0], err_haz=e[1], err_ee=e[2],
                         resid=key_residual(key, Ztest[d], Ztest[r])))
for r in ZOO:
    pred = head_np(probes[r], Ztest[r]); a, e = acc(pred, world_test)
    rows.append(dict(donor=r, recip=r, kind="self", acc=a, r2=r2(world_test, pred), err_goal=e[0], err_haz=e[1], err_ee=e[2], resid=0))
df = pd.DataFrame(rows)
os.makedirs("runs/_pilot", exist_ok=True)
df.to_csv(f"runs/_pilot/swap_z{zdim}_iso{iso}_st{steps}_split{int(split)}_zw{zw}_bal{int(bal)}_cw{int(cw)}" + (f"_streams{str_}" if str_ else "") + ".csv", index=False)
print(df.groupby("kind")[["acc", "r2", "err_goal", "err_haz", "err_ee", "resid"]].median().round(3))
print(df[df.kind == "procrustes"].pivot(index="donor", columns="recip", values="acc").round(2))
print(f"total {time.time()-t0:.0f}s")
