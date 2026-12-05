"""Exploratory (PREREGISTRATION.md addendum E): head-start race on the cached v2 seed-3 KeyRing.
Each of the six robots in turn is the new robot; its library is a ring of the other five. Compares, on 10,000 held-out
states of the new robot: keyed zero-shot heads (0 labels, closed-form key) vs heads trained from scratch on N of its own
labels, and keyed heads fine-tuned on the same N labels; held-out R² at gradient-step checkpoints, with wall-clock.
usage: python3 experiments/headstart_race.py <ring.pt>"""
import sys, os, time, copy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd, torch
torch.set_num_threads(int(os.environ.get("NT", "2")))
from robokey.key import gpa, procrustes, fit_key
from robokey.pipeline import Head, train_head, head_np, r2
from robokey.runlog import new_run, log_event, save_table

ring = torch.load(sys.argv[1], weights_only=False)
CK = [0, 25, 50, 100, 200, 500, 1000, 2000]
BUDGETS = [100, 1000, None]  # None = all remaining labelled play states
RUN = new_run(os.path.join(ROOT, "runs"), config=dict(stage="headstart_race", ring=os.path.basename(sys.argv[1]), checkpoints=CK,
                                                      budgets=[b or "full" for b in BUDGETS], n_test=10000, threads=torch.get_num_threads()))


def race(h, Ztr, Ytr, Zte, Yte, lr, seed, init_stats):
    """train head h on (Ztr, Ytr) and return [(step, r2, seconds)] at the checkpoints."""
    torch.manual_seed(seed)
    Z = torch.as_tensor(Ztr, dtype=torch.float32); Y = torch.as_tensor(Ytr, dtype=torch.float32)[:, None]
    if init_stats:
        h.z_mu.copy_(Z.mean(0)); h.z_sd.copy_(Z.std(0) + 1e-6); h.y_mu.copy_(Y.mean(0)); h.y_sd.copy_(Y.std(0) + 1e-6)
    h.train(); opt = torch.optim.Adam(h.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed); out = []; t0 = time.perf_counter(); n = len(Z)
    for it in range(CK[-1] + 1):
        if it in CK:
            el = time.perf_counter() - t0; h.eval()
            out.append((it, r2(Yte, head_np(h, Zte)[:, 0]), el)); h.train(); t0 = time.perf_counter() - el
        if it == CK[-1]:
            break
        i = torch.randint(0, n, (min(512, n),), generator=g)
        loss = ((h(Z[i]) - Y[i]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    h.eval()
    return out


rows, krows = [], []
names = list(ring.members)
for tgt in names:
    others = [n for n in names if n != tgt]; mt = ring.members[tgt]
    t = time.perf_counter()
    keys, M = gpa([ring.members[n]["Ab"][:ring.n_fit] for n in others])
    Zlib = np.concatenate([keys[i](ring.members[n]["Zw"]) for i, n in enumerate(others)])
    heads = {lab: train_head(Zlib, np.concatenate([ring.members[n][lab] for n in others]), steps=3000, seed=0) for lab in ["v", "clr"]}
    lib_s = time.perf_counter() - t
    t = time.perf_counter(); key = procrustes(mt["Ab"][:ring.n_fit], M); key_ms = 1000 * (time.perf_counter() - t)
    t = time.perf_counter(); fit_key("mlp", mt["Ab"][:ring.n_fit], M, np.random.default_rng(0)); mlp_ms = 1000 * (time.perf_counter() - t)
    t = time.perf_counter(); fit_key("ridge", mt["Ab"][:ring.n_fit], M, np.random.default_rng(0)); ridge_ms = 1000 * (time.perf_counter() - t)
    krows.append(dict(target=tgt, library_build_s=lib_s, rotation_key_ms=key_ms, ridge_key_ms=ridge_ms, mlp_key_ms=mlp_ms))
    rng = np.random.default_rng(11); perm = rng.permutation(len(mt["Zw"])); te, pool = perm[:10000], perm[10000:]
    Zte, Zte_k = mt["Zw"][te], key(mt["Zw"][te])
    for lab in ["v", "clr"]:
        y = mt[lab]; zs = r2(y[te], head_np(heads[lab], Zte_k)[:, 0])
        rows.append(dict(target=tgt, head=lab, method="keyed_zeroshot", n_labels=0, step=0, r2=zs, seconds=0.0))
        for N in BUDGETS:
            idx = pool if N is None else pool[:N]
            for method in ["scratch", "keyed_finetune"]:
                if method == "scratch":
                    h = Head(Zte.shape[1], 1); res = race(h, mt["Zw"][idx], y[idx], Zte, y[te], 1e-3, 0, True)
                else:
                    h = copy.deepcopy(heads[lab]); res = race(h, key(mt["Zw"][idx]), y[idx], Zte_k, y[te], 3e-4, 0, False)
                rows += [dict(target=tgt, head=lab, method=method, n_labels=len(idx), step=s, r2=v, seconds=el) for s, v, el in res]
    print(tgt, f"library {lib_s:.0f}s  key {key_ms:.2f} ms  mlp key {mlp_ms:.0f} ms", flush=True)
save_table(RUN, "race", pd.DataFrame(rows)); save_table(RUN, "keytimes", pd.DataFrame(krows))
print("RUN", RUN)
