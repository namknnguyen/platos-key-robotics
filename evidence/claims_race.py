"""Section 4.7, head-start race (addendum E, exploratory)."""
from lib import claim, A, Fact, pct

RUN = "runs/20261205-144958"; CFG = RUN + "/config.json"
S, CUR, KT = "analysis/race/race_summary.csv", "analysis/race/race_curve_median.csv", "analysis/race/key_times.csv"
ORIG = ["code/experiments/headstart_race.py::heads = {lab: train_head(Zlib",
        "code/experiments/analyze_extra.py::if what == \"race\":"]
f2 = lambda x: f"{x:.2f}"


def S_(ev, head, method, n, col):
    return ev.cell(S, {"head": head, "method": method, "n_labels": n}, col)


def kz(ev, head):
    return S_(ev, head, "scratch", 100, "keyed_zeroshot_r2_median")


@claim("race-design", "~new robot, keyed into a KeyRing built from the other five", "Race design", origin=ORIG)
def _(ev):
    ck = ev.js(CFG, "config", "checkpoints"); r = ev.csv(RUN + "/csv/race.csv")
    nl = sorted(x for x in r.n_labels.unique() if x > 0)
    out = [("v2 seed-|3| fleet", Fact("_s3_streams2" in ev.js(CFG, "config", "ring"), "ring file is the v2 (streams2) seed-3 cache")),
           ("On |10,000| held-out", ev.js(CFG, "config", "n_test")),
           ("scratch on |100|,", nl[0]), ("|1,000| or all", nl[1]), ("all |31,000| of", nl[2])]
    ctx = ["at |0|, 25", "0, |25|, 50", "25, |50|, 100", "50, |100|, 200", "100, |200|, 500", "200, |500|, 1,000", "500, |1,000| and", "and |2,000| gradient"]
    out += [(c, v) for c, v in zip(ctx, ck)]
    out += [("over the |6| robots", r.target.nunique()), ("laptop, |4| threads", ev.js(CFG, "config", "threads"))]
    return out


@claim("race-header", "~Median of 6 robots |", "Race table header")
def _(ev):
    r = ev.csv(RUN + "/csv/race.csv"); nl = sorted(x for x in r.n_labels.unique() if x > 0)
    return [("Median of |6| robots", r.target.nunique()), ("Scratch, |100| labels", nl[0]), ("Scratch, |1,000| labels", nl[1]),
            ("Scratch, |31,000| labels", nl[2]), ("fine-tune, |1,000| labels", nl[1])]


def r2row(head, lab, cid):
    @claim(cid, "~" + lab, f"Race table: {head} R² by condition", origin=ORIG)
    def _(ev):
        out = []
        if head == "v":
            out.append(("after |2,000| steps", max(ev.js(CFG, "config", "checkpoints"))))
        vals = [kz(ev, head), S_(ev, head, "scratch", 100, "r2_final_median"), S_(ev, head, "scratch", 1000, "r2_final_median"),
                S_(ev, head, "scratch", 31000, "r2_final_median"), S_(ev, head, "keyed_finetune", 1000, "r2_final_median")]
        out += [(f2(v), v) for v in vals]
        return out
r2row("v", "Value R² (keyed zero-shot: no training", "race-v")
r2row("clr", "Clearance R² (same)", "race-c")


def matchrow(head, lab, cid):
    @claim(cid, "~" + lab, f"Race table: robots where scratch reaches the keyed zero-shot {head} R²", origin=ORIG)
    def _(ev):
        out = []
        for n in [100, 1000, 31000]:
            m, k = S_(ev, head, "scratch", n, "matched"), S_(ev, head, "scratch", n, "n")
            out += [(f"{int(m)}", m), (f"of {int(k)}", k)]
        return [(t if not t.startswith("of") else "of |" + t[3:] + "|", v) for t, v in out]
matchrow("v", "Robots where scratch reaches the keyed zero-shot value R²", "race-vm")
matchrow("clr", "Robots where scratch reaches the keyed zero-shot clearance R²", "race-cm")


@claim("race-b1", "~With 100 labels of its own", "Labels needed to match the keyed head", origin=ORIG)
def _(ev):
    return [("With |100| labels", 100), ("any of the |6|", S_(ev, "v", "scratch", 100, "n")),
            ("did not reach the keyed zero-shot R² on any", Fact(S_(ev, "v", "scratch", 100, "matched") == 0, "matched = 0 of 6 at 100 labels")),
            ("within |2,000| steps", max(ev.js(CFG, "config", "checkpoints"))),
            ("With |1,000| labels it did on all 6", 1000), ("on all |6|", S_(ev, "v", "scratch", 1000, "matched")),
            ("by the |500|-step checkpoint", S_(ev, "v", "scratch", 1000, "steps_to_match_median")),
            ("(median |0.56| s", S_(ev, "v", "scratch", 1000, "seconds_to_match_median")),
            ("key between |100| and", 100), ("and |1,000| of the", 1000),
            ("at |300| labels in", 300),
            ("in |11| of 12 v2", int((ev.csv("analysis/v2/label_equivalent.csv").label_equivalent == 300).sum())),
            ("11 of |12| v2", len(ev.csv("analysis/v2/label_equivalent.csv")))]


@claim("race-b2", "~The saving is labels, not compute", "A head trains in seconds", origin=ORIG)
def _(ev):
    sec = ev.csv(S).seconds_final_median
    return [("a head trains in seconds here", Fact(sec.max() < 10, f"slowest median 2,000-step training {sec.max():.1f} s"))]


@claim("race-b3", "~When labels exist, the keyed head is a better starting point", "Fine-tuned keyed head vs scratch at 25 steps", origin=ORIG)
def _(ev):
    c = ev.csv(CUR); g = lambda m, n, s: float(c[(c["head"] == "v") & (c.method == m) & (c.n_labels == n) & (c.step == s)].r2.iloc[0])
    return [("with |1,000| labels, after", 1000), ("after |25| steps", 25),
            ("R² |0.97| against", g("keyed_finetune", 1000, 25)), ("against |0.61| for", g("scratch", 1000, 25)),
            ("With |100| labels, fine-tuning", 100), ("(|0.96| to", g("keyed_finetune", 100, 0)), ("to |0.95| after", g("keyed_finetune", 100, 2000)),
            ("after |2,000| steps)", 2000)]


@claim("race-cost", "~Cost of a key.", "Key fitting and ring build times", origin=["code/experiments/headstart_race.py::heads = {lab: train_head(Zlib"])
def _(ev):
    k = ev.csv(KT); ratio = float((k.mlp_key_ms / k.rotation_key_ms).median())
    return [("a median |0.37| ms", float(k.rotation_key_ms.median())), ("(|0.17| to", float(k.rotation_key_ms.min())), ("to |0.99| ms)", float(k.rotation_key_ms.max())),
            ("Ridge took |2.9| to", float(k.ridge_key_ms.min())), ("to |17.6| ms", float(k.ridge_key_ms.max())),
            ("took |1.3| to", float(k.mlp_key_ms.min()) / 1000), ("to |3.8| s", float(k.mlp_key_ms.max()) / 1000),
            ("about |5,500| times", A(ratio, 100)),
            ("from |five| members", Fact(len(set(k.target)) - 1 == 5, "each ring has the other 5 of 6 robots")),
            ("heads of |3,000| steps", ev.lit("code/experiments/headstart_race.py", "steps=3000, seed=0) for lab in", value=3000)),
            ("took |7| to", float(k.library_build_s.min())), ("to |19| s", float(k.library_build_s.max()))]
