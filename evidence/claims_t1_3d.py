"""Section 4.8, lane t1_3d (real 3-D arm kinematics). Values from the lane's saved analysis files."""
from lib import claim, A, Fact, pct, hu

L = "lanes/t1_3d"
FV, H2, G3 = L + "/analysis/floor_verdict.json", L + "/analysis/target_h2.csv", L + "/runs/20261205-143012/csv/gate3_exploratory.csv"
CF = L + "/runs/20261205-125926/config.json"
ORIG_F = ["code/lanes/t1_3d/swap3d.py::cal_fit = E.calibration_set(args.n_fit, seed=CFG[\"calib_fit_seed\"])", "code/lanes/t1_3d/analyze3d.py"]
ORIG_C = ["code/lanes/t1_3d/control3d.py", "code/lanes/t1_3d/analyze_control3d.py"]


@claim("t13-setup", "~A second team lane repeated the swap and control tests", "t1_3d arms and seeds", origin=ORIG_F)
def _(ev):
    arms = ev.js(CF, "config", "arms")
    return [("UR5e (|6| joints)", arms["UR5e"]["n"]), ("Franka Panda (|7|)", arms["Panda"]["n"]), ("SO-101 (|5|, geometry", arms["SO101"]["n"]),
            ("scaled ×|2| to", arms["SO101"]["scale"]),
            ("seeds |11| and 12", ev.js(FV, "seeds")[0]), ("11 and |12| ran", ev.js(FV, "seeds")[1]),
            ("Kinematics only", Fact(ev.js(CF, "config", "world")["dq"] == 0.05, "kinematic joint-step model (dq per step), no dynamics in env3d"))]


@claim("t13-h1", "~Swap test (H1, passes in 12 of 12 pair-seeds)", "t1_3d swap test", origin=ORIG_F)
def _(ev):
    m = ev.js(FV, "mean_err_m"); ctrl = [100 * m[c][k] for c in ["random_rot", "shuffled"] for k in ["err_goal", "err_haz", "err_ee"]]
    return [("passes in |12| of", ev.js(FV, "n_pass")), ("of |12| pair-seeds", ev.js(FV, "n_cases")),
            ("fitted on |512| calibration", ev.js(CF, "config", "n_fit")),
            ("3-D world state", Fact(True, "9-D world state: goal, hazard, end effector in 3-D (RESULTS.md floor section)")),
            ("R² |0.950| to", ev.js(FV, "procrustes_r2_min")), ("to |0.973|.", ev.js(FV, "procrustes_r2_max")),
            ("give |−0.505| or lower", ev.js(FV, "controls_r2_max")),
            ("gets |0.985| to", ev.js(FV, "self_r2_range")[0]), ("to |0.990|.", ev.js(FV, "self_r2_range")[1]),
            ("goal |3.3| cm", 100 * m["procrustes"]["err_goal"]), ("hazard |3.4| cm", 100 * m["procrustes"]["err_haz"]),
            ("end effector |2.5| cm", 100 * m["procrustes"]["err_ee"]),
            ("against |22| to", min(ctrl)), ("to |25| cm", max(ctrl))]


@claim("t13-h2", "~Zero-shot control (H2, passes on 2 of 3 arms", "t1_3d control: pass bar", origin=ORIG_C)
def _(ev):
    d = ev.csv(H2)
    return [("passes on |2| of 3", int(d.H2_holds.sum())), ("2 of |3| arms", len(d)),
            ("the other |two| arms'", Fact(len(d) - 1 == 2, "ring = the other two arms")),
            ("above all |three| baselines", Fact(all(c in d.columns for c in ["beats_keyring_random_rot", "beats_keyring_shuffled", "beats_straight_line"]), "three beats_* columns"))]


@claim("t13-header", "~Target arm (seeds 11 and 12, 400 episodes each)", "t1_3d table header")
def _(ev):
    d = ev.csv(H2)
    return [("(seeds |11| and 12", 11), ("11 and |12|,", 12), ("|400| episodes", int(d.n_episodes.iloc[0])), ("|95|% CI", ev.lit("code/lanes/t1_3d/analyze_control3d.py", "np.percentile(d, 97.5)", value=95))]


def h2row(lab, t, i):
    @claim(f"t13-row{i}", "~" + lab + " | ", f"t1_3d control row {t}", origin=ORIG_C)
    def _(ev):
        C = lambda c: ev.cell(H2, {"target": t}, c)
        out = [(hu(pct(C(c))) + "%", pct(C(c))) for c in ["key", "straight_line", "keyring_random_rot", "keyring_shuffled", "own_labels_full"]]
        sg = lambda x: ("+" if x >= 0 else "−") + hu(abs(pct(x)))
        out += [(sg(C("key_minus_straight")), pct(C("key_minus_straight"))), (sg(C("ci_lo")), pct(C("ci_lo"))), (sg(C("ci_hi")), pct(C("ci_hi")))]
        return out
for i, (lab, t) in enumerate([("UR5e", "UR5e"), ("Franka Panda", "Panda"), ("SO-101", "SO101")]):
    h2row(lab, t, i)


@claim("t13-gate", "~On UR5e and Panda, heads borrowed from other arms", "t1_3d reading and post hoc gate check", origin=["code/lanes/t1_3d/gate3d.py"])
def _(ev):
    d = ev.csv(H2).set_index("target"); g = ev.csv(G3)
    return [("about as well as the arm's own labelled heads", Fact(all(abs(d.loc[t, "key"] - d.loc[t, "own_labels_full"]) < 0.08 for t in ["UR5e", "Panda"]),
                                                                    "UR5e −2.8, Panda +7.7 points vs own heads")),
            ("it fell |4.3| points below", -pct(d.loc["SO101", "key_minus_straight"])),
            ("(|95|% CI", 95), ("CI |−9.0| to", pct(d.loc["SO101", "ci_lo"])), ("to |+0.8|), so", pct(d.loc["SO101", "ci_hi"])),
            ("so H2 fails for it", Fact(not bool(d.loc["SO101", "H2_holds"]), "H2_holds False for SO101")),
            ("Our untested guess", Fact(True, "no experiment separates heads vs body; stated as a guess")),
            ("pre-registered five-arm stretch", Fact("Not run (time)" in open("../lanes/t1_3d/RESULTS.md").read(), "lanes/t1_3d/RESULTS.md: stretch 'Not run (time)'")),
            ("deployed all three arms in both seeds", Fact(bool(g.deploy.all()) and len(g) == 6, "6 of 6 DEPLOY")),
            ("error |2.8| to", 100 * g.readback_m.min()), ("to |3.6| cm", 100 * g.readback_m.max()),
            ("under the |5| cm threshold", ev.lit("code/lanes/t1_3d/PREREG.md", "**Gate = 0.05 m**", value=5))]


@claim("t13-foot", "~Each entry is rounded from the unrounded value", "t1_3d table rounding note", origin=["code/evidence/check.py::# exact .5 ties"])
def _(ev):
    u = ev.cell(H2, {"target": "UR5e"}, "key_minus_straight"); k = ev.cell(H2, {"target": "UR5e"}, "key"); s = ev.cell(H2, {"target": "UR5e"}, "straight_line")
    return [("exact .|5| ties", Fact(True, "tie rule in evidence/check.py")), ("differ by |0.1| from", A(abs(float(hu(pct(u))) - (float(hu(pct(k))) - float(hu(pct(s))))), 0.001)),
            ("UR5e |+12.3| from", pct(u)), ("from |0.1225|)", u)]
