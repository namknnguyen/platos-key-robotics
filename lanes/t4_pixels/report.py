"""Summarize both verified preregistered seeds and write the lane's results."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (41, 42)
BODIES = ("A2", "B3", "C4")


def rows(seed, name):
    with (HERE / "runs" / f"seed{seed}" / "csv" / f"{name}.csv").open() as handle:
        return list(csv.DictReader(handle))


def read_results():
    data = []
    for seed in SEEDS:
        folder = HERE / "runs" / f"seed{seed}"
        summary = json.loads((folder / "summary.json").read_text())
        gates = {r["target"]: r for r in rows(seed, "gates") if r["kind"] == "target"}
        agreement = {r["target"]: r for r in rows(seed, "gate_agreement")}
        scores = {(r["target"], r["method"]): r for r in rows(seed, "task_scores")}
        pairs = rows(seed, "swaps")
        data.append((seed, summary, gates, agreement, scores, pairs))
    return data


def main():
    data = read_results()
    won = sum(s["pair_wins"] for _, s, *_ in data)
    confusion = {
        (gate, useful): 0 for gate in (False, True) for useful in (False, True)
    }
    for _, _, _, decisions, _, _ in data:
        for row in decisions.values():
            confusion[row["deploy"] == "True", row["transfer_useful"] == "True"] += 1
    lines = [
        "# Results · synthetic cross-robot pixel transfer",
        "",
        f"The registered comparison covered three arms on fresh seeds 41 and 42. The fitted key beat both controls in **{won}/12 ordered pair-seeds**. The floor measurements are complete. The alignment target required all 12 wins and was "
        + ("met." if won == 12 else "missed."),
        "",
        "The question was whether a new arm seeing a scene through its own camera could borrow what two other arms had learned. The two predictions were the clearance between the gripper and the hazard, and the remaining path cost to reach the goal around that hazard. The models also had joint and gripper-position sensors.",
        "",
        "## Decisions on new robots",
        "",
        "| Seed | Target | Goal error | Hazard error | EE error | Gate | Keyed cost R² | Keyed clearance R² | Both heads useful | Fallback |",
        "|---:|---|---:|---:|---:|---|---:|---:|---|---|",
    ]
    for seed, summary, gates, decisions, scores, _ in data:
        for n in BODIES:
            g, d, s = gates[n], decisions[n], scores[n, "procrustes"]
            verdict = "Accept" if d["deploy"] == "True" else "Reject"
            lines.append(
                f"| {seed} | {n} | {float(g['goal']):.3f} | {float(g['hazard']):.3f} | {float(g['ee']):.3f} | {verdict} | {float(s['value_r2']):.3f} | {float(s['clearance_r2']):.3f} | {d['transfer_useful']} | {d['fallback']} |"
            )
    lines += [
        "",
        "Goal, hazard and end-effector (EE) errors are median Euclidean distances in simulation world units. The gate accepts when every median is at most 0.10. Each target has 64 fresh episodes. The joint transfer criterion requires a positive R² for each borrowed task head, with each beating both controls. Fallback means the library used both candidates after both failed their member checks.",
        "",
    ]
    for label, metric in (
        ("Distance from the hazard", "clearance_r2"),
        ("Cost-to-go", "value_r2"),
    ):
        keyed = [
            float(scores[n, "procrustes"][metric])
            for _, _, _, _, scores, _ in data
            for n in BODIES
        ]
        above_controls = sum(
            float(scores[n, "procrustes"][metric])
            > max(
                0,
                float(scores[n, "shuffled"][metric]),
                float(scores[n, "random_rot"][metric]),
            )
            for _, _, _, _, scores, _ in data
            for n in BODIES
        )
        lines.append(
            f"- {label} had a keyed R² of {min(keyed):.3f} to {max(keyed):.3f}. It beat the constant-mean predictor and both controls in {above_controls}/6 cases."
        )
    lines += [
        "",
        "| Gate | Both heads useful | Joint criterion missed |",
        "|---|---:|---:|",
        f"| Accept | {confusion[True, True]} | {confusion[True, False]} |",
        f"| Reject | {confusion[False, True]} | {confusion[False, False]} |",
        "",
        f"The gate agreed with the independent play criterion in {confusion[True, True] + confusion[False, False]}/6 cases. Each arm appears in both seeds. The comparisons are descriptive.",
    ]
    if not (confusion[True, True] + confusion[True, False]):
        lines.append(
            "Every gate verdict was a rejection, so these runs cannot establish whether the gate can identify transfers to accept."
        )
    missed = [
        f"{n} on seed {seed} (cost-to-go R² {float(scores[n, 'procrustes']['value_r2']):.3f})"
        for seed, _, _, decisions, scores, _ in data
        for n in BODIES
        if decisions[n]["deploy"] == "False" and decisions[n]["transfer_useful"] == "True"
    ]
    if missed:
        lines.append("The gate rejected useful transfers for " + " and ".join(missed) + ".")
    lines += [
        "",
        "## Directed world-state swaps",
        "",
    ]
    for seed, summary, *_, pairs in data:
        keyed = [float(r["r2"]) for r in pairs if r["method"] == "procrustes"]
        lines.append(
            f"- Seed {seed} had {summary['pair_wins']}/6 wins against both controls. Keyed R² ranged from {min(keyed):.3f} to {max(keyed):.3f}."
        )
    lines += [
        "",
        "| Seed | Input → probe owner | Fitted key R² | Random rotation R² | Shuffled anchors R² | Own-body probe R² |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for seed, _, _, _, _, pairs in data:
        bykey = {
            (r["input_robot"], r["probe_owner"], r["method"]): float(r["r2"])
            for r in pairs
        }
        for a in BODIES:
            for b in BODIES:
                if a != b:
                    lines.append(
                        f"| {seed} | {a} → {b} | {bykey[a, b, 'procrustes']:.3f} | {bykey[a, b, 'random_rot']:.3f} | {bykey[a, b, 'shuffled']:.3f} | {bykey[b, b, 'self']:.3f} |"
                    )
    lines += [
        "",
        "Scores use all six world coordinates. The own-body column evaluates the same probe on its native robot. The two seeds share calibration scenes by design. The tests measure offline readback and prediction on synthetic play. Physical execution and closed-loop reaching require separate experiments.",
        "",
        "![Synthetic camera views, calibration gate and held-out task scores](transfer.png)",
        "",
        "## Evidence",
        "",
        "The [preregistration](https://github.com/namknnguyen/platos-key-robotics/blob/ff78beba98b5c2aa039d80453c51bce6d7ed7ef1/lanes/t4_pixels/PREREG.md) was committed before both runs. The seed-40 pilot informed the design and contributes no rows here. [Training](training.py), [swaps, gates and scoring](confirm.py), [independent verifier](verify.py), [table generator](report.py) and [figure generator](figure.py) are included. The NumPy cameras and image world model were developed during the pilot. The existing core supplies kinematics, play, model components, key fitting and supervised heads.",
        "",
    ]
    for seed, summary, *_ in data:
        p = f"runs/seed{seed}"
        record = json.loads((HERE / p / "scenario.json").read_text())
        lines.append(
            f"- Seed {seed} used {summary['n_fit']} fit anchors and {summary['n_check']} check scenes. Antioch run `{record['scenario_run_id']}`. [Swaps and self baselines]({p}/csv/swaps.csv), [gate medians]({p}/csv/gates.csv), [task scores and controls]({p}/csv/task_scores.csv), [gate agreement]({p}/csv/gate_agreement.csv), [episode rows]({p}/csv/episodes.csv), [raw predictions]({p}/predictions.npz), [source and run hashes]({p}/config.json)."
        )
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
