"""Stage the original F6 CUDA source and optionally reassemble the saved evidence."""
import argparse
import json
from pathlib import Path
from shutil import copy2, copytree

ANTIOCH = Path(__file__).resolve().parent
LANE = ANTIOCH.parent


def stage(destination, with_evidence):
    copytree(ANTIOCH / "source", destination)
    if not with_evidence:
        return

    records = ANTIOCH / "records"
    for path in records.glob("*.json"):
        copy2(path, destination / path.name)
    bundle_lane = destination / "lanes/t2_rl"
    cache = bundle_lane / ".cache"
    (cache / "world").mkdir(parents=True)
    for path in sorted(records.glob("seed_*_complete.json")):
        seed = json.loads(path.read_text())
        prepare_id = seed["prepare_run"]
        for run_id in (prepare_id, seed.get("ppo_run")):
            if run_id is not None:
                copytree(LANE / "runs" / run_id, bundle_lane / "runs" / run_id,
                         ignore=lambda _folder, names: set(names) & {"models", "antioch.log"})
        for checkpoint in (LANE / "runs" / prepare_id / "models").glob("*.pt"):
            folder = cache if checkpoint.stem == prepare_id else cache / "world"
            copy2(checkpoint, folder / checkpoint.name)

    analysis = destination / "analysis"
    analysis.mkdir()
    for filename in ("summary.json", "gates.csv", "policy_export_verification.json"):
        copy2(LANE / "analysis" / f"f6_{filename}", analysis / filename)
    copy2(LANE / "figures/F6_learning_curves.png", analysis / "F6_learning_curves.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory to create")
    parser.add_argument("--with-evidence", action="store_true", help="Include the recorded runs and models")
    args = parser.parse_args()
    stage(args.destination, args.with_evidence)
