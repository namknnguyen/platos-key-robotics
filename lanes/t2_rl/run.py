"""Run the registered comparison for one seed; rejected targets stop at the gate."""
import argparse
import json
import subprocess

import torch

from ppo import VARIANTS, experiment
from prepare import LANE, prepare


def registered(seed, target, prepared=None):
    prereg = LANE / "protocol.json"
    committed = subprocess.check_output(
        ["git", "show", "HEAD:lanes/t2_rl/protocol.json"], cwd=LANE, text=True)
    protocol = json.loads(committed)
    if protocol != json.loads(prereg.read_text()) or seed not in protocol["seeds"]:
        raise ValueError("Commit the protocol and use a registered seed")
    if target not in protocol["targets"]:
        raise ValueError("Unregistered target")
    if prepared is None:
        run, accepted = prepare(seed, target)
        if not accepted:
            print(f"Gate rejected {target} for seed {seed}; see {run}.", flush=True)
            return
        prepared = run.name
    run = experiment(seed, target, protocol["updates"], protocol["learning_rate"],
                     list(VARIANTS), prepared)
    print(f"Completed {run}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--target", default="D5")
    p.add_argument("--prepare-run", help="Reuse the same successful preparation after interruption")
    args = p.parse_args()
    torch.set_num_threads(1)
    registered(args.seed, args.target, args.prepare_run)
