"""Register an Antioch scenario with the project root on the remote import path."""
import sys
from pathlib import Path

import antioch


@antioch.scenario(tags=["t4", "confirmatory"], capture=False, config=None)
def t4_confirm(run: antioch.ScenarioRun, seed: int = 41) -> None:
    """Synthetic cross-robot transfer, one preregistered seed per run."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "robokey").is_dir() and (parent / "lanes/t4_pixels/confirm.py").is_file():
            sys.path.insert(0, str(parent))
            break
    from lanes.t4_pixels.confirm import run_confirm

    run_confirm(run, seed)
