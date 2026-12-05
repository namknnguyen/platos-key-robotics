"""Register the synthetic 3D camera pilot in the Antioch starter."""

import sys
from pathlib import Path

import antioch


@antioch.scenario(tags=["t4", "pilot", "3d"], capture=False, config=None)
def t4_pixels3d(run: antioch.ScenarioRun) -> None:
    """Run the exploratory Panda/UR5e to SO-101 RGB transfer."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lanes.t4_pixels3d.pilot import run_pilot

    run_pilot(run)
