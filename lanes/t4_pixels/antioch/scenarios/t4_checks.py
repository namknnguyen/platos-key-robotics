"""Discover t4 scenarios in both the local starter and its remote sync layout."""
import sys
from pathlib import Path

import antioch

project = Path(__file__).resolve().parents[1]
for candidate in (project, project.parent, project.parent.parent):
    if (candidate / "t4_pixels").is_dir() or (candidate / "robokey").is_dir():
        sys.path.insert(0, str(candidate))

@antioch.scenario(
    tags=["t4", "check"], capture=False,
    config=antioch.SimulationConfig(
        physics_dt=1 / 60, render_dt=1 / 60, viewport_updates=True,
    ),
)
def t4_camera_check(run: antioch.ScenarioRun, seed: int = 40) -> None:
    """Synthetic three-camera plumbing check; no training or task result."""
    from t4_pixels.isaac_check import run_check

    run_check(run, seed=seed)


@antioch.scenario(tags=["t4", "training", "pilot"], capture=False, config=None)
def t4_training_pilot(run: antioch.ScenarioRun) -> None:
    """Train three seed-40 CNN world models on synthetic NumPy camera play using CUDA."""
    from t4_pixels.training_pilot import run_pilot

    run_pilot(run)


@antioch.scenario(tags=["t4", "transfer", "pilot"], capture=False, config=None)
def t4_transfer_pilot(run: antioch.ScenarioRun) -> None:
    """Test six ordered pixel-model swaps and three target gates on synthetic pilot seed 40."""
    from t4_pixels.transfer_pilot import run_transfer

    run_transfer(run)
