"""Replay the held-out synthetic T4 reach in Antioch and export the recorded comparison."""
from pathlib import Path
import sys

import antioch


@antioch.scenario(tags=["t4", "replay"], capture=False,
                  config=antioch.SimulationConfig(physics_dt=1/60, render_dt=1/60))
def t4_hazard_replay(run: antioch.ScenarioRun):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from t4_hazard_replay.render_replay import make_replay

    make_replay(run)
