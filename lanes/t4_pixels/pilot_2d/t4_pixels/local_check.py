"""CPU-bounded NumPy camera check. Invoke as python -m codex_work.t4_pixels.local_check."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t4_pixels.camera import marker_measurements, render  # noqa: E402
from t4_pixels.evidence import begin_run, finish_run, make_row  # noqa: E402
from t4_pixels.fixtures import make_fixtures  # noqa: E402


def main():
    states, ids, fleet = make_fixtures()
    folder = begin_run(Path(__file__).parent / "runs", "numpy")
    images, rows = {}, []
    for name, item in fleet.items():
        robot = item["robot"]
        frames = render(robot, item["q"], states["goal"], states["haz"], robot.camera)
        images[name] = frames
        for i, frame in enumerate(frames):
            m = marker_measurements(frame, robot.camera, states["goal"][i], states["haz"][i])
            rows.append(make_row(folder, name, i, ids, item, m, "numpy"))
    checks = finish_run(folder, states, ids, fleet, images, rows,
                        {"description": "NumPy orthographic RGB, 32x32; markers above arm",
                         "synthetic": True, "trained_model_result": False})
    print("SYNTHETIC PILOT CAMERA CHECK:", folder)
    print(checks)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
