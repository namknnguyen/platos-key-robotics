"""Geometric contract tests; no neural training or simulator runtime."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from t4_pixels.camera import CAMERAS, PixelRobot, marker_measurements, render  # noqa: E402


def test_camera_geometry_and_distinct_views():
    points = np.array([[0.1, -0.2], [-0.3, 0.4], [0, 0]])
    projected = []
    for camera in CAMERAS.values():
        uv = camera.project(points)
        np.testing.assert_allclose(camera.unproject(uv), points, atol=1e-12)
        assert ((uv >= 0) & (uv < camera.size)).all()
        projected.append(uv)
    assert all(not np.allclose(projected[0], v) for v in projected[1:])
    np.testing.assert_allclose(CAMERAS["A2"].project([0, 0]), [15.5, 15.5])


def test_pixel_observation_preserves_proprioception_and_geometry():
    goal, hazard = np.array([[0.25, 0.3]]), np.array([[-0.25, -0.3]])
    for name, camera in CAMERAS.items():
        robot = PixelRobot(name)
        q = np.zeros((1, robot.n))
        rgb = render(robot, q, goal, hazard, camera)
        assert rgb.shape == (1, 32, 32, 3) and rgb.dtype == np.uint8
        np.testing.assert_array_equal(rgb, render(robot, q, goal, hazard, camera))
        m = marker_measurements(rgb[0], camera, goal[0], hazard[0])
        assert all(x["pixels"] > 0 and x["error_px"] < 1 for x in m.values())
        obs = robot.observe(q, goal, hazard, noise=0)
        assert obs.shape == (1, robot.obs_dim) and obs.dtype == np.float32
        np.testing.assert_allclose(obs[:, :robot.n], np.sin(q))
        np.testing.assert_allclose(obs[:, robot.n:2 * robot.n], np.cos(q))
        np.testing.assert_allclose(obs[:, 2 * robot.n:2 * robot.n + 2], robot.to_base(robot.fk(q)), atol=1e-6)
        np.testing.assert_allclose(obs[:, 2 * robot.n + 2:], rgb.reshape(1, -1) / 255, atol=1e-7)
        np.testing.assert_array_equal(np.concatenate(robot.groups), np.arange(robot.obs_dim))
        assert not np.array_equal(rgb, render(robot, q, goal + [0.15, -0.1], hazard, camera))


def test_faint_stale_marker_is_rejected_even_when_centroid_passes():
    camera, robot = CAMERAS["A2"], PixelRobot("A2")
    goal, hazard = np.array([[0.25, 0.3]]), np.array([[-0.25, -0.3]])
    frame = render(robot, np.zeros((1, 2)), goal, hazard, camera)[0]
    clean = marker_measurements(frame, camera, goal[0], hazard[0])
    assert all(m["outlier_pixels"] == 0 for m in clean.values())
    frame[2, 2] = [75, 90, 78]  # Below the centroid detector, visibly green.
    stale = marker_measurements(frame, camera, goal[0], hazard[0])
    assert stale["goal"]["error_px"] == clean["goal"]["error_px"]
    assert stale["goal"]["outlier_pixels"] == 1
