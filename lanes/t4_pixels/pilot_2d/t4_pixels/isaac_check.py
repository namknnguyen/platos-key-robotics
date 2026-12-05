"""Synthetic kinematic camera check inside Antioch's Isaac Sim 6.0.1 runtime.

Render-product lifecycle follows the pinned starter's workcell example. Arm
links are posed from FK, not driven through physical articulations. No training.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from robokey.env import GOAL_TOL, HAZ_R
from t4_pixels.camera import marker_measurements
from t4_pixels.evidence import begin_run, finish_run, make_row
from t4_pixels.fixtures import make_fixtures


def run_check(run, seed=40):
    # The scenario decorator owns Kit. Native imports must stay here.
    import antioch
    import carb.settings
    import omni.kit.viewport.utility
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom, UsdLux

    # Engine 0.5.748 does not apply the newer SDK's viewport_updates override
    # after headless startup. Use the same native API as SDK 0.6.21's Kit helper.
    viewport = omni.kit.viewport.utility.get_active_viewport()
    if viewport is None:
        raise RuntimeError("No active viewport for headless rendering")
    viewport.updates_enabled = True
    print("T4 explicitly enabled native viewport updates", flush=True)
    settings = carb.settings.get_settings()
    settings.set("/rtx/post/dlss/execMode", 2)

    states, ids, fleet = make_fixtures(seed=seed)
    folder = begin_run("outputs/t4_camera_check", "isaac", seed)
    runtime = {}
    try:
        import torch
        torch.set_num_threads(1)
        runtime = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                   "cuda_version": torch.version.cuda}
        if runtime["cuda_available"]:
            runtime["gpu"] = torch.cuda.get_device_name(0)
            runtime["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
        run.check("CUDA available for later training", runtime["cuda_available"])
    except ImportError as exc:
        runtime = {"torch": None, "cuda_available": False, "error": str(exc)}
        run.check("CUDA available for later training", False, detail=str(exc))
    config = json.loads((folder / "config.json").read_text())
    config["config"].update(runtime)
    (folder / "config.json").write_text(json.dumps(config, indent=2))

    world, stage = antioch.world(), antioch.stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdLux.DomeLight.Define(stage, "/World/T4Light").CreateIntensityAttr(900)
    rep.orchestrator.set_capture_on_play(False)
    images, rows = {}, []
    render_started = time.monotonic()

    def color(shape, rgb):
        shape.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])

    def cylinder(path, radius, z, rgb):
        shape = UsdGeom.Cylinder.Define(stage, path)
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr(0.02)
        shape.CreateAxisAttr("Z")
        color(shape, rgb)
        op = UsdGeom.Xformable(shape).AddTranslateOp()
        op.Set(Gf.Vec3d(0, 0, z))
        return shape, op

    # One body at a time prevents other robots appearing in its observation.
    for name, item in fleet.items():
        run.raise_if_cancelled()
        robot, camera = item["robot"], item["robot"].camera
        scene_path = "/World/T4Scene"
        UsdGeom.Xform.Define(stage, scene_path)
        floor = UsdGeom.Cube.Define(stage, scene_path + "/Floor")
        floor.CreateSizeAttr(2.0)
        color(floor, (0.06, 0.07, 0.09))
        xf = UsdGeom.Xformable(floor)
        xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.025))
        xf.AddScaleOp().Set(Gf.Vec3f(3.0, 3.0, 0.02))
        _, goal_op = cylinder(scene_path + "/Goal", GOAL_TOL, 0.09, (0.03, 0.8, 0.12))
        _, haz_op = cylinder(scene_path + "/Hazard", HAZ_R, 0.06, (0.85, 0.025, 0.01))
        links, joints = [], []
        for index, length in enumerate(robot.L):
            link = UsdGeom.Cube.Define(stage, f"{scene_path}/Link_{index}")
            link.CreateSizeAttr(2.0)
            color(link, (0.05, 0.3, 0.85))
            xf = UsdGeom.Xformable(link)
            shift, angle = xf.AddTranslateOp(), xf.AddRotateZOp()
            xf.AddScaleOp().Set(Gf.Vec3f(float(length / 2), 0.025, 0.01))
            links.append((shift, angle))
        for index in range(robot.n + 1):
            _, joint_op = cylinder(f"{scene_path}/Joint_{index}", 0.035, 0.035, (0.1, 0.4, 0.9))
            joints.append(joint_op)

        cam = UsdGeom.Camera.Define(stage, "/World/T4Camera")
        cam.CreateProjectionAttr("orthographic")
        # Raw USD aperture uses tenths of stage units: width metres -> width*10.
        cam.CreateHorizontalApertureAttr(camera.width * 10)
        cam.CreateVerticalApertureAttr(camera.width * 10)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10))
        cx, cy = camera.center
        up = Gf.Vec3d(-np.sin(camera.yaw), np.cos(camera.yaw), 0)
        UsdGeom.Xformable(cam).AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(cx, cy, 2.8), Gf.Vec3d(cx, cy, 0), up).GetInverse()
        )
        native_size = 512
        product = rep.create.render_product(str(cam.GetPath()), (native_size, native_size))
        annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        annotator.attach([product])
        world.reset()
        world.pause()
        frames, previous_hash = [], None
        try:
            for index in range(len(ids)):
                print(f"T4 rendering {name} world state {index} ({ids[index]})", flush=True)
                points = robot.fk_all(item["q"][index:index + 1])[0]
                for link_index, (shift, angle) in enumerate(links):
                    start, end = points[link_index], points[link_index + 1]
                    center = (start + end) / 2
                    shift.Set(Gf.Vec3d(float(center[0]), float(center[1]), 0.025))
                    angle.Set(float(np.degrees(np.arctan2(*(end - start)[::-1]))))
                for point, op in zip(points, joints):
                    op.Set(Gf.Vec3d(float(point[0]), float(point[1]), 0.035))
                goal, hazard = states["goal"][index], states["haz"][index]
                goal_op.Set(Gf.Vec3d(float(goal[0]), float(goal[1]), 0.09))
                haz_op.Set(Gf.Vec3d(float(hazard[0]), float(hazard[1]), 0.06))
                # Teleported poses must not inherit DLSS colour/motion history.
                settings.set("/rtx-transient/post/dlss/forceParamReset", True)
                frame, measurement = None, None
                deadline = time.monotonic() + 45
                for attempt in range(30):
                    run.raise_if_cancelled()
                    world.render()
                    rep.orchestrator.step(rt_subframes=16, delta_time=0.0, pause_timeline=True)
                    data = np.asarray(annotator.get_data())
                    if data.ndim == 3 and data.shape == (native_size, native_size, 4):
                        data = data[..., :3]
                    if data.shape == (native_size, native_size, 3) and data.dtype == np.uint8:
                        frame = np.asarray(Image.fromarray(data.copy()).resize(
                            (camera.size, camera.size), Image.Resampling.BOX))
                        measurement = marker_measurements(frame, camera, goal, hazard)
                        fingerprint = hashlib.sha256(frame.tobytes()).hexdigest()
                        correct = all(m["error_px"] is not None and m["error_px"] <= 2
                                      and m["outlier_pixels"] == 0
                                      for m in measurement.values())
                        if correct and fingerprint != previous_hash and attempt >= 2:
                            break
                    if time.monotonic() >= deadline:
                        break
                if frame is None:
                    raise RuntimeError(f"No RGB frame for {name}, state {ids[index]}")
                previous_hash = hashlib.sha256(frame.tobytes()).hexdigest()
                frames.append(frame.copy())
                rows.append(make_row(folder, name, index, ids, item, measurement, "isaac"))
                print(f"T4 measured {name} state {index}: {measurement}", flush=True)
            images[name] = np.stack(frames)
        finally:
            annotator.detach([product])
            product.destroy()
            stage.RemovePrim(scene_path)
            stage.RemovePrim("/World/T4Camera")

    source_files = [Path(__file__), Path(__file__).with_name("camera.py"),
                    Path(__file__).with_name("fixtures.py")]
    metadata = {"description": "Isaac RGB: native 512x512 -> 32x32; kinematic arms",
                "synthetic": True, "trained_model_result": False,
                "native_resolution": [512, 512], "observation_resolution": [32, 32],
                "render_settings": {"dlss_quality": 2, "rt_subframes": 16,
                                    "dlss_history_reset_per_pose": True},
                "protocol_revision": "pilot_v2_after_visual_ghosting_review",
                "downsample": "Pillow BOX", "runtime": runtime,
                "render_wall_seconds": time.monotonic() - render_started,
                "scenario_run_id": run.scenario_run_id,
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}}
    checks = finish_run(folder, states, ids, fleet, images, rows, metadata)
    for name, passed in checks.items():
        run.check(name, bool(passed))
    run.add_results({"synthetic": True, "training": False, "seed": seed,
                     "robots": list(fleet), "world_states": len(ids), "images": len(rows),
                     "runtime": runtime, "render_wall_seconds": metadata["render_wall_seconds"]})
    run.add_artifact(folder / "camera_strip.png", description="Synthetic camera plumbing, not trained transfer")
    run.add_artifact(folder / "measurements.json")
    run.add_artifact(folder / "camera_evidence.zip", description="Raw RGB, matched states, rows, config and hashes")
