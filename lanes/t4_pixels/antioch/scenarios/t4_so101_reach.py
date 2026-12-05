"""Record an Alloy-catalog SO-101 moving through an Isaac Sim reach."""

import antioch

DT = 1 / 120
ASSET = "robots/so101-follower"
VERSION = "v2"
ARM_PATH = "/World/SO101"
# Joint naming variants from the pinned starter's SO-101 recording helper.
JOINT_ALIASES = {
    "shoulder_pan": "Rotation",
    "shoulder_lift": "Pitch",
    "elbow_flex": "Elbow",
    "wrist_flex": "Wrist_Pitch",
    "wrist_roll": "Wrist_Roll",
    "gripper": "Jaw",
}


@antioch.scenario(
    tags=["t4", "so101", "3d", "recording"],
    capture=False,
    config=antioch.SimulationConfig(physics_dt=DT, render_dt=DT, viewport_updates=True),
)
def t4_so101_reach(run: antioch.ScenarioRun, camera_backend: str = "viewport") -> None:
    """Scripted motion with measured Isaac Sim joint and gripper telemetry."""
    import csv
    import json
    from pathlib import Path

    import carb.settings
    import numpy as np
    import omni.kit.viewport.utility
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.utils.viewports import set_camera_view
    from PIL import Image, ImageDraw
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

    viewport = omni.kit.viewport.utility.get_active_viewport()
    if viewport is None and camera_backend != "trajectory":
        raise RuntimeError("Isaac viewport is unavailable")
    if viewport is not None:
        viewport.updates_enabled = camera_backend != "trajectory"
    settings = carb.settings.get_settings()
    settings.set("/rtx/post/dlss/execMode", 2)
    world, stage = antioch.world(), antioch.stage()
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500)
    antioch.load_asset(ASSET, prim_path=ARM_PATH, version=VERSION)
    arm_prims = list(Usd.PrimRange(stage.GetPrimAtPath(ARM_PATH)))
    roots = [str(p.GetPath()) for p in arm_prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise RuntimeError(f"Expected one SO-101 articulation, found {roots}")

    body_prims = [p for p in arm_prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    selected = []
    for p in body_prims:
        name = str(p.GetName()).lower()
        if "gripper" in name and not any(part in name for part in ("jaw", "moving", "finger", "frame")):
            selected.append(p)
    if len(selected) != 1:
        raise RuntimeError(
            f"Expected one fixed gripper body, found {[str(p.GetPath()) for p in selected]}; "
            f"rigid bodies: {[str(p.GetName()) for p in body_prims]}"
        )
    gripper_path = str(selected[0].GetPath())
    print(f"Loaded {ASSET}@{VERSION}; tracking rigid-body origin {gripper_path}", flush=True)

    world.reset()
    robot = Articulation(roots[0])
    grip = RigidPrim(gripper_path)
    names = list(robot.dof_names)
    indices = []
    for canonical, alias in JOINT_ALIASES.items():
        matches = [names.index(name) for name in (canonical, alias) if name in names]
        if len(matches) != 1:
            raise ValueError(f"Expected one DOF for {canonical}, got {names}")
        indices.append(matches[0])
    lower, upper = [arr.numpy()[0, indices] for arr in robot.get_dof_limits()]
    rest = np.clip(np.array([0, -0.10, 0.18, 0.04, 0, 0], dtype=np.float32), lower, upper)
    rest[-1] = lower[-1] + 0.28 * (upper[-1] - lower[-1])
    center = float(np.clip(0, lower[0] + 0.62, upper[0] - 0.62))
    start_q, finish_q = rest.copy(), rest.copy()
    start_q[0], finish_q[0] = center - 0.62, center + 0.62
    if not np.isfinite(rest).all() or np.any(start_q < lower) or np.any(finish_q > upper):
        raise RuntimeError("Scripted joint targets outside the asset limits")

    def position():
        xyz, _ = grip.get_world_poses()
        return xyz.numpy()[0].copy()

    def reset_to(q):
        robot.set_dof_positions([q], dof_indices=indices)
        robot.set_dof_velocities(np.zeros((1, 6)), dof_indices=indices)
        robot.set_dof_position_targets([q], dof_indices=indices)
        for _ in range(45):
            run.raise_if_cancelled()
            world.step(render=False)
        return position()

    goal = reset_to(finish_q)
    start = reset_to(start_q)
    span = float(np.linalg.norm(goal - start))
    if span < 0.06:
        raise RuntimeError(f"The gripper sweep is too short: {span:.4f} m")
    hazard = (start + goal) * 0.5
    radius = min(0.025, 0.105 * span)
    tolerance = 0.025

    def sphere(path, xyz, size, rgb):
        node = UsdGeom.Sphere.Define(stage, path)
        node.CreateRadiusAttr(size)
        node.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
        node.AddTranslateOp().Set(Gf.Vec3d(*map(float, xyz)))

    sphere("/World/Goal", goal, 0.021, (0.04, 0.92, 0.13))
    sphere("/World/Hazard", hazard, radius, (0.92, 0.03, 0.02))
    # Markers represent the same geometric goal and hazard as T4's scoring.
    # The native arm is driven by physics; markers have no collision API.
    center_view = 0.34 * (start + goal)
    center_view[2] = max(0.12, center_view[2])
    look = Gf.Vec3d(*map(float, center_view))
    eye = look + Gf.Vec3d(0.56, -0.64, 0.42)
    resolution = (512, 384)
    product = None
    replay_links = []
    if camera_backend == "viewport":
        set_camera_view(eye=list(eye), target=list(look))
    elif camera_backend == "replicator":
        import omni.replicator.core as rep

        camera = UsdGeom.Camera.Define(stage, "/World/RecordCamera")
        camera.CreateProjectionAttr("orthographic")
        camera.CreateHorizontalApertureAttr(7.5)
        camera.CreateVerticalApertureAttr(5.625)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 5))
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, look, Gf.Vec3d(0, 0, 1)).GetInverse())
        product = rep.create.render_product(str(camera.GetPath()), resolution)
        ann = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        ann.attach([product])
        rep.orchestrator.set_capture_on_play(False)
    elif camera_backend == "trajectory":
        paths = [
            str(p.GetPath())
            for p in body_prims
            if gripper_path == str(p.GetPath()) or gripper_path.startswith(str(p.GetPath()) + "/")
        ]
        replay_links = [RigidPrim(path) for path in sorted(paths, key=lambda s: s.count("/"))]
        if len(replay_links) < 4:
            raise RuntimeError(f"Cannot identify the measured chain for replay: {paths}")
    else:
        raise ValueError(f"Unknown camera backend: {camera_backend}")

    def draw_trajectory_frame():
        # An oblique illustration of the native physics link samples.
        target = np.array(look)
        view = np.array(eye) - target
        view /= np.linalg.norm(view)
        right = np.cross([0, 0, 1], view)
        right /= np.linalg.norm(right)
        up = np.cross(view, right)
        scale = 950.0

        def project(point):
            delta = np.asarray(point) - target
            return (256 + scale * float(delta @ right), 211 - scale * float(delta @ up))

        image = Image.new("RGB", resolution, "#16212b")
        draw = ImageDraw.Draw(image)
        for xy in np.arange(-0.3, 0.46, 0.05):
            draw.line([project([xy, -0.3, 0]), project([xy, 0.45, 0])], fill="#263745")
            draw.line([project([-0.3, xy, 0]), project([0.45, xy, 0])], fill="#263745")
        for point, size, color in ((hazard, radius, "#ed584d"), (goal, 0.018, "#4bd287")):
            x, y = project(point)
            rr = size * scale
            draw.ellipse((x - rr, y - rr, x + rr, y + rr), fill=color)
        points = [project(link.get_world_poses()[0].numpy()[0]) for link in replay_links]
        draw.line(points, fill="#57a8e4", width=16, joint="curve")
        for x, y in points:
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill="#bce2ff")
        draw.text((12, 14), "Measured 3D link positions from Isaac Sim", fill="#e6edf4")
        return np.asarray(image)

    def capture():
        if camera_backend == "trajectory":
            return draw_trajectory_frame()
        world.render()
        if product is None:
            rgb = np.asarray(antioch.capture_viewport())
        else:
            rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
            rgb = np.asarray(ann.get_data())
        if rgb.ndim == 3 and rgb.shape[2] >= 3 and rgb.size and rgb.std() > 4:
            image = Image.fromarray(rgb[..., :3].astype(np.uint8, copy=False))
            image.thumbnail(resolution, Image.Resampling.LANCZOS)
            frame = Image.new("RGB", resolution, (15, 20, 28))
            frame.paste(image, ((resolution[0] - image.width) // 2, (resolution[1] - image.height) // 2))
            return np.asarray(frame)
        return None

    print(f"Reach span {span:.3f} m; starting camera capture", flush=True)
    origin = Path("outputs/so101-reach")
    origin.mkdir(parents=True, exist_ok=True)
    rgb_frames, rows = [], []
    blocks, ticks = 42, 10
    try:
        for _ in range(6):
            run.raise_if_cancelled()
            if capture() is not None:
                break
        for i in range(blocks):
            run.raise_if_cancelled()
            phase = min(i / 34, 1)
            smooth = (1 - np.cos(np.pi * phase)) / 2
            command = (1 - smooth) * start_q + smooth * finish_q
            robot.set_dof_position_targets([command], dof_indices=indices)
            for _ in range(ticks):
                world.step(render=False)
            pos = position()
            joint = robot.get_dof_positions().numpy()[0, indices].copy()
            rows.append(
                dict(
                    frame=i,
                    sim_seconds=(i + 1) * ticks * DT,
                    gripper_x_m=float(pos[0]),
                    gripper_y_m=float(pos[1]),
                    gripper_z_m=float(pos[2]),
                    clearance_m=float(np.linalg.norm(pos - hazard) - radius),
                    goal_distance_m=float(np.linalg.norm(pos - goal)),
                    **{f"{name}_rad": float(q) for name, q in zip(JOINT_ALIASES, joint)},
                    **{f"{name}_target_rad": float(q) for name, q in zip(JOINT_ALIASES, command)},
                )
            )
            rgb = capture()
            if rgb is None:
                raise RuntimeError(f"Missing Isaac camera image for simulation frame {i}")
            rgb_frames.append(rgb)
            if i % 10 == 0:
                print(f"Recorded SO-101 Isaac frame {i + 1}/{blocks}", flush=True)
    finally:
        if product is not None:
            ann.detach([product])
            product.destroy()

    with (origin / "trajectory.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    raw = np.stack(rgb_frames)
    np.savez_compressed(
        origin / "isaac_rgb.npz",
        rgb=raw,
        goal=goal,
        hazard=hazard,
        radius_m=radius,
        sim_seconds=[r["sim_seconds"] for r in rows],
    )
    images = []
    for rgb, row in zip(raw, rows):
        image = Image.new("RGB", (512, 450), (16, 24, 33))
        image.paste(Image.fromarray(rgb), (0, 40))
        draw = ImageDraw.Draw(image)
        draw.text((12, 8), "SO-101  /  ANTIOCH ISAAC SIM", fill=(236, 241, 245))
        subtitle = (
            "Scripted reach · telemetry replay"
            if camera_backend == "trajectory"
            else "Scripted reach in simulation"
        )
        draw.text((12, 23), subtitle, fill=(184, 197, 208))
        draw.text(
            (12, 433),
            f"{row['sim_seconds']:.2f} s    Clearance {row['clearance_m'] * 1000:+.0f} mm"
            f"    Goal distance {row['goal_distance_m'] * 1000:.0f} mm",
            fill=(236, 241, 245),
        )
        images.append(image)
    images[0].save(
        origin / "so101-reach.gif", save_all=True, append_images=images[1:], duration=80, loop=0, disposal=2
    )
    images[len(images) // 2].save(origin / "so101-reach.png")
    meta = dict(
        scenario_run_id=run.scenario_run_id,
        synthetic=True,
        scripted=True,
        camera_backend=camera_backend,
        asset=ASSET,
        version=VERSION,
        physics_dt=DT,
        camera_frames=len(raw),
        body_pose_reference=gripper_path,
        goal_tolerance_m=tolerance,
        hazard_radius_m=radius,
        minimum_clearance_m=min(r["clearance_m"] for r in rows),
        final_goal_distance_m=rows[-1]["goal_distance_m"],
        straight_line_clearance_m=-radius,
    )
    (origin / "measurements.json").write_text(json.dumps(meta, indent=2))
    for filename in (
        "trajectory.csv",
        "isaac_rgb.npz",
        "so101-reach.gif",
        "so101-reach.png",
        "measurements.json",
    ):
        run.add_artifact(origin / filename, description="Synthetic SO-101 Isaac Sim scripted reach")
    run.check("physics gripper traversed the sweep", rows[0]["goal_distance_m"] > 0.05)
    run.check(
        "full capture with varying nonempty camera frames",
        len(raw) == blocks and any(not np.array_equal(raw[0], img) for img in raw[1:]),
    )
    run.check("gripper body origin remained outside the hazard", meta["minimum_clearance_m"] > 0)
    run.check(
        "gripper body origin reached the author-defined goal", meta["final_goal_distance_m"] < tolerance
    )
    run.add_results(meta)
