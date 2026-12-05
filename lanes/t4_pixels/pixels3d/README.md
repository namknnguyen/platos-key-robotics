# SO-101 and RGB transfer in 3D

Both workflows use simulated data on Antioch. The SO-101 recording is a scripted Isaac Sim reach. The separate seed-40 pilot uses kinematic arm models with synthetic 32×32 RGB views and evaluates offline transfer.

## Record and inspect the native Isaac Sim reach

From the [prepared pinned starter](../README.md#reproduce-with-the-hackathon-starter), run the native scenario.

```sh
.venv/bin/antioch scenario collect t4_so101_reach
.venv/bin/antioch scenario run t4_so101_reach --set camera_backend=trajectory --no-stream --timeout 12m --queue-timeout 45m
```

`t4_so101_reach.py` loads the unscaled `robots/so101-follower@v2` asset, settles each endpoint, and drives the arm through Isaac physics. The green marker is the settled endpoint. The red sphere is placed at the midpoint of the straight path so the joint-space sweep can be compared with that geometric reference. Clearance uses the measured gripper-body origin and sphere radius. The markers provide geometric scoring, and the motion comes from scripted joint targets.

The scenario records RGB frames, an animated GIF, a review PNG, and a CSV of measured gripper and joint data. Use `--set camera_backend=trajectory` to draw the measured Isaac Sim link coordinates when the native renderer is unavailable. In that mode the GIF is a telemetry replay generated in the Antioch runner. Download the five named artifacts and a sanitized `scenario.json` to `runs/<run-id>`. From the repository root, run `python3 -B lanes/t4_pixels/pixels3d/verify_reach.py lanes/t4_pixels/pixels3d/runs/<run-id>` to recompute the clearance and goal-distance traces, check artifact hashes and frame counts, and produce `alloy_trajectory.json` for the [Alloy report](https://aus.usealloy.ai/reports/rpt_H7ZjBEzDhmcq).

The first two scenario attempts, `9d6f153a8ada4ee7a072b827404a2e51` and `d1330a67ff1d491680b11fcf522dfea0`, stopped on a missing SO-101 helper import. The scenario now carries the six joint aliases from the starter. The pinned asset and physics worked in `6ae839ef787946d1ba42290c074e7e0f` through endpoint settling. That run stalled at the first Replicator render, and `554027ed6ee443bfaca9c4ccf1d1a11e` stalled during viewport startup on the same runner. The fresh native-physics replay is `7a2c83c578a54306a9cd3f0050cf5ded`.

## Run the 3D transfer pilot

```sh
.venv/bin/antioch scenario run t4_pixels3d --no-stream --timeout 20m --queue-timeout 45m
```

The seed-40 pilot trains separate pixel models for UR5e, Panda and SO-101. The task has fixed-height goal and hazard centers. Arms can move vertically. A shared rotation is fitted on reachable calibration poses. The run compares all directed readouts and evaluates the SO-101 using learned cost-to-go and clearance heads from the source library. It uses a 50 mm calibration gate and a smaller training budget than the planar confirmation. Treat the pilot as exploratory.

The kinematics come from T1 commit `38fa672d0e46d04fc40ad11c52fe30762914a1d4`, including its two-times scale for SO-101. The camera renders simple projected links and keeps markers visible. The world model extends the planar T4 model with a three-coordinate end-effector stream. The Isaac recording uses the starter's pinned asset and drive conventions independently of this pilot. Recompute the pilot scores with `verify_pilot.py` after retrieving the evidence archive and three checkpoints.

Open the [interactive 3D export](../replays/so101.html) or the [native replay GIF](runs/7a2c83c578a54306a9cd3f0050cf5ded/so101-reach.gif). Local verification can use the included archive, weights and sanitized run record.
