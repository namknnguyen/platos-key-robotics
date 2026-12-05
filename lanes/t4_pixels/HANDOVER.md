# T4 handover · camera-based transfer

T4 tests whether separate robot world models can share predictions through one fitted rotation and scale. Each robot trains on its own synthetic camera observations and proprioception. A target robot supplies its own play and matched calibration poses. The training labels for its borrowed heads come from the other robots.

## Findings for the team

| Work | Finding | Evidence |
|---|---|---|
| 2D camera and seed-40 pilots | The camera checks established the observation pipeline. In the transfer pilot the key beat both controls in 6/6 directions. Clearance was positive in all three arms, while cost-to-go scored below the mean baseline in all three. | [Camera checks](pilot_2d/README.md), [training](pilot_2d/TRAINING.md), [transfer](pilot_2d/TRANSFER.md) |
| Preregistered 2D confirmation, seeds 41–42 | The fitted key beat both controls in 12/12 directed comparisons. Borrowed clearance passed in 6/6 target-seed cases and cost-to-go in 2/6. The gate approved 0/6 and rejected both cases that met the joint criterion. | [Protocol](PREREG.md), [results](RESULTS.md), [seed 41](runs/seed41/), [seed 42](runs/seed42/) |
| Exploratory 3D RGB pilot, seed 40 | The rotation beat both controls in 6/6 swaps. The target SO-101 achieved R² of 0.637 for clearance and 0.306 for cost-to-go. The 50 mm gate rejected it, with 158 mm median goal error and 64 mm hazard error. This used synthetic 32×32 RGB and scaled SO-101 geometry. | [3D results](pixels3d/RESULTS.md#exploratory-camera-transfer-pilot), [Antioch run](https://console.antioch.com/scenarios/798bdb534b5b42d5abf336a163a1cbf9?org_id=org_HnzN6KJUhcYpReO2) |
| Native SO-101 reach in Isaac Sim | A scripted reach on the unscaled asset recorded 42 poses. Closest sampled gripper-body clearance was 20.39 mm and final distance to goal was 0.08 mm. The red sphere was a geometric boundary. The replay uses measured link positions after native rendering stalled. | [Native run](https://console.antioch.com/scenarios/7a2c83c578a54306a9cd3f0050cf5ded?org_id=org_HnzN6KJUhcYpReO2), [trajectory and metadata](pixels3d/runs/7a2c83c578a54306a9cd3f0050cf5ded/), [Alloy charts](https://aus.usealloy.ai/reports/rpt_H7ZjBEzDhmcq) |

The strongest evidence is the repeated transfer of hazard clearance. Goal prediction is the main weakness. The camera diagnostics show poor goal readout before alignment. The small goal marker and the frame-averaged image loss are a hypothesis about its cause. A clean test would vary only the rendered goal size. A matched experiment is needed to compare 2D and 3D performance. Closed-loop control with the borrowed predictions remains untested in T4.

## Demo and reuse

1. Download [planar.html](replays/planar.html) and open it in a browser. It starts at the B3 pilot's missed hazard crossing. The dropdown includes one held-out episode per arm and confirmation seed. The geometry and RGB are reconstructed from the original seeds and checked against the stored task labels.
2. Download [so101.html](replays/so101.html) and open it in a browser for the orbitable, scripted Isaac motion. The [replay index](replays/README.md) also lists the videos and USD scene. Use the [Alloy report](https://aus.usealloy.ai/reports/rpt_H7ZjBEzDhmcq) for the measured motion and separate transfer chart.
3. Use the [lane README](README.md#reproduce-with-the-hackathon-starter) for the pinned starter, reference core and scenario setup. Raw predictions, CSVs, archived records and checkpoint files are under their run directories.

The seed-41 and seed-42 result package originally landed through [PR #4](https://github.com/namknnguyen/platos-key-robotics/pull/4). This handover adds the earlier pilot work, the later 3D work and both replays within T4. The 3D kinematics reuse T1 commit `38fa672d0e46d04fc40ad11c52fe30762914a1d4`. The pilot and simulator wrappers also reuse the pinned starter's camera lifecycle and SO-101 joint naming conventions. The historical run records identify the exact source bundles and hashes.
