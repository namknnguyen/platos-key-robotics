# 3D SO-101 simulation and exploratory transfer

## Native Isaac Sim recording

Antioch simulated the unscaled `robots/so101-follower@v2` catalog asset on a fresh runner. The author-defined motion moves the measured gripper-body origin from a settled start to a settled endpoint. The red sphere serves as a geometric scoring boundary. The first hardware-accelerated rendering paths stalled, so this run draws the replay in Antioch from 42 Isaac Sim link poses. The motion is scripted and uses synthetic data.

- The closest sampled clearance was **20.39 mm**. The final distance to the goal was **0.08 mm**, within the **25 mm** threshold. [Measured rows](runs/7a2c83c578a54306a9cd3f0050cf5ded/trajectory.csv) · [Measurements](runs/7a2c83c578a54306a9cd3f0050cf5ded/measurements.json)
- The verified replay and chart are available with the original simulator record. [Replay](runs/7a2c83c578a54306a9cd3f0050cf5ded/so101-reach.gif) · [Antioch run](https://console.antioch.com/scenarios/7a2c83c578a54306a9cd3f0050cf5ded?org_id=org_HnzN6KJUhcYpReO2) · [Alloy report](https://aus.usealloy.ai/reports/rpt_H7ZjBEzDhmcq)

## Exploratory camera transfer pilot

Three fresh world models trained on synthetic 32×32 RGB and proprioception from simulated UR5e, Panda and SO-101 arms on Antioch. The geometry and camera generator are independent of the native reach recording. This pilot used seed 40, 400 optimizer updates per arm, 249 shared fit poses, 243 check poses and 32 held-out SO-101 play episodes. The SO-101 was uniformly scaled by two to share a workspace with the larger arms. The reported scores are exploratory.

| Method | SO-101 cost-to-go R² | SO-101 clearance R² |
|---|---:|---:|
| Fitted rotation | 0.306 | 0.637 |
| Random rotation | 0.078 | −0.422 |
| Shuffled poses | −0.750 | −0.984 |
| SO-101 trained heads | −0.314 | 0.739 |

The fitted rotation beat both controls in all six directed comparisons. Keyed world-state R² ranged from 0.471 to 0.525. Both transferred predictions cleared the joint criterion in the pilot. The 50 mm calibration gate rejected the target on goal and hazard localization. Median errors were **158 mm** for the goal, **64 mm** for the hazard and **42 mm** for the gripper. Both source arms failed their member checks, and the scoring used the original two-member library as fallback. [Directed swaps](runs/798bdb534b5b42d5abf336a163a1cbf9/evidence/csv/swaps.csv) · [Gate errors](runs/798bdb534b5b42d5abf336a163a1cbf9/evidence/csv/gates.csv) · [Task scores](runs/798bdb534b5b42d5abf336a163a1cbf9/evidence/csv/task_scores.csv) · [Episode rows](runs/798bdb534b5b42d5abf336a163a1cbf9/evidence/csv/episodes.csv)

Both workflows retain their own source bundles, artifact hashes and run records. The native run tested a scripted reach, and the transfer pilot measured offline predictions. Camera rendering, geometry, data budget and test settings differ from the 2D confirmation, so the 3D pilot does not establish that 3D improves transfer. [Protocol and reproduction](README.md) · [Antioch pilot](https://console.antioch.com/scenarios/798bdb534b5b42d5abf336a163a1cbf9?org_id=org_HnzN6KJUhcYpReO2)
