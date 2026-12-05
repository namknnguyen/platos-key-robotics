# Synthetic cross-robot transfer pilot

The experiment uses the three seed-40 models from [the training pilot](TRAINING.md). The [pilot protocol](t4_pixels/TRANSFER_PROTOCOL.md) fixes the evaluation design. The [transfer scenario](t4_pixels/transfer_pilot.py) uses the repository's existing Procrustes keys, GPA consensus and supervised probe and task-head trainers. Record this reuse of pre-existing core code when incorporating the pilot into the lane report.

## Pilot findings

Run `6373f8a9bfc14510a333d0f94f63b9ba` used 512 matched calibration poses and scored the swaps on 1,000 held-out scenes. The fitted rotation beat both random rotation and shuffled correspondences in all six directions. Aggregate world-state R² ranged from 0.257 to 0.457, compared with 0.468–0.500 when the probe read its own robot. The aggregate combines three different outcomes. In the six swaps, end-effector R² ranged from 0.979 to 0.987, hazard R² from 0.714 to 0.849, and goal R² from −0.943 to −0.475. Even the own-body goal probes had negative R². This indicates a goal-readout problem already present before crossing robot frames. [All swaps and baselines](runs/antioch_6373f8a9bfc14510a333d0f94f63b9ba/csv/swaps.csv)

| Target | Median goal error | Median hazard error | Median end-effector error | Borrowed value R² | Borrowed clearance R² | Gate |
|---|---:|---:|---:|---:|---:|---|
| A2 | 0.348 | 0.104 | 0.035 | −0.421 | 0.816 | Reject |
| B3 | 0.349 | 0.105 | 0.028 | −0.082 | 0.866 | Reject |
| C4 | 0.344 | 0.127 | 0.038 | −0.057 | 0.848 | Reject |

The gate compares the largest median error with 0.10. Goal error dominated every verdict. Hazard error also exceeded the threshold for all three. Both library candidates failed their member checks for every target, so the core fallback retained the two candidates to compute the target verdict and offline scores. [Gate measurements](runs/antioch_6373f8a9bfc14510a333d0f94f63b9ba/csv/gates.csv)

On 64 independent play episodes per target, the rotation beat both controls for both borrowed task heads. Clearance beat the mean predictor for every body. Cost-to-go fell below that baseline for every body, so all three failed the pilot's joint usefulness criterion. Gate decisions agreed in three out of three cases, all rejections. The pilot contains no successful deployment case with which to assess acceptance, and measures prediction on simulated play rather than execution of a controller. [Task-head scores with controls and own baselines](runs/antioch_6373f8a9bfc14510a333d0f94f63b9ba/csv/task_scores.csv) · [Gate agreement](runs/antioch_6373f8a9bfc14510a333d0f94f63b9ba/csv/gate_agreement.csv)

The independent verifier matched the archive, source and checkpoint fingerprints and recomputed the scores from scene predictions, including 768 episode-condition rows from 192 distinct held-out episodes. The saved seed-40 data support exploratory comparisons. The later [two-seed confirmation](../RESULTS.md) is reported separately. [Raw evidence](runs/antioch_6373f8a9bfc14510a333d0f94f63b9ba/)

## Reproduce

From the [prepared Antioch starter](../README.md#reproduce-with-the-hackathon-starter), set `T4_LANE` to the absolute lane path and `CORE` to the pinned source snapshot. Package the three verified `.pt` files from the training evidence directory with the filenames shown below. The earlier training scenario also exposes these same files as downloadable artifacts.

```sh
weights="$T4_LANE"/pilot_2d/runs/antioch_2b56b54a96a046149785b2f25085ebb7
mkdir -p outputs
zip -j outputs/transfer_input.zip "$weights/A2_pilot40.pt" "$weights/B3_pilot40.pt" "$weights/C4_pilot40.pt"
.venv/bin/antioch scenario collect t4_transfer_pilot
.venv/bin/antioch session new --idle-timeout 15m
.venv/bin/antioch service cp --session SESSION_ID outputs/transfer_input.zip sim:/workspace/project/t4_transfer_input.zip
.venv/bin/antioch scenario run t4_transfer_pilot --session SESSION_ID --no-stream --timeout 25m
.venv/bin/antioch scenario show RUN_ID --json > outputs/transfer_record.json
.venv/bin/antioch scenario download RUN_ID --artifact transfer_evidence.zip --output outputs/transfer_evidence.zip
.venv/bin/python "$T4_LANE/pilot_2d/verify/verify_transfer.py" outputs/transfer_record.json outputs/transfer_evidence.zip outputs/verified-transfer --core "$CORE"
.venv/bin/antioch session release SESSION_ID
```

Replace `SESSION_ID` and `RUN_ID` with the IDs returned by Antioch. The scenario verifies checkpoint hashes before loading weights. Keep the full CLI record in ignored `outputs/`; use an identity-free summary for shared evidence. The verifier uses NumPy to recompute the held-out scores and gate decisions on the laptop. Model inference and probe training run on Antioch.
