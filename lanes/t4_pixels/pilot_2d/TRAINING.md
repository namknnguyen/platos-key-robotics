# Synthetic pixel world-model pilot

This seed-40 development pilot trains one world model for each of A2, B3 and C4 on reward-free synthetic play. The NumPy cameras render the arm, goal and hazard at 32×32. Each model sees its own camera, joint angles as sine and cosine, and measured end-effector position in its base frame. The three models use separate training trajectories. The previously verified Isaac camera scenario remains a separate simulation checkpoint.

## Pilot design

| Setting | Value |
|---|---|
| Training and held-out episodes per robot | 192 and 32, respectively, each with 16 actions |
| Model | 32 latent coordinates. Two encode the end effector, six encode RGB with three strided convolutions, and 24 encode joints |
| Optimization | 500 Adam updates, batch size 64, initial learning rate 0.001 with cosine decay |
| Training objective | Equal-weight normalized MSE across joints, end effector and RGB, three-step decoded rollout, latent consistency, calibration reconstruction and covariance regularization |
| Normalization | Statistics from training play only, per joint and end-effector coordinate and per RGB color channel pooled across pixels |
| Whitening anchors | Generate 2,048 shared configurations with the core calibration seed 777, take the first 384, retain each body's successful IK visits |
| Holdout predictions | For each episode average over its 14 overlapping three-step windows. Record reconstruction and one- and three-step forecast errors separately for all three sensor groups |
| Forecast comparisons | Same initialized network before training and persistence of the starting observation |
| Marker diagnostic | After training, fit ridge regression from the frozen six RGB features to the four world coordinates using one frame per training episode. Score separately for goal and hazard on the first frame of each held-out episode |

A lower normalized MSE means a more accurate forecast. Persistence is a demanding image baseline because the goal and hazard remain fixed within each episode. A negative marker R² means the probe performs worse than the held-out coordinate mean. These measurements characterize pilot development. The lane's transfer study requires separate calibration keys, controls and confirmatory seeds.

The scenario checks a nonzero first-step CNN weight change for each body and reloads each saved state dictionary to verify identical held-out world latents. Finite losses and measurements are required. Scientific scores are reported regardless of their direction.

## Run and inspect

From the [prepared Antioch starter](../README.md#reproduce-with-the-hackathon-starter), use its locked environment.

```sh
.venv/bin/antioch scenario collect t4_training_pilot
.venv/bin/antioch scenario run t4_training_pilot --no-stream --timeout 20m --queue-timeout 10m
.venv/bin/antioch scenario download RUN_ID --output outputs/training/RUN_ID
.venv/bin/antioch session release SESSION_ID
```

To reuse a session, wait for its state to be running before supplying its ID with `--session`. The scenario uses `config=None` and trains on a CUDA device. Each model checkpoint is available as a separate artifact. The evidence archive contains the run configuration, source hashes, training history, calibration validity masks, per-episode measurements and summaries. Load a checkpoint with `t4_pixels.training_pilot.load_checkpoint(path, device="cpu")` in an environment with PyTorch, NumPy, the core and this package on the Python path.

The implementation reuses the pre-existing `robokey.env` play and calibration routines and adapts the split encoder, decoder, dynamics and training objective in `robokey.wm`. New code for this pilot lives in [pixel_wm.py](t4_pixels/pixel_wm.py), [training_pilot.py](t4_pixels/training_pilot.py) and the `t4_training_pilot` scenario in the starter wrapper.

## Completed run

Run `2b56b54a96a046149785b2f25085ebb7` completed all three models on Antioch. All 384 training calibration poses succeeded for each body. All three CNNs updated on the first optimizer step. Restoring each checkpoint reproduced its held-out world latents exactly. The independent download verifier matched the source and weight hashes and recomputed the forecast errors and probe R² values from 96 episode rows. [Scenario record](runs/antioch_2b56b54a96a046149785b2f25085ebb7/scenario.json) · [Evidence and model weights](runs/antioch_2b56b54a96a046149785b2f25085ebb7/) · [Verifier](verify/verify_training.py)

| Robot | Goal probe R² | Hazard probe R² | Three-step EE MSE, learned / persistence | Three-step RGB MSE, learned / persistence |
|---|---:|---:|---:|---:|
| A2 | 0.003 | 0.759 | 0.024 / 0.065 | 0.640 / 0.386 |
| B3 | −0.043 | 0.759 | 0.017 / 0.050 | 0.634 / 0.305 |
| C4 | −0.084 | 0.675 | 0.034 / 0.105 | 0.698 / 0.429 |

On 32 held-out episodes per body, a linear readout of the frozen image features located the hazard much better than the goal. The three-step model improved end-effector forecasts over persistence for every body. Repeating the last RGB image gave lower error for every body. Training improved all three RGB forecasts over their respective initial networks. The pilot uses one seed and leaves cross-body transfer unmeasured. [Summary](runs/antioch_2b56b54a96a046149785b2f25085ebb7/summary.json) · [Episode-level data](runs/antioch_2b56b54a96a046149785b2f25085ebb7/csv/)
