# Findings log

## Pilot (development seed 0; exploratory, not confirmatory)
- 2026-12-05 pilot `runs/_pilot/swap_z32_iso1.0_st3000.csv`: plain world model (unsplit, 32-d latent, play-whitened). Rotation key world-state R² median 0.723 over 30 ordered pairs; ridge 0.893; random rotation −1.314; shuffled −1.168.
- `runs/_pilot/swap_z32_iso1.0_st3000_split1_zw8.csv`: split world/body latent. Metric-sensor pairs ~0.95 R²; heat-map robots' end-effector channel poorly encoded (self-probe EE error ~0.10).
- `runs/_pilot/swap_z32_iso1.0_st3000_split1_zw8_bal1.csv`: + sensor-group-balanced loss: median rotation R² 0.827.
- `runs/_pilot/swap_z32_iso1.0_st3000_split1_zw8_bal1_cw1.csv`: + calibration whitening: metric-sensor pairs R² 0.96–1.00, EE error 0.024–0.042; heat-map pairs poor.
- `experiments/pilot_mpc.py` (A2, own heads, 100 episodes): planner sanity 79% success with λ=4; straight-line 35%.
- `experiments/pilot_keyed_mpc.py D5 A2,B3,F6` (split, no balance/cw): own heads 93%, keyring rotation 53%, ridge 71%, random rotation 2%, straight 34%. Printed to terminal only (not saved) — not cited as a result.

## Confirmatory (seeds 1, 2)

## Stretch: unpaired keys (exploratory, addendum B), run `20261205-125950`, v2 seed-3 models
- `analysis/stretch/unpaired_summary.csv`: paired Procrustes R² median 0.968 (30/30 pairs ≥ 0.9); unpaired Wasserstein
  Procrustes R² median −0.820 (0/30 ≥ 0.9); decoded goal nearer the true plate in 13/30 unpaired pairs. Prediction (failure) confirmed.
