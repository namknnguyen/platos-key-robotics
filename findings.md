# Findings log

## Pilot (development seed 0; exploratory, not confirmatory)
- 2026-12-05 pilot `runs/_pilot/swap_z32_iso1.0_st3000.csv`: plain world model (unsplit, 32-d latent, play-whitened). Rotation key world-state R² median 0.723 over 30 ordered pairs; ridge 0.893; random rotation −1.314; shuffled −1.168.
- `runs/_pilot/swap_z32_iso1.0_st3000_split1_zw8.csv`: split world/body latent. Metric-sensor pairs ~0.95 R²; heat-map robots' end-effector channel poorly encoded (self-probe EE error ~0.10).
- `runs/_pilot/swap_z32_iso1.0_st3000_split1_zw8_bal1.csv`: + sensor-group-balanced loss: median rotation R² 0.827.
- `runs/_pilot/swap_z32_iso1.0_st3000_split1_zw8_bal1_cw1.csv`: + calibration whitening: metric-sensor pairs R² 0.96–1.00, EE error 0.024–0.042; heat-map pairs poor.
- `experiments/pilot_mpc.py` (A2, own heads, 100 episodes): planner sanity 79% success with λ=4; straight-line 35%.
- `experiments/pilot_keyed_mpc.py D5 A2,B3,F6` (split, no balance/cw): own heads 93%, keyring rotation 53%, ridge 71%, random rotation 2%, straight 34%. Printed to terminal only (not saved) — not cited as a result.

## Confirmatory (seeds 1, 2)
- v1, runs `20261205-114143` / `20261205-114144`, `analysis/v1/summary.json`: H1 supported (60/60 vs each control, p 8.7e-19);
  gate deployed 8 metric-sensor target-seeds, refused 4 heat-map ones; H2 supported (keyed rotation 61.8% vs random 1.4%,
  shuffled 0.9%, straight 37.1%); H3 not supported (3/8); H4 61.8% deployed vs 7.9% refused. MLP adapter 84.8%.

## Confirmatory, recipe v2 (seeds 3, 4; recipe chosen after the pilot)
- v2, runs `20261205-121047` / `20261205-121050`, `analysis/v2/summary.json`: H1 supported, all 60 pair-seeds R² ≥ 0.9;
  all 12 target-seeds deployed; H2 supported (67.1% vs 1.3% / 1.6% / 35.5%); H3 supported (11/12); H4 not testable.

## Exploratory addenda (written before each run; see PREREGISTRATION.md C–E)
- Ablation on fresh seeds 5–6 (Antioch, `20261205-033455`, UTC): rotation R² median plain 0.73, v1 0.79, v2 0.96;
  share of pairs ≥ 0.9: 0%, 40%, 100% (`analysis/ablation/recipe_fresh_seeds.csv`).
- Head-start race (`20261205-144958`): scratch value head with 100 labels never matched keyed zero-shot (0/6), with 1,000
  labels it did on 6/6 by 500 steps; rotation key median 0.37 ms, MLP adapter 1.3–3.8 s (`analysis/race/`).
- Sweep of 20 never-seen robots (Antioch, `20261205-034851`, UTC): gate deployed 19/20 (refused robot 2, predicted);
  keyed beat random rotation and straight line on all 19; mean success 68.1% vs 35.9% vs 2.6% (`analysis/sweep/`).
- Lane t1_3d (real 3-D arm kinematics, merged): H1 12/12; H2 passes on UR5e and Panda, fails on SO-101; post hoc gate check
  deploys all three (`lanes/t1_3d/RESULTS.md`).

## Stretch: unpaired keys (exploratory, addendum B), run `20261205-125950`, v2 seed-3 models
- `analysis/stretch/unpaired_summary.csv`: paired Procrustes R² median 0.968 (30/30 pairs ≥ 0.9); unpaired Wasserstein
  Procrustes R² median −0.820 (0/30 ≥ 0.9); decoded goal nearer the true plate in 13/30 unpaired pairs. Prediction (failure) confirmed.

## Lane t3_budget (practice budget, pre-registered; PR #5 merged), run `20261205-133932`, seeds 31–32
- 25 play trajectories: keyed 345/800 (43.1%) vs own labels (1,025 labelled states) 241/800 (30.1%), keyed better in 4/4
  target-seeds; 50 trajectories 456 vs 418 (3/4). From 100 trajectories on own labels win (1,000: 92.4% vs 65.5%), mostly F6.
- Every key passed the gate (24/24); keyed value R² 0.94–0.97. Pre-registered verdict: no qualifying budget (`verdict.json`).
- Lane t2_rl (keyed reward shaping for PPO): pre-registered, runs in progress at 15:40; no results yet (draft PR #2).
