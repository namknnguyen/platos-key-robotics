# T2 handover · reinforcement learning with a borrowed value head

T2 asks whether a new robot learns a simulated reach task with less practice when PPO gets reward shaping from another robot's safe-path cost estimate. A2 and the target train separate world models on reward-free play. A fitted rotation and scale maps the target's world latent into A2's so the target can use A2's frozen value head without collecting its own safe-path labels. A held-out calibration check must pass before the four PPO variants run. [Brief](BRIEF.md) · [Frozen protocol](PREREG.md) · [Results](RESULTS.md)

## Findings for the team

| Work | Finding | Evidence |
|---|---|---|
| D5, five joints, registered floor | At 131,072 steps, keyed shaping beat scratch on all three seeds. Safe reaches rose from 2 to 14 out of 384 and plate contacts rose from 24 to 94. The random key produced 3 safe reaches. | [D5 results](RESULTS.md#final-held-out-evaluation) · [Learning curves](figures/D5_learning_curves.png) |
| B3, three joints, CPU extension | Keyed shaping beat scratch on one seed and tied on two. It produced 3 safe reaches out of 384, compared with 2 from scratch and 3 from the random key. Contacts rose from 28 to 78 versus scratch. | [Learning curves](figures/B3_learning_curves.png) · [Per-seed counts](analysis/final_counts.csv) |
| F6, six joints, later Antioch CUDA run | All three fitted keys passed the gate. Keyed shaping beat scratch on two seeds, with 7 versus 2 safe reaches and 76 versus 20 contacts out of 384. The random key produced 5 safe reaches. The earlier CPU fits stopped during model preparation, and the GPU run regenerated the A2 donors. | [Learning curves](figures/F6_learning_curves.png) · [Verified F6 counts](analysis/f6_summary.json) · [GPU provenance](antioch/source/provenance.json) |
| D5 critic initialization, exploratory | All three matched pairs completed. Warm start produced 4 safe reaches and 50 contacts, versus 2 and 24 for scratch. Including initialization, the summed online wall time was 321.2 seconds versus 263.5. | [Outcomes and timing](analysis/critic.md) · [Timing rows](analysis/critic_pairs.csv) |

All experiments used simulated planar arms. The fitted key improved safe success at the fixed budget on six of nine robot–seed comparisons. Plate contacts rose in all nine. No policy reached 80% safe success, so the experiments did not establish a speedup to that threshold. Passing the calibration check establishes read-back accuracy on known poses. Policy safety still needs its own evaluation. [Cross-robot comparison](analysis/fleet.md) · [Run IDs, gates and threshold crossings](analysis/paired.csv)

## Run and verify

1. `run.py` checks the committed settings, prepares one target and seed, and runs scratch PPO, fitted-key shaping, random-key shaping and target-labelled shaping after the gate passes. With the repository's Python requirements installed, run `python lanes/t2_rl/run.py --target D5 --seed 21` from the repo root. Repeat with seeds 22 and 23 for the other replicates. Supply `--prepare-run RUN_ID` to reuse a matching saved bundle in the lane cache.
2. `fleet.py` recomputes every reported checkpoint from the raw episode CSVs and rebuilds tables and plots. Use `python lanes/t2_rl/fleet.py --output-root /tmp/t2-review` to verify the current three arms without rewriting the checkout. Add `--snapshot` to inspect the original cutoff with F6 incomplete. The [critic verifier](stretch_report.py) checks the separate exploratory pairs.
3. Use the [Antioch guide](antioch/README.md) to stage the exact GPU source or replay the saved policies on CUDA. The [release and download record](antioch/records/session.json) and [verification result](analysis/f6_policy_export_verification.json) cover the retrieved run. The [local F6 smoke](runs/20261205-170203/config.json) only evaluated an untrained policy and is excluded from the experiment.

| F6 seed | Calibration, model fits and transfer bundle | PPO episode data and policy exports |
|---|---|---|
| 21 | [20261205-165740](runs/20261205-165740/) | [20261205-170033](runs/20261205-170033/) |
| 22 | [20261205-165738](runs/20261205-165738/) | [20261205-170030](runs/20261205-170030/) |
| 23 | [20261205-165739](runs/20261205-165739/) | [20261205-170035](runs/20261205-170035/) |

The D5 and B3 comparison landed in [PR #2](https://github.com/namknnguyen/platos-key-robotics/pull/2). The original F6 stop and completed critic results were recorded in [PR #10](https://github.com/namknnguyen/platos-key-robotics/pull/10). The subsequent CUDA run is identified as `gpu_rerun` in the configs and combined tables.
