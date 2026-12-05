# T2 RL results

**Confirmatory, simulated D5 arm.** With the same 131,072 training steps, keyed shaping produced more safe reaches than scratch on all three fresh seeds. This met the preregistered two-of-three criterion. Across the final evaluations, the absolute gain was 12 safe reaches in 384 trials (+3.125 percentage points). The keyed policies also hit the plate 70 more times. The comparison finished after the 15:45 AEDT results freeze. [Preregistration](PREREG.md)

## Final held-out evaluation

Each cell gives **safe reaches / plate contacts** out of 128 episodes. An episode can end in either outcome or time out. The remaining episodes timed out.

| Seed and run | Scratch | Keyed | Random key | Target-labelled head |
|---|---:|---:|---:|---:|
| [21 · 20261205-154809](runs/20261205-154809/csv/) | 2 / 18 | 4 / 27 | 2 / 17 | 8 / 22 |
| [22 · 20261205-154741](runs/20261205-154741/csv/) | 0 / 3 | 4 / 28 | 1 / 14 | 1 / 12 |
| [23 · 20261205-154808](runs/20261205-154808/csv/) | 0 / 3 | 6 / 39 | 0 / 25 | 7 / 24 |
| **Total out of 384** | **2 / 24** | **14 / 94** | **3 / 56** | **16 / 58** |

The fixed-budget safe-success rates were 0.52% for scratch, 3.65% for keyed shaping, 0.78% for random-key shaping and 4.17% for the target-labelled head. The keyed policies hit the plate in 24.48% of trials, compared with 6.25% for scratch. Each linked directory contains `episodes_<variant>.csv` and `curve_<variant>.csv`. Use the rows at `env_steps == 131072` for the table. [Training and evaluation code](ppo.py)

All three A2-to-D5 keys passed the 0.10 read-back gate. Worst median position errors were 0.0269, 0.0295 and 0.0308 for seeds 21, 22 and 23. These checks use known calibration poses. The PPO policy gets a noisy observation and the shaped reward during practice. [Seed 21 gate](runs/20261205-145011/csv/gate.csv) · [Seed 22 gate](runs/20261205-145004/csv/gate.csv) · [Seed 23 gate](runs/20261205-145012/csv/gate.csv) · [Fit and read-back code](prepare.py)

## Learning curves

![Held-out success and plate-contact rates across the four variants, shown separately for each D5 seed](figures/D5_learning_curves.png)

The top row shows safe success and the bottom row shows contact. Each point evaluates the same 128 seed-specific tasks. The verifier recomputes both rates from episode records before drawing the figure. [Analysis code](analyze.py)

From the repository root, reproduce the comparisons with `python lanes/t2_rl/run.py --seed 21` and repeat for 22 and 23. Rebuild the figure from the saved evaluations with:

```sh
python lanes/t2_rl/analyze.py lanes/t2_rl/runs/20261205-154809 lanes/t2_rl/runs/20261205-154741 lanes/t2_rl/runs/20261205-154808
```

## Scope

The experiment measured early performance on one kinematic arm with contact evaluated at the end effector. Source knowledge came from a simulator-labelled safe-path cost head. Success stayed low. Every variant stayed below 80% safe success at every checkpoint, so time to 80% and compute savings are unmeasured. The three seeds are the independent training replicates. The pooled episode counts describe their outcomes.

The PPO runner, transfer preparation and analysis were written for T2 on 5 December 2026. They reuse the repository's ArmWorld, world-model training, key, head and run-logging code. The two seed-20 scratch runs were exploratory and selected the learning rate.

## Post-freeze extension

**B3, three joints.** With equal practice, the fitted key produced 3 safe reaches in 384 trials, scratch produced 2 and the random key also produced 3. The fitted key beat scratch on one seed and tied on two. Plate contacts increased from 28 with scratch to 78 with keyed shaping. The small D5 success gain did not repeat consistently across seeds on B3. [B3 learning curves](figures/B3_learning_curves.png) · [Verified episode counts](analysis/final_counts.csv)

The cross-robot table includes each arm once its registered gate decisions and all eligible PPO comparisons have been verified. It reports safe reaches, plate contacts, paired differences and the 80% threshold analysis from the saved episode records. [Cross-robot results](analysis/fleet.md) · [Final counts by seed](analysis/final_counts.csv) · [Run IDs and gates](analysis/paired.csv)

**F6, six joints, post-cutoff Antioch run.** The original CPU workers stopped during world-model fitting and contributed zero evaluation episodes. The later CUDA run regenerated A2 donors and used the same settings and seeds. All three keys passed the `0.10` gate, with scores of 0.0624, 0.0642 and 0.0616 for seeds 21–23. [Original CPU events for seed 21](runs/20261205-163608/events.csv) · [Seed 22](runs/20261205-163553/events.csv) · [Seed 23](runs/20261205-163714/events.csv) · [GPU gate decisions](analysis/f6_gates.csv) · [Source provenance](antioch/source/provenance.json)

At 131,072 steps, the fitted key produced **7 safe reaches and 76 plate contacts** in 384 held-out trials. Scratch produced 2 safe reaches and 20 contacts, the random key 5 and 58, and the target-labelled head 10 and 72. The fitted key beat scratch on seeds 21 and 22 and lost on seed 23. It produced only two more safe reaches than the random key across the three seeds. No F6 variant reached 80% success. [Per-seed counts](analysis/final_counts.csv) · [Learning curves](figures/F6_learning_curves.png) · [Policy re-evaluation](analysis/f6_policy_export_verification.json) · [GPU verification code](antioch/source/gpu_report.py)

**Exploratory D5 critic initialization.** Initializing the critic with the borrowed cost produced 4 safe reaches and 50 contacts in 384 episodes. The paired scratch runs produced 2 safe reaches and 24 contacts. All three pairs finished. Online training and evaluation, including critic initialization, took a summed 321.2 wall seconds for the warm start and 263.5 for scratch. Other processes shared the laptop, and neither condition reached 80% success. The experiment therefore established no time saving at that threshold. All runs used the Windows laptop CPU and zero GPU minutes. [Verified critic comparison](analysis/critic.md) · [Verification code](stretch_report.py)
