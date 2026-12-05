# T2 RL preregistration

Registered on 5 December 2026 AEDT before opening seeds 21, 22 or 23. The committing timestamp and hash are available from `git log --diff-filter=A -1 -- lanes/t2_rl/protocol.json`. The [machine-readable settings](protocol.json) select the seeds, budgets and learning rate for [run.py](run.py).

## Floor and decision rule

On the simulated five-joint D5 robot, compare final safe-success fractions after exactly 131,072 training environment steps. Each seed uses 128 prespecified held-out episodes shared by all four variants. Count a win only for a strictly larger keyed success fraction than scratch. The floor hypothesis is supported by at least two wins across seeds 21, 22 and 23. Report the paired differences, controls, hazard rates and curves regardless of sign. Three seeds give a descriptive replication count.

Use one source robot, A2. Train both world models independently on each seed using 1,000 reward-free trajectories of 40 steps, split latent, zdim 32, zw 8, balanced loss, calibration whitening (777), two EE-stream dimensions, 3,000 optimizer steps. Fit the target-to-source Procrustes key on the valid paired poses among the first 512 of 1,024 fit anchors (333). Train the source read-back probe on its valid fit anchors. On all 1,000 held-out poses (444), take the maximum of three median Euclidean errors for goal, hazard and end effector. Require at most 0.10. A rejected seed is reported and cannot contribute a positive win. Never substitute seeds or targets.

## Training and evaluation

- The policy sees the robot's noisy observation. Scratch receives +1 for safe goal, −1 for plate contact and −0.005 for each other step. Contact takes precedence. A task ends after contact, success or 80 steps.
- Keyed shaping adds γΦ(next) − Φ(current), where Φ is the negative frozen source geodesic-cost prediction through the fitted key. Set the terminal potential to zero at every episode ending, including timeouts. Random uses the same source head, means and scale with a seed-matched random rotation. Own uses the target head trained on all target play-state labels. Each head and the calibration probe use 1,500 optimizer steps. The own-head comparator is the only RL variant given those target labels.
- Use 32 parallel environments, 64-step rollouts, 64 updates, a two-layer tanh MLP (64 units per layer) for each of actor and critic, tanh-squashed Gaussian actions, initial log standard deviation −0.35, Adam learning rate 0.0003, γ=0.99, GAE λ=0.95, PPO clip 0.2, four epochs, minibatches of 256, standardized advantages, value loss weight 0.5, gradient clip 0.5 and zero entropy bonus.
- Match policy initialization, RNG seeds, task banks and budget across variants. Sample training resets from 1,024 simulated tasks (seed 10,000 × training seed + 101). Evaluate deterministic actions on 128 disjoint tasks (+201) with fixed observation noise per checkpoint. Evaluate at zero and every 16,384 steps. Testing is excluded from training step counts.
- The seed-20 scratch pilot compared learning rates 0.0003 and 0.001 at this budget. Final safe successes were 1/128 and 0/128 respectively. Freeze the former for every condition. [Lower rate](runs/20261205-144309/csv/curve_scratch.csv) · [Higher rate](runs/20261205-144310/csv/curve_scratch.csv)

## Higher rungs

After banking D5, use B3 and F6 with source A2 and the same seeds and protocol. For each paired run, find the first evaluation at ≥80% safe success. Report the scratch/keyed step ratio and its median and range only for pairs where both crossings are observed above zero. Report crossing counts and censored pairs separately. Fixed-budget performance remains available when speed-up cannot be estimated. Critic initialization is a separate stretch experiment and requires its own dated settings before it starts.

## Stretch addendum, 5 December 2026, after the D5 floor

Test an exploratory critic warm start on the three already-observed D5 seeds. Distill the negative frozen keyed cost into the usual critic on 8,192 reward-free observations from the target model's original play data, with 500 Adam steps, batch size 256 and learning rate 0.001. The actor initialization, PPO optimizer, plain task reward, settings, budgets and held-out episodes are identical to scratch. Retrain a paired scratch baseline in the same process, scratch first for odd seeds and second for even seeds. Run the three pairs sequentially.

Report final safe success, hazard rates and elapsed wall seconds for each variant. Time the online comparison including distillation and regenerating existing play observations. The initial model/key preparation is listed separately and assumed already available. Report time saved to 80% safe success only for matched observed crossings, otherwise report censoring. All stretch runs use CPU and record zero GPU minutes. These post-freeze results reuse D5 seeds where the shaping outcomes were already known.
