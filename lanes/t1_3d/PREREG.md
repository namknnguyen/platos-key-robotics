# PREREG — lane t1_3d

Write and commit this BEFORE running confirmatory seeds. Pilot-seed results may inform it; say which.
Changes after the first confirmatory run go in an "Amendment" section with time + reason, never by editing above.

- Committed at (AEDT time + commit id): 12:58 AEDT, Sat 5 Dec 2026; commit id = the commit that adds this file
  on branch `lane/t1_3d` (recorded in STATUS.md). Written after the pilot (seed 10, run 20261205-124341), which
  only showed that the code runs end to end; no settings were changed after seeing it.
- Question (one sentence): Do world models trained independently on real 3-D arm kinematics (UR5e, Franka Panda,
  SO-101) with different sensors and base frames align by one closed-form rotation (Procrustes + scale) fitted on
  shared calibration poses?
- Hypotheses and the exact test for each (metric, comparison, threshold, seeds):
  - **H1 (floor).** For every ordered pair (donor, recipient) of {UR5e, Panda, SO101} (6 pairs) and each
    confirmatory seed (11, 12): the R² of the recipient's own world-state probe (9 targets: goal, hazard, EE
    positions) on Procrustes-keyed donor latents of 1,000 held-out calibration states is **greater than** the R²
    of the same probe under (a) a random-rotation key and (b) a Procrustes key fitted on shuffled anchors.
    Pass = true in all 12 (pair, seed) cases. Script: `lanes/t1_3d/swap3d.py --seeds 11 12 --tag floor`.
  - **H1b (reported, no threshold).** Mean per-entity position error (goal, hazard, EE, metres) for procrustes vs
    the controls and vs `self` (recipient's own latents); ridge and MLP adapters reported for reference.
- Controls / baselines: random_rot, shuffled (controls); self (upper reference); ridge, mlp (learned-map references).
- Seeds: pilot = 10 (exploratory, informs nothing except that the code runs); confirmatory = 11, 12.
- Fixed settings (recipe flags, budgets, episodes, hyper-parameters): `pipe3d.DEFAULTS` = zdim 32, iso 1.0,
  1,000 play trajectories × 40 steps, 3,000 training steps, split latent, **zw = 12**, sensor-group-balanced loss,
  calibration whitening (seed 777, 2,048 states), per-stream encoders with a **3-D** EE stream (streams = 3);
  512 key-fit anchors (calibration seed 333), 1,000 held-out calibration states (seed 444); world box
  [-0.2, 0.2]² × [0.15, 0.45] m, hazard radius 0.08 m; sensors UR5e cart, Panda spherical, SO101 3-D RBF;
  SO-101 scaled ×2 (published URDF geometry, uniform scale). Deviations from the brief's flags (zw = 8,
  streams = 2) are because the world state is 9-D in 3-D (6-D in 2-D); decided before any results.
- What counts as success / failure for each rung: floor = H1 passes. Target (zero-shot MPC control) and stretch
  (5 arms + keyring + read-back gate) get their own pre-registration entry below before they run.
- What we will report if it fails: the per-pair table (R² and errors for every method) and which pairs / sensors
  fail, especially pairs involving the SO-101's RBF ("camera-like") sensor, the known weak case in 2-D.

## Target rung entry (zero-shot control) — written 13:35 AEDT, before any confirmatory control run

- Informed by: the control pilot (seed 10, run `20261205-132259`, exploratory). No settings were changed after it;
  the primary metric below is overall success, as in the brief. The pilot showed key > straight line by 5–10 points
  overall and ~20 points on hard episodes, with many hazard hits (~30%) for every controller.
- Question: can a new arm reach a goal around a hazard zero-shot, using value + clearance heads that were trained only
  on OTHER arms' play data and reached through one Procrustes key?
- Setup (`control3d.py`, fixed): for each target arm in {UR5e, Panda, SO101}, the library ring = the other two arms
  (GPA frame); value + clearance heads trained on the ring members' play data in that frame; the target's key into
  the ring = Procrustes on 512 calibration anchors (seed 333). Random-shooting MPC in the target's own world model:
  256 candidates, horizon 3, λ = 10, clearance margin 0.04 m (the core's 0.08 m scaled by hazard radius 0.08/0.15),
  80 steps. 200 episodes per target per seed (task seed 555 + 100·seed + target index), ~60% "hard" (hazard on the
  straight line). World models are the confirmatory floor models (seeds 11, 12, cached).
- **H2 (target).** Pool seeds 11 and 12 (400 episodes per target). For a target arm, H2 holds if the success rate of
  `keyring_procrustes` is **greater than** each of `keyring_random_rot`, `keyring_shuffled` and `straight_line`.
  **Pass = H2 holds on at least 2 of the 3 target arms** (the brief's "≥ 2 target arms"). All 3 are reported.
- H2b (reported, no threshold): the same comparisons on hard episodes only; hazard-hit and timeout rates; paired
  bootstrap 95% CI (2,000 resamples of episodes) of key − straight-line success per target.
- H2c (reported, no threshold): key vs `own_labels_full` (heads trained on the target's own labelled play data).
- Script: `python lanes/t1_3d/control3d.py --seeds 11 --tag target` and `--seeds 12` (run in parallel), then
  `lanes/t1_3d/analyze_control3d.py`.
- If it fails: report the per-target table and which baseline the key did not beat.

## Stretch rung entry (5 arms, keyring, read-back gate) — committed 14:07 AEDT (0d5984b), before any stretch run

- Informed by: the target rung's confirmatory result (SO-101 did not beat the straight line). No stretch pilot has
  been run; the pilot (seed 10) runs alongside the confirmatory seeds and informs nothing.
- Question: with 5 real arms, does a gated keyring of the other four give zero-shot control that beats a straight
  reach, and does the calibration read-back gate tell in advance which target arms it will work for?
- Setup (`stretch3d.py`, fixed): arms UR5e, Panda, SO101, xArm6, Gen3. UR5e / Panda / SO101 reuse the floor world
  models; xArm6 and Gen3 are trained with the same recipe and seeds. For each target, candidates = the other four;
  a candidate joins the ring if its leave-one-out read-back ≤ gate; ring = GPA on 512 anchors (calibration seed
  333, first 512 of 1,024); read-back probe trained on the ring's 1,024 calibration anchors; gate statistic = worst
  over goal / hazard / EE of the median position error on 1,000 held-out calibration poses (seed 444), as in
  `experiments/main.py`. **Gate = 0.05 m** (main's 0.10 scaled by hazard radius 0.08 / 0.15, the same rule as the
  MPC margin). Target's own read-back ≤ gate → DEPLOY, else HOLD; control is run either way. MPC settings, episodes
  (200 per target per seed, task seed 555 + 100·seed + target index) as in the target rung. Conditions:
  `keyring_gated`, `keyring_ungated` (all four; not re-run when the gate accepts all four, since the heads are then
  identical), `own_labels_full` (reference), `straight_line` (baseline). Random-rotation / shuffled controls are not
  re-run (≈ 0% in the target rung).
- Compute: Antioch cloud session (CPU torch); the floor models were trained on the laptop.
- **H3 (5-arm control).** Pool seeds 11 and 12 (400 episodes per target). Pass = `keyring_gated` success >
  `straight_line` success on **at least 3 of the 5** target arms.
- **H4 (gate validity, mirrors the core PREREGISTRATION H4).** Over the 10 (target, seed) cases, the mean of
  (gated-key success − straight-line success) is **lower for HOLD cases than for DEPLOY cases**. If all 10 cases are
  DEPLOY or all are HOLD, H4 is not testable and is reported as such.
- Reported, no threshold: Spearman correlation of read-back error with (gated-key − straight-line) success across the
  10 cases; member acceptance per ring; gated vs ungated; own labels; hard-episode success.
