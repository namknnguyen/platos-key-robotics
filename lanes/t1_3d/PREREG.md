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
