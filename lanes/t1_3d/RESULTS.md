# RESULTS — lane t1_3d (real 3-D arm kinematics)

Simulated kinematics only: no dynamics, contacts, real sensors or hardware. All numbers are from the files named
next to them. "Confirmatory" = pre-registered seeds 11–12 (`PREREG.md`, committed 12:59 AEDT in `30b7403`,
before these runs started). "Exploratory" = pilot seed 10.

| # | Claim | Number(s) | Run id | File | Confirmatory? |
|---|---|---|---|---|---|
| 1 | One rotation links independently trained world models on real 3-D arm kinematics: key beats random-rotation and shuffled-anchor controls in every ordered pair (H1) | 12 / 12 cases pass; key R² 0.950–0.973; controls −0.505 to −1.343 | 20261205-125926 (s11), 20261205-125929 (s12) | `analysis/floor_h1.csv`, `analysis/floor_verdict.json` | **yes** |
| 2 | Through the key, the recipient locates goal / hazard / end-effector to within a few cm (H1b, no threshold) | mean error 3.3 / 3.4 / 2.5 cm vs controls 22–25 cm, self 1.8–2.0 cm | same | `analysis/floor_summary.csv`, `analysis/floor_verdict.json` | **yes** (reported, no bar) |
| 3 | The kinematic chains match the published geometry | UR5e and Panda zero-pose FK error 0.0 mm; Jacobian error < 2e-10 | — | `check_env3d.py` output | check, not an experiment |
| 4 | Pilot shows the same pattern | key R² 0.953–0.973, controls −0.69 to −1.04 | 20261205-124341 (s10) | `runs/20261205-124341/csv/swap3d_seed10.csv` | no (exploratory) |

## Figure
`figures/floor_swap3d.png`: for each donor → recipient pair, the recipient's world-state R² through the key
(blue circles), a random rotation (orange squares) and a shuffled-anchor key (aqua diamonds), one dot per seed
(11, 12); grey line = recipient reading its own latents. Drawn by `analyze3d.py` from the two `swap3d_seed*.csv`
files above.

## Floor — H1 PASSES (confirmatory, 12 / 12 cases)

**Claim.** World models trained independently on three real arm geometries (UR5e 6-DoF, Franka Panda 7-DoF,
SO-101 5-DoF), each with a different sensor and base frame, are linked by one closed-form rotation (+ scale) fitted
on 512 shared calibration poses. Through that rotation, the recipient arm's own read-out recovers the 3-D world
state (goal, hazard and end-effector positions; 9 numbers) from the donor's latents with R² 0.950–0.973 on 1,000
held-out calibration states, while a random rotation and a rotation fitted on shuffled anchors give R² −0.505 to
−1.343 (worse than predicting the mean). The rotation beats both controls in every ordered pair and both seeds
(12 / 12), which is the pre-registered pass bar.

| Donor → recipient | Key R² (s11 / s12) | Random rotation (s11 / s12) | Shuffled anchors (s11 / s12) |
|---|---|---|---|
| Panda → SO101 | 0.950 / 0.954 | −0.640 / −0.848 | −0.964 / −0.822 |
| Panda → UR5e  | 0.964 / 0.965 | −0.910 / −0.930 | −0.980 / −0.971 |
| SO101 → Panda | 0.968 / 0.964 | −1.150 / −1.343 | −0.685 / −0.911 |
| SO101 → UR5e  | 0.973 / 0.967 | −0.967 / −1.009 | −0.853 / −0.940 |
| UR5e → Panda  | 0.971 / 0.970 | −0.685 / −0.536 | −0.894 / −0.874 |
| UR5e → SO101  | 0.967 / 0.962 | −0.505 / −0.721 | −0.767 / −0.748 |

Reference: each recipient reading its own latents ("self") R² 0.985–0.990.
Sources: `analysis/floor_h1.csv` (pass/fail per case), `analysis/floor_verdict.json` (`H1_pass: true`,
`n_pass: 12`), from `runs/20261205-125926/csv/swap3d_seed11.csv` and `runs/20261205-125929/csv/swap3d_seed12.csv`.
Code: `swap3d.py` (runs), `analyze3d.py` (verdict + chart). Chart: `figures/floor_swap3d.png`.

**H1b (reported, no threshold): position errors**, mean over the 6 pairs × 2 seeds (`analysis/floor_verdict.json`,
`analysis/floor_summary.csv`). The world box is 40 × 40 × 30 cm.

| Method | Goal | Hazard | End-effector | All three within 5 cm |
|---|---|---|---|---|
| Key (one rotation + scale) | 3.3 cm | 3.4 cm | 2.5 cm | 70% (s11 0.710, s12 0.684) |
| Self (recipient's own latents, upper reference) | 2.0 cm | 2.0 cm | 1.8 cm | 98% |
| Ridge (full linear map, reference) | 3.1 cm | 3.2 cm | 2.2 cm | 75% |
| MLP adapter (reference) | 2.4 cm | 2.4 cm | 2.5 cm | 92% |
| Random rotation (control) | 23.2 cm | 23.6 cm | 23.5 cm | 0% |
| Shuffled anchors (control) | 23.3 cm | 24.8 cm | 22.2 cm | 0% |

Honest reading: the rotation keeps ~97% of the variance a recipient explains on its own latents and is close to a
full linear map (ridge, R² 0.97); a learned MLP adapter does better (R² 0.98, 2.4 cm), at the cost of many more
parameters fitted on the same 512 anchors. The rotation's advantage is that it is closed-form and has no free
shape: it can only work if the two latent geometries are already the same up to a rotation.

## Negative / null results and caveats — what is real and what is not

- **Real:** each arm's joint structure from the manufacturer's published kinematics (sources below), forward
  kinematics, Jacobian and IK on those chains.
- **Ours, not real:** where the bases sit (0.45 m from the box centre, each yawed to face it, at a different
  heading per arm), the task world (goal point + 8 cm spherical hazard in a shared box), the sensors (Cartesian /
  spherical / 3-D RBF encodings of positions in each arm's base frame, 1 cm Gaussian noise; not cameras), and
  the joint-space step model (DQ = 0.05 rad per step × a per-arm gain).
- **SO-101 is scaled ×2** (uniform scale of the published URDF geometry) so it reaches the same box as the
  industrial arms. So for SO-101 the claim is "real joint structure", not "real size".
- **SO-101 IK** reaches 96.7% (fit) / 97.5% (test) of calibration poses within 3 mm (`events.csv` in each run);
  the rest are kept at IK's closest pose, and the error is measured against the commanded point, so SO-101's
  end-effector errors include those misses (conservative). UR5e and Panda: 100%.

## Kinematics checks (`check_env3d.py`, prints ALL CHECKS PASS)

- Zero-pose FK matches the published value to 0.0 mm for UR5e (−0.8172, −0.2329, 0.0628 m) and Panda
  (0.088, 0, 0.926 m). xArm6 and Kinova Gen3 zero poses are computed but not checked against a published pose.
- Analytic Jacobian vs finite differences: max error < 2e-10, all 5 arms.
- IK reaches the shared box: 100% for UR5e, Panda, xArm6, Gen3; 98.1% for SO-101 (worst miss 41 mm).
- 3-D geodesic around the hazard sphere vs brute force: max difference 1.9e-8.

## Kinematics sources

| Arm | Model used | Source |
|---|---|---|
| UR5e | standard DH | https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/ |
| Franka Panda | modified (Craig) DH + 0.107 m flange, joint limits | https://frankaemika.github.io/docs/control_parameters.html |
| UFACTORY xArm6 | standard DH with joint offsets | https://docs.ufactory.cc/support_articles/developer/kinematic-and-dynamic-parameters/xarm-series/xarm-6 |
| Kinova Gen3 (7-DoF) | classic DH from the user guide | https://www.kinovarobotics.com/uploads/User-Guide-Gen3-R07.pdf (DH section, ~p. 134) |
| SO-101 | URDF joint origins (`so101_new_calib.urdf`) | https://github.com/TheRobotStudio/SO-ARM100 (`Simulation/SO101/`) |

xArm6 and Gen3 are built and checked but not used in the floor (planned for the stretch rung).

## Code written before 5 Dec (if any) — disclose here

None. All lane code was written on 5 Dec 2026 by Claude Code (Opus 5.5) with Arthur. `wm3d.py` is a copy of
`robokey/wm.py` (`WorldModel3D`, `train_world_model`) changed only to take a 3-D end-effector stream
(`ee_dim=3`; the core hard-codes 2). `pipe3d.py` copies `build_robot`, `flat_states` and `anchors` from
`robokey/pipeline.py`, pointed at `env3d` / `wm3d`, with a 9-D world state. Everything else (`fit_key`, heads,
R², run logging) is imported unchanged from `robokey/`. Recipe deviations from the brief (zw = 12, streams = 3)
are because the world state is 9-D in 3-D; they were fixed in `PREREG.md` before any confirmatory run.

## Pilot (exploratory, seed 10 — not evidence)

`runs/20261205-124341/csv/swap3d_seed10.csv`, chart `figures/pilot_swap3d.png`: key R² 0.953–0.973 in all 6 pairs,
controls −0.69 to −1.04, self 0.985–0.989. Used only to check that the code runs; no settings were changed after it.

## Reproduce

```powershell
python lanes/t1_3d/check_env3d.py
python lanes/t1_3d/swap3d.py --seeds 11 --tag floor
python lanes/t1_3d/swap3d.py --seeds 12 --tag floor
python lanes/t1_3d/analyze3d.py lanes/t1_3d/runs/20261205-125926 lanes/t1_3d/runs/20261205-125929 --tag floor
```

Laptop CPU (12-core Windows, torch 2.15 CPU): ~20 min per seed with two seeds in parallel (world models ~6.5 min
per arm). Model weights are cached in `runs/_cache/` (git-ignored).

## Target / stretch

Not run yet. They need their own PREREG entry before confirmatory seeds.
