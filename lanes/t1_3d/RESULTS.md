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
| 5 | Zero-shot control through the key beats random-rotation, shuffled and straight-line baselines on ≥ 2 of 3 target arms (H2) | **H2 passes, 2 / 3**: UR5e 62.0% and Panda 69.2% success vs straight line 49.8% / 54.2%, controls ≤ 1.8% | 20261205-133343 (s11), 20261205-133346 (s12) | `analysis/target_h2.csv`, `analysis/target_control_verdict.json` | **yes** |
| 6 | **Negative:** on SO-101 the key does NOT beat the straight-line baseline | 45.8% vs 50.0% (paired diff −4.2 pts, 95% CI −9.0 to +0.8); own-label heads 67.5% | same | `analysis/target_h2.csv` | **yes** |
| 7 | With the hazard in the way, the key roughly doubles straight-line success on UR5e and Panda | 43.7% vs 19.7% (+24 pts, CI +17 to +30); 57.5% vs 28.1% (+29 pts, CI +21 to +38); SO-101 28.5% vs 25.7% (CI −4 to +10) | same | `analysis/target_h2.csv` (`*_hard` columns) | **yes** (H2b, reported, no bar) |
| 8 | Key vs the arm's own labelled heads | UR5e 62.0 vs 64.8%, Panda 69.2 vs 61.5%, SO-101 45.8 vs 67.5% | same | `analysis/target_h2.csv` | **yes** (H2c, reported, no bar) |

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
python lanes/t1_3d/control3d.py --seeds 11 --tag target        # reuses the cached floor world models
python lanes/t1_3d/control3d.py --seeds 12 --tag target
python lanes/t1_3d/analyze_control3d.py lanes/t1_3d/runs/20261205-133343 lanes/t1_3d/runs/20261205-133346 --tag target
```

Laptop CPU (12-core Windows, torch 2.15 CPU): ~20 min per seed with two seeds in parallel (world models ~6.5 min
per arm). Model weights are cached in `runs/_cache/` (git-ignored).

## Target — zero-shot control: H2 PASSES on 2 of 3 arms (confirmatory); SO-101 is a negative result

Setup (pre-registered in `PREREG.md`, target-rung entry, commit `64a3547` at 13:33 AEDT, before these runs): each
target arm plans with random-shooting MPC in its own world model, scoring moves with value + clearance heads that
were trained **only on the other two arms' play data** (GPA ring frame) and reached through one Procrustes key
fitted on 512 calibration anchors. The target never sees a task label. 200 episodes per arm per seed; 57–62% of
episodes (by arm) have the hazard on the straight line. Code: `control3d.py` (runs), `analyze_control3d.py` (verdict + chart).
Sources: `runs/20261205-133343/csv/control3d_seed11.csv`, `runs/20261205-133346/csv/control3d_seed12.csv`.

Success rate, seeds 11 + 12 pooled (400 episodes per arm):

| Target arm | Key (zero-shot) | Straight line | Random rotation | Shuffled | Own labels (reference) | H2 holds |
|---|---|---|---|---|---|---|
| UR5e  | **62.0%** | 49.8% | 0.5% | 1.8% | 64.8% | yes |
| Panda | **69.2%** | 54.2% | 1.2% | 0.0% | 61.5% | yes |
| SO101 | 45.8% | **50.0%** | 0.2% | 0.2% | 67.5% | **no** |

Per seed the pattern is the same (UR5e key 60.5 / 63.5%, Panda 63.5 / 75.0%, SO-101 45.0 / 46.5% vs straight line
49.5 / 50.5%). Paired bootstrap 95% CIs of key − straight line (`analysis/target_h2.csv`): UR5e +12.2 pts
[+7.5, +17.0], Panda +15.0 [+9.2, +21.0], SO-101 −4.2 [−9.0, +0.8].

**Hard episodes only** (hazard on the straight line): key 43.7 / 57.5 / 28.5% vs straight line 19.7 / 28.1 / 25.7%
vs own labels 45.0 / 44.3 / 57.8% (UR5e / Panda / SO-101). Chart: `figures/target_control3d.png` (bars = all
episodes with 95% Wilson intervals; diamonds = hard episodes).

Honest reading:
- On UR5e and Panda, heads borrowed from other arms through one rotation steer about as well as heads trained on the
  arm's own labelled data (UR5e −2.8 pts, Panda +7.7 pts), with zero labels on the target.
- **SO-101 fails H2**: borrowed heads are 4 points *below* the straight-line baseline and 22 points below its own
  heads. Its failures are timeouts on easy episodes (24% vs 16% with own heads) and hazard hits on hard ones
  (49% vs 27%) (`analysis/target_control_summary.csv`). We have not tested why. Candidate causes, not separated
  by this data: SO-101 is the most different arm (5 DoF, scaled ×2, 3-D RBF sensor, the weak sensor in 2-D), and
  the pairs into SO-101 had the lowest key R² in the floor (0.950–0.967). Flagging cases like this before acting
  is what the stretch rung's read-back gate is for.
- Every controller hits the hazard often (hard episodes: key 36–56%, own heads 27–55%, straight line 67–80%). The
  MPC itself is simple (horizon 3, 256 random candidates); the claim is about transfer relative to own labels and
  baselines, not about a good obstacle-avoiding controller.
- Control pilot (seed 10, exploratory, run `20261205-132259`, `figures/pilot_control3d.png`): key 65 / 58 / 56% vs
  straight line 55 / 53 / 48%; SO-101 looked better in the pilot than in the confirmatory seeds.

## Floor demo videos (illustration, not evidence)

`figures/floor_demo_UR5e_to_Panda_seed11.mp4` (best pair) and `figures/floor_demo_Panda_to_SO101_seed11.mp4` (weakest
pair), with `_frame.png` stills. The donor arm moves through 12 of the 1,000 held-out calibration poses (picked at
random, `runs/20261205-144948/csv/poses_*.csv`); solid markers = true goal / hazard / hand, hollow = the recipient's
read-out of the donor's latents through the key (left) or a random rotation (right). Made by `floorvid3d.py`, which
re-runs the floor setup for seed 11; its R² reproduces the confirmatory CSV exactly (UR5e→Panda 0.9711 key /
−0.6854 random; Panda→SO101 0.9497 / −0.6396; `runs/20261205-144948/events.csv`).

## Demo video (illustration, not evidence)

`figures/demo_Panda_seed11_ep78.mp4` (+ `_final.png`): Panda, seed 11, episode 78, side by side: the straight-line
baseline touches the hazard; the key (heads from UR5e + SO-101 only) goes around it and reaches the goal. Made by
`record3d.py`, which re-runs the confirmatory target setup for Panda / seed 11 and records the joint angles. The
replay reproduces the confirmatory CSV exactly (0 of 200 key episodes differ; `runs/20261205-140047/events.csv`).
The episode is **chosen**: the one with the clearest detour among the 39 of 200 where the hazard is in the way, the
key succeeds and the straight line fails. The video states this and the overall rates (seed 11: key 64% vs straight
line 52%). Stick-figure rendering of the kinematic chain; no dynamics or contact.

## Pitch videos (illustration, not evidence; all Panda, seed 11, confirmatory setup re-run exactly)

Each script re-runs the target-rung setup of `control3d.py` with identical seeds and settings and checks every
episode against the confirmatory CSV (`runs/20261205-133343`) before rendering: 0 of 200 episodes differ in every
condition it re-runs.

- **"A new robot arrives"** — `figures/arrive_Panda_seed11_ep78.mp4` (+ `_f40.png`, `_f128.png`), `arrive3d.py`.
  Episode 78 three ways in 3-D (orbiting camera, floor shadows): straight line touches the hazard, the borrowed heads
  through a **random rotation** wander and run out of time, the same heads through **the key** go around and reach
  the goal. Rollouts and replay check: `runs/20261205-153427` (key, random rotation and straight line: 0 differing);
  the final render reuses that run's joint angles (`runs/20261205-154127`, `--render_only`). The episode is
  **chosen** (clearest detour among the 39 where the hazard is in the way, the key succeeds and both others fail);
  each panel prints its overall seed-11 rate: straight 52%, random rotation 0%, key 64% (127 / 200).
- **"No cherry-picking"** — `figures/grid_Panda_seed11_random12.mp4` (+ `_final.png`), `gridvid3d.py`,
  `runs/20261205-155258`. 12 hard episodes drawn with `default_rng(0)` from the 114 hard episodes of seed 11
  **before any rollout** (episodes 2, 5, 10, 28, 43, 47, 80, 101, 121, 147, 155, 177). Key reaches the goal in
  7 / 12, straight line in 4 / 12. *Exploratory, post hoc split of seed 11 by the hard flag:* hard episodes key 48%
  (55 / 114) vs straight 28% (32 / 114); easy episodes 84% (72 / 86) for both. The key's whole gain is on hard
  episodes.
- **"What the new robot feels" (cost landscape)** — `figures/landscape_Panda_seed11_ep78.mp4` (+ `_final.png`),
  `fieldvid3d.py`, `runs/20261205-155654`. On a slice through episode 78 (start-goal line and the point where the
  key's path passes the hazard; hazard centre 0.9 cm off the slice), the Panda's hand is put at 3,072 grid points
  (IK 100%), its own observation is encoded and scored the way the planner scores it (value + safety penalty below
  4 cm clearance, penalty rescaled and capped for display). Agreement with the real landscape from geometry
  (Pearson r of displayed heights): **key 0.77, random rotation −0.30**. One slice of one episode.
  *Caveat found while making it:* drawing the wall only where the clearance head says "inside the ball" (clearance
  < 0) gives no wall at all through the key (r = 0.45, `runs/20261205-154823`, earlier variant of the script): the
  borrowed clearance head never predicts negative clearance on this slice. It does flag "within 4 cm" in roughly the
  right place, which is what the planner uses.
- **Not recommended: raw latent maps** — `mapvid3d.py`, `runs/20261205-153038`, stills
  `figures/keymap_UR5e_SO101_to_Panda_seed11_{before,after}.png` (the mp4 is kept local). Plotting the 12-number
  world latents of UR5e / SO-101 / Panda on 1,000 held-out poses: the key roughly halves the full-latent mismatch
  (UR5e 1.38 → 0.61, SO-101 1.50 → 0.66; random rotation 1.35, 1.47; 0 = identical). So the key aligns the
  world-relevant directions (read-back R² 0.95–0.97, floor) but not every latent direction, and the clouds look like
  one blob in 3-D. Honest, but not a useful picture.

## Stretch (reduced) — the read-back gate does NOT predict SO-101's failure (EXPLORATORY, post hoc)

The pre-registered 5-arm stretch (`stretch3d.py`, PREREG stretch entry) has not run. This reduced check (`gate3d.py`,
run `20261205-143012`, `csv/gate3_exploratory.csv`) uses the 3 floor arms, seeds 11–12, the gate threshold fixed in
the stretch PREREG before any read-back was computed (0.05 m), and the target rung's saved control outcomes. It is
post hoc: we already knew SO-101 failed the target rung.

| Seed | Target | Read-back error | Gate | Key − straight-line success |
|---|---|---|---|---|
| 11 | UR5e  | 2.9 cm | DEPLOY | +7.5 pts |
| 11 | Panda | 3.6 cm | DEPLOY | +11.5 pts |
| 11 | SO101 | 2.8 cm | DEPLOY | **−4.5 pts** |
| 12 | UR5e  | 2.9 cm | DEPLOY | +17.0 pts |
| 12 | Panda | 3.3 cm | DEPLOY | +18.5 pts |
| 12 | SO101 | 3.1 cm | DEPLOY | **−4.0 pts** |

Spearman(read-back error, key − straight) = +0.60 over 6 cases (the wrong sign for a useful gate; n = 6).
Reading: SO-101's world map translates as accurately as the others (2.8–3.1 cm, consistent with its floor R² 0.95+),
so its control failure is **not** a translation failure that a calibration read-back can see. The weak link is the
borrowed steering heads (value / clearance trained on UR5e + Panda experience) on SO-101's body; SO-101's own heads
reach 67.5%. A position read-back gate is therefore not sufficient to decide when to trust borrowed skills; checking
the borrowed heads on a few labelled SO-101 states would be the next test (not done).

## Stretch (pre-registered, 5 arms)

Not run (time). `stretch3d.py` and its PREREG entry are committed. Needs its own PREREG entry before confirmatory seeds.
