# Lane t1_3d — does the key work across REAL robot arm kinematics in 3-D?

You are a coding agent on a 5-person hackathon team. Read `AGENTS.md`, `HANDOFF.md` and `lanes/README.md`
first. Work only in `lanes/t1_3d/` on branch `lane/t1_3d`. Seeds 10–19 (pilot: 10). Deadline for results: 15:45 AEDT.

## Why this lane matters
The core result uses 2-D planar toy arms. A judge's first question will be "does it hold for real robots?"
This lane rebuilds the fleet as **3-D arms with published kinematics** and reruns the key.

## What to build (in `lanes/t1_3d/`)
- `env3d.py`: spatial serial chains from standard / modified DH parameters, vectorised numpy FK, numerical or
  analytic Jacobian, damped-least-squares IK with restarts (mirror `robokey/env.py`'s API: `fk`, `jac`, `ik`,
  `step`, `observe`, `groups`, `obs_dim`, `act_dim`). Candidate arms: UR5e (6 DoF), Franka Panda (7 DoF),
  xArm6, Kinova Gen3 (7 DoF), SO-101 (5 DoF). Use the manufacturers' published DH tables; cite each source URL
  in `RESULTS.md`. Arms differ ~2× in reach: place bases around one shared task box that every arm reaches, or
  scale an arm uniformly and say so (report scale factors; then the claim is "real joint structure", not "real size").
- World: goal point + spherical hazard in the shared box. Shortest path around a sphere lies in the plane
  through start, goal and centre, so `robokey.env.geodesic` applies in that plane.
- Sensors per arm, mirroring 2-D: Cartesian, spherical (range + unit bearing), and a 3-D RBF code; each in the
  arm's own base frame. Observation groups: joints | EE | goal sensor | hazard sensor.
- Reuse `robokey.wm.train_world_model` (pass `split`, `zw=8`, `groups`, `calib_obs`, `streams=2`),
  `robokey.key`, `robokey.pipeline.train_head`, `robokey.control.run_mpc` (it only needs your robot object to have the same methods).

## Rungs
- **Floor (bank by ~14:00):** swap test across 3 arms (e.g. UR5e, Panda, SO-101), seeds 11–12: donor world latent →
  Procrustes key (512 calibration anchors) → recipient's world-state probe, on 1,000 held-out calibration states.
  Report R² and per-entity position error vs controls (random rotation, shuffled anchors) and vs self.
  Bar: rotation R² > both controls in every ordered pair.
- **Target:** zero-shot control (MPC with keyed value + clearance heads, 200 episodes, ~60% hazard-in-the-way)
  on ≥ 2 target arms: success above random-rotation, shuffled and straight-line baselines; compare with own-label heads.
- **Stretch:** 5 arms, GPA keyring + calibration read-back gate (`robokey/keyring.py` logic), gate decisions vs outcomes.

## Output
`lanes/t1_3d/runs/<run-id>/` via `robokey/runlog.py`, per-row CSVs; `PREREG.md` before confirmatory seeds;
`RESULTS.md` with each claim → file; one PNG chart; `STATUS.md`. PR into `main` by 15:45.

## Compute
Laptop CPU is fine for the floor (each world model ~1 min alone). Antioch GPU optional: `infra/antioch/README.md`.
