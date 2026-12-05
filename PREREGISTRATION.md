# Pre-registration: Plato's Key for robots

Written 2026-12-05 11:45 AEDT, after the pilot (development seed 0, files in `runs/_pilot/`) and
**before** any output of the confirmatory runs `runs/20261205-114143` (seed 1) and
`runs/20261205-114144` (seed 2) was inspected. Those runs were launched at 11:41 AEDT with
`experiments/main.py` at git commit following `Main experiment script with calibration read-back gate`.

## Setup fixed before testing
- Fleet: 6 simulated planar arms (`robokey/env.py` `ZOO_SPEC`): A2, B3, C4, D5, E3, F6 (2–6 links,
  different bases, gains; sensors: Cartesian A2/D5, polar B3/F6, heat-map C4/E3).
- World models: per robot, reward-free play data (1,000 trajectories × 40 steps), the key-ready recipe:
  split world/body latent (world latent 8 dims), sensor-group-balanced reconstruction, isotropy term computed
  on the standard training calibration states (seed 777). 3,000 steps. Seeds 1 and 2 (fresh; pilot used 0).
- Calibration sets: key fitting 512 states (seed 333, first 512 of the 1,024 used for the anchor curve),
  held-out test 1,000 states (seed 444).
- Each robot is in turn the "new robot" (target); the other five are the library.
- Keyring membership and the deploy gate use the calibration read-back statistic (worst of the per-entity
  median goal / hazard / end-effector position errors on the held-out calibration set). Threshold 0.10,
  fixed before testing. No task data is used by the gate.
- MPC settings: 256 candidates, horizon 3, λ = 10, margin 0.08, 80 steps; 200 episodes per target per seed,
  ~60% "hard" (hazard on the straight line).

## Primary hypotheses (α = 0.01)
H1 (swap test). For rotation (Procrustes) keys, donor→recipient world-state transfer R² is higher than both
controls (random rotation, shuffled anchors) in every ordered pair of both seeds (60 pair-seeds).
Test: one-sided sign test over pair-seeds vs each control.

H2 (zero-shot control). Pooled over targets that pass the deploy gate and both seeds, MPC success with
gated-keyring rotation heads is higher than (a) the random-rotation control, (b) the shuffled-anchor
control and (c) the privileged straight-line controller. Test: one-sided bootstrap over episodes
(10,000 resamples, seed 0) of the success-rate difference; reject if the lower 99% bound > 0.

H3 (head start). For the value head on targets that pass the gate, zero-shot keyed R² exceeds the R² of a
head trained from scratch on 100 of the target's own labelled states, in the majority of target-seeds.
Reported with the full label-budget curve.

H4 (gate validity). Targets that fail the gate have lower keyed-control success than targets that pass.
Reported descriptively (few targets; no formal test).

## Secondary / exploratory (reported as such)
- Rotation vs ridge vs MLP adapter keys (swap R², head R², control).
- Anchor-count curve (8–1,024 anchors).
- Keyring size 1–5 and value R².
- Fine-tuning keyed heads with N target labels vs scratch.
- Ungated keyring (all five sources) vs gated keyring.
- Ablation of the key-ready recipe (plain world model: unsplit, unbalanced, play-whitened) — run separately, labelled exploratory.

## Deviations decided before testing
- None yet. Any later change is listed in ERRATA.md and labelled post hoc.
