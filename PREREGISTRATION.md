# Pre-registration: Plato's Key for robots

Written 2026-12-05 11:42 AEDT, after the pilot (development seed 0, files in `runs/_pilot/`) and
**before** any output of the confirmatory runs `runs/20261205-114143` (seed 1) and
`runs/20261205-114144` (seed 2) was inspected. Those runs were launched at 11:41 AEDT with
`experiments/main.py` at git commit d56db6b.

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

---
## Addendum A — recipe v2 (written 2026-12-05 12:10 AEDT, before any v2 confirmatory run)
Post-hoc design change, motivated by the development-seed pilot (seed 0) and by the v1 log lines printed
so far (ring membership for A2, B3, C4, D5 only; no v1 summary statistics were computed or inspected):
- Pilot `runs/_pilot/swap_z32_iso1.0_st3000_split1_zw8_bal1_cw1.csv` showed heat-map robots encode the
  end-effector nonlinearly (linear-probe R² 0.44–0.55, terminal check only).
- Pilot `runs/_pilot/swap_z32_iso1.0_st3000_split1_zw8_bal1_cw1_streams2.csv` (per-stream encoders:
  the 8-d world latent = 2-d end-effector stream + 6-d exteroceptive stream, each with its own encoder and decoder)
  gave rotation world-state R² ≥ 0.92 for all 30 ordered pairs on seed 0.
Recipe v2 = v1 + per-stream world encoders (`--streams 2`). Everything else (sets, seeds scheme, MPC,
gate threshold 0.10, analysis) is unchanged. v2 is tested on fresh seeds 3 and 4 with the same hypotheses
H1–H4 and α = 0.01. v1 (seeds 1, 2) stays the pre-registered primary test of the v1 recipe and is reported
in full. Because v2 was chosen after seeing pilot data, v2 results are labelled "post-hoc recipe, fresh seeds".
v2 runs launched 12:10 AEDT at commit 954e680: `runs/20261205-121047` (seed 3), `runs/20261205-121050` (seed 4).

---
## Addendum B — stretch: unpaired keys (written 2026-12-05 12:30 AEDT, before running it). Exploratory.
Question: can a key be fitted without paired calibration poses, by distribution matching
(Wasserstein Procrustes: alternate Hungarian matching and Procrustes, 20 random orthogonal restarts,
keep the lowest matching cost)? New robot and library each run an independently sampled calibration set
(seeds 9001 and 333, 512 states each, no correspondence). Evaluated with the same swap test (held-out set
seed 444) on v2 seed 3 models, all 30 ordered pairs.
Prediction (stated before running): it will often fail, because goal and hazard positions are drawn from
the same distribution, so swapping them (and symmetries of the square workspace) leaves the latent
distribution unchanged; matching cost cannot tell the true key from a goal↔hazard swap. Metric: share of
pairs whose unpaired key reaches world-state R² ≥ 0.9, and how often decoded goal is closer to the true
hazard than to the true goal.

---
## Addendum C — recipe ablation on fresh seeds (written 2026-12-05 14:35 AEDT, before running). Exploratory.
Question: does the pilot's recipe progression (plain → v1 → v2) hold on fresh seeds? Swap test only (no control),
same protocol as the pilot (`experiments/pilot_swap.py`: keys fitted on 512 calibration poses seed 111, scored on 1,000
poses seed 222), three recipes (plain: unsplit 32-d latent, play-whitened; v1; v2), seeds 5 and 6 (main lane range),
all 30 ordered pairs. Script `experiments/ablation_swap.py`. All recipes and seeds run in ONE environment: an Antioch
cloud session (Python 3.12, torch 2.11, CPU), not the laptop, so these numbers are not mixed with laptop results.
Reported metric: median rotation-key R² per recipe (all pairs, metric-sensor pairs, pairs involving a heat-map robot),
and the share of pairs with R² ≥ 0.9. No test; descriptive only. Prediction from the pilot: v2 > v1 and v2 > plain on
pairs involving a heat-map robot.

---
## Addendum D — robots that never existed (written 2026-12-05 14:50 AEDT, before running). Exploratory.
Question (requested for headline results): does the pipeline generalise to new bodies outside the six-robot fleet?
20 robots drawn by `experiments/random_robot_sweep.py` (`draw_robot(i)`, rng seed 7000 + i, i = 0..19: 2–6 links, random
lengths, base, heading, gain; sensor cart / polar / heat). Library: the cached v2 seed-3 KeyRing (all six members). Each robot
trains its own v2 world model (3,000 steps) on reward-free play, runs the calibration routine and fits one closed-form key.
Scored zero-shot on 100 task episodes (seed 5000 + i) with keyed heads, a random-rotation key and the straight-line controller.
Run on the Antioch session (one environment). Reported: number of robots the gate deploys; among deployed robots, the number
where keyed success exceeds both the random-rotation key and the straight line; mean success per condition; time per robot
(world-model training, calibration, key fit). Before running we know robot 2 reaches only ~45% of the calibration poses
(local IK check); we expect the gate to refuse it. No test; descriptive only. No robot is dropped or re-drawn after running.

---
## Addendum E — head-start race (written 2026-12-05 14:58 AEDT, before running). Exploratory.
Question (requested for headline results): how much training does the key save? `experiments/headstart_race.py` on the
cached v2 seed-3 KeyRing: each robot in turn is the new robot, its library a ring of the other five (all passed the v2 gate).
On 10,000 held-out states of the new robot: keyed zero-shot value / clearance heads (0 labels) vs heads trained from scratch on
100, 1,000 or all remaining labels, and keyed heads fine-tuned on the same labels; held-out R² at 0–2,000 gradient steps and
wall-clock; key fitting time for rotation, ridge and MLP adapter. Reported: labels and steps the scratch head needs to match
the keyed zero-shot R² (median over robots). Uses play-state labels (no control); no test; descriptive only.
