# Lane t5_body results: borrowing a whole world model, body included (exploratory, simulation)

Plan and bars: [`PREREG.md`](PREREG.md), written at 15:40 before any run, with a deviations note added at 16:20 before
any result existed. Code: [`body.py`](body.py) (tests), [`analyze.py`](analyze.py) (summary and figures). Runs (AEDT):
2-D seed 50 [`runs/20261205-162302`](runs/20261205-162302), 2-D seed 51 [`runs/20261205-162301`](runs/20261205-162301),
3-D seed 50 [`runs/20261205-162328`](runs/20261205-162328). Summary: [`analysis/summary.json`](analysis/summary.json);
per pair: [`analysis/control_pairs.csv`](analysis/control_pairs.csv), [`analysis/rollout5_pairs.csv`](analysis/rollout5_pairs.csv),
[`analysis/body_swap_pairs.csv`](analysis/body_swap_pairs.csv). Every number below is also checked by
`evidence/claims_t5_body.py` against these files (REPORT §4.12).

**What was tested.** The main method keys only the world part of the latent. Here the body part is keyed too: a body
key (orthogonal Procrustes plus scale) is fitted on the body latents of 512 matched joint configurations. The recipient
then plans with the **donor's** latent dynamics and the donor's value and clearance heads (`borrowed_world_model`), with
zero task labels. Controls: body key replaced by a random rotation; both keys random; straight-line reach; references:
the main method (own dynamics, donor heads) and own labels. 100 episodes per recipient-seed, same episodes per condition.

## Results

| Group | Pair-seeds | Borrowed whole world model | Body key random | Both keys random | Straight line | Main method | Own labels |
|---|---|---|---|---|---|---|---|
| 2-D, D5 body, other sensor | 12 | **59.4%** | 34.3% | 1.4% | 35.7% | 62.8% | 95.0% |
| 2-D, B3 ↔ E3 (similar arms) | 4 | **49.5%** | 16.8% | 1.3% | 34.5% | 61.0% | 92.0% |
| 3-D, SO-101 ← SO-101 twin (Cartesian) | 1 | 49.0% | 15.0% | 0.0% | 49.0% | 66.0% | 80.0% |
| 3-D, UR5e ↔ xArm6 | 2 | 1.5% | 3.0% | 0.5% | 51.5% | 52.5% | 55.0% |

- **Same body, other sensor (2-D): the whole world model transfers.** The borrowed world model beat the random body key,
  both random keys and the straight line in 12 of 12 pair-seeds, and came within 10 points of the main method in 10 of 12.
  Through the keys, the donor's dynamics predicted the recipient's end effector 5 steps ahead with mean error 0.074
  (workspace units), against 0.737 with random keys, 0.134 with a random body key and 0.186 for "no motion"; the
  recipient's own model: 0.045. Below random keys and below "no motion" in 12 of 12.
- **Similar but different arms (2-D, B3 and E3):** borrowed world model beat all controls in 4 of 4 pair-seeds; body
  read-back R² 0.91 to 0.96. Its 5-step error (0.153) was below random keys in 4 of 4 but below "no motion" (0.157) in
  only 2 of 4.
- **SO-101 (one seed):** heads borrowed from the body-matched twin succeeded in 66.0% against 60.0% for heads from the
  UR5e + Panda ring (bar 4 met on the one seed run). The twin's whole world model only matched the straight line (49.0%).
- **Not transferred:** body read-back R² for the same-body D5 pairs was 0.81 to 0.86, below the pre-set 0.9 bar (controls
  −0.77 or lower). Between two different 6-joint arms (UR5e and xArm6) the body key did not hold (R² 0.17 and 0.18) and
  the borrowed world model failed (1% and 2%).

![Control success by condition](figures/body_control.png)
![5-step end-effector prediction error](figures/body_rollout.png)

## Bars from PREREG.md

| Bar | 2-D same body | 2-D similar arms | 3-D SO-101 twin | 3-D UR5e ↔ xArm6 |
|---|---|---|---|---|
| 1. Body read-back R² ≥ 0.9 and above controls | 0 of 12 | 4 of 4 | 1 of 1 | 0 of 2 |
| 2. Borrowed 5-step error below random keys and "no motion" | 12 of 12 | 2 of 4 | 1 of 1 | 0 of 2 |
| 3. Borrowed world model beats both random-key conditions and the straight line | 12 of 12 | 4 of 4 | 0 of 1 | 0 of 2 |
| 4. Twin heads beat cross-body ring heads | — | — | met (1 seed) | — |

## Scope and honesty notes
- Simulation only; 2-D planar arms and 3-D kinematic chains, as in the main lane. Two seeds in 2-D, one in 3-D.
- The recipient still trains its own world model: its encoder is what gets keyed. This lane shows the donor's dynamics
  work through the keys; it does not yet save the recipient's world-model training.
- Deviations (decided before any result, laptop overloaded): 3-D seed 51 stopped; 2-D used 100 episodes, not 200.
- Code written on 5 Dec 2026 by a Claude session; it copies the core's build and MPC functions into the lane so a fleet
  body can carry a different sensor, and otherwise uses the unchanged core and 3-D-lane code.
