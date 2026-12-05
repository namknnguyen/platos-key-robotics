# Results · synthetic cross-robot pixel transfer

The registered comparison covered three arms on fresh seeds 41 and 42. The fitted key beat both controls in **12/12 ordered pair-seeds**. The floor measurements are complete. The alignment target required all 12 wins and was met.

The question was whether a new arm seeing a scene through its own camera could borrow what two other arms had learned. The two predictions were the clearance between the gripper and the hazard, and the remaining path cost to reach the goal around that hazard. The models also had joint and gripper-position sensors.

## Decisions on new robots

| Seed | Target | Goal error | Hazard error | EE error | Gate | Keyed cost R² | Keyed clearance R² | Both heads useful | Fallback |
|---:|---|---:|---:|---:|---|---:|---:|---|---|
| 41 | A2 | 0.347 | 0.115 | 0.026 | Reject | -0.580 | 0.768 | False | True |
| 41 | B3 | 0.356 | 0.148 | 0.031 | Reject | -0.230 | 0.746 | False | True |
| 41 | C4 | 0.353 | 0.127 | 0.042 | Reject | 0.235 | 0.753 | True | True |
| 42 | A2 | 0.356 | 0.118 | 0.034 | Reject | 0.005 | 0.715 | True | True |
| 42 | B3 | 0.358 | 0.150 | 0.030 | Reject | -0.088 | 0.650 | False | True |
| 42 | C4 | 0.353 | 0.116 | 0.040 | Reject | -0.507 | 0.627 | False | True |

Goal, hazard and end-effector (EE) errors are median Euclidean distances in simulation world units. The gate accepts when every median is at most 0.10. Each target has 64 fresh episodes. The joint transfer criterion requires a positive R² for each borrowed task head, with each beating both controls. Fallback means the library used both candidates after both failed their member checks.

- Distance from the hazard had a keyed R² of 0.627 to 0.768. It beat the constant-mean predictor and both controls in 6/6 cases.
- Cost-to-go had a keyed R² of -0.580 to 0.235. It beat the constant-mean predictor and both controls in 2/6 cases.

| Gate | Both heads useful | Joint criterion missed |
|---|---:|---:|
| Accept | 0 | 0 |
| Reject | 2 | 4 |

The gate agreed with the independent play criterion in 4/6 cases. Each arm appears in both seeds. The comparisons are descriptive.
Every gate verdict was a rejection, so these runs cannot establish whether the gate can identify transfers to accept.
The gate rejected useful transfers for C4 on seed 41 (cost-to-go R² 0.235) and A2 on seed 42 (cost-to-go R² 0.005).

## Directed world-state swaps

- Seed 41 had 6/6 wins against both controls. Keyed R² ranged from 0.094 to 0.370.
- Seed 42 had 6/6 wins against both controls. Keyed R² ranged from 0.179 to 0.381.

| Seed | Input → probe owner | Fitted key R² | Random rotation R² | Shuffled anchors R² | Own-body probe R² |
|---:|---|---:|---:|---:|---:|
| 41 | A2 → B3 | 0.370 | -0.623 | -1.044 | 0.421 |
| 41 | A2 → C4 | 0.250 | -0.926 | -1.300 | 0.446 |
| 41 | B3 → A2 | 0.094 | -1.230 | -1.077 | 0.505 |
| 41 | B3 → C4 | 0.165 | -0.900 | -1.113 | 0.446 |
| 41 | C4 → A2 | 0.296 | -0.756 | -0.935 | 0.505 |
| 41 | C4 → B3 | 0.325 | -0.863 | -0.862 | 0.421 |
| 42 | A2 → B3 | 0.319 | -1.025 | -0.924 | 0.387 |
| 42 | A2 → C4 | 0.381 | -0.561 | -0.980 | 0.493 |
| 42 | B3 → A2 | 0.179 | -1.445 | -1.080 | 0.526 |
| 42 | B3 → C4 | 0.299 | -0.696 | -0.863 | 0.493 |
| 42 | C4 → A2 | 0.216 | -1.047 | -1.049 | 0.526 |
| 42 | C4 → B3 | 0.263 | -0.927 | -0.849 | 0.387 |

Scores use all six world coordinates. The own-body column evaluates the same probe on its native robot. The two seeds share calibration scenes by design. The tests measure offline readback and prediction on synthetic play. Physical execution and closed-loop reaching require separate experiments.

![Synthetic camera views, calibration gate and held-out task scores](transfer.png)

## Evidence

The [preregistration](https://github.com/namknnguyen/platos-key-robotics/blob/ff78beba98b5c2aa039d80453c51bce6d7ed7ef1/lanes/t4_pixels/PREREG.md) was committed before both runs. The seed-40 pilot informed the design and contributes no rows here. [Training](training.py), [swaps, gates and scoring](confirm.py), [independent verifier](verify.py), [table generator](report.py) and [figure generator](figure.py) are included. The NumPy cameras and image world model were developed during the pilot. The existing core supplies kinematics, play, model components, key fitting and supervised heads.

- Seed 41 used 512 fit anchors and 1000 check scenes. Antioch run `53c25e0ee33545bfa09a4cbfd9a158f8`. [Swaps and self baselines](runs/seed41/csv/swaps.csv), [gate medians](runs/seed41/csv/gates.csv), [task scores and controls](runs/seed41/csv/task_scores.csv), [gate agreement](runs/seed41/csv/gate_agreement.csv), [episode rows](runs/seed41/csv/episodes.csv), [raw predictions](runs/seed41/predictions.npz), [source and run hashes](runs/seed41/config.json).
- Seed 42 used 512 fit anchors and 1000 check scenes. Antioch run `81d39f3d9dde42bab8dea8b74ef1f00d`. [Swaps and self baselines](runs/seed42/csv/swaps.csv), [gate medians](runs/seed42/csv/gates.csv), [task scores and controls](runs/seed42/csv/task_scores.csv), [gate agreement](runs/seed42/csv/gate_agreement.csv), [episode rows](runs/seed42/csv/episodes.csv), [raw predictions](runs/seed42/predictions.npz), [source and run hashes](runs/seed42/config.json).
