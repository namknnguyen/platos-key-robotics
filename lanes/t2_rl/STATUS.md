# T2 RL status

| Time (AEDT) | Rung | State | Evidence |
|---|---|---|---|
| 14:43 | Floor pilot | Reopened by the lane owner. Seed 20 is running on a teammate's Windows laptop. | [A2 to D5 preparation](runs/20261205-144308/config.json), [scratch rate 0.0003](runs/20261205-144309/config.json), [scratch rate 0.001](runs/20261205-144310/config.json) |

Run from the repository root with its Python requirements installed. Use `python lanes/t2_rl/prepare.py --seed 20` to reproduce the calibration pilot. Each accepted preparation writes its local model bundle in the lane cache. Evaluation rows and configurations are under `runs/`.
