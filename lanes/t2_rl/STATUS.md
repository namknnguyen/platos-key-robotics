# T2 RL status

| Time (AEDT) | Rung | State | Evidence |
|---|---|---|---|
| 16:14 | Target | All three B3 fits reached 1,500 of 3,000 updates. F6 will reuse each seed's saved A2 model and donor head. The repository smoke test passed. | [Seed 21 events](runs/20261205-155524/events.csv), [22](runs/20261205-155522/events.csv), [23](runs/20261205-155531/events.csv) |
| 15:55 | Target | Owner approved the post-freeze B3 and F6 extension. Each worker runs B3 and then F6 on its original seed. The D5 floor is banked at `3e7c23d`. | [B3 seed 21](runs/20261205-155524/config.json), [22](runs/20261205-155522/config.json), [23](runs/20261205-155531/config.json) |
| After freeze | Floor | All 12 registered PPO runs finished. The verifier reproduced checkpoint success and contact rates from individual episodes. Keyed shaping met the primary criterion and increased plate contacts on every seed. | [Results](RESULTS.md), [learning curves](figures/D5_learning_curves.png) |
| 15:45 freeze | Floor confirmation | The three A2 fits finished. Each D5 fit reached its 2,500-update checkpoint. The registered comparison is still running; the freeze snapshot contains no RL verdict. | [Seed 21 events](runs/20261205-145011/events.csv), [seed 22 events](runs/20261205-145004/events.csv), [seed 23 events](runs/20261205-145012/events.csv), [draft PR](https://github.com/namknnguyen/platos-key-robotics/pull/2) |
| 14:57 | Floor confirmation | Settings committed at `531ade2`. All three fresh seeds are training their A2 source models. The laptop estimate extends past the 15:45 freeze. | [Seed 21](runs/20261205-145011/config.json), [seed 22](runs/20261205-145004/config.json), [seed 23](runs/20261205-145012/config.json) |
| 14:43 | Floor pilot | Reopened by the lane owner. Seed 20 is running on a teammate's Windows laptop. | [A2 to D5 preparation](runs/20261205-144308/config.json), [scratch rate 0.0003](runs/20261205-144309/config.json), [scratch rate 0.001](runs/20261205-144310/config.json) |

Run from the repository root with its Python requirements installed. Use `python lanes/t2_rl/prepare.py --seed 20` to reproduce the calibration pilot. Each accepted preparation writes its local model bundle in the lane cache. Evaluation rows and configurations are under `runs/`.
