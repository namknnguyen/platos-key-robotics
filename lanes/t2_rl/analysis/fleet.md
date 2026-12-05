# Cross-robot PPO results

Each accepted target and seed received 131,072 training steps per variant and 128 paired held-out episodes. Each cell gives **safe reaches / plate contacts**. All other episodes timed out.

| Target | Episodes per variant | Scratch | Keyed | Random key | Target-labelled |
|---|---:|---:|---:|---:|---:|
| [D5](../figures/D5_learning_curves.png) | 384 | 2 / 24 | 14 / 94 | 3 / 56 | 16 / 58 |
| [B3](../figures/B3_learning_curves.png) | 384 | 2 / 28 | 3 / 78 | 3 / 38 | 6 / 82 |
| [F6](../figures/F6_learning_curves.png) | 384 | 2 / 20 | 7 / 76 | 5 / 58 | 10 / 72 |

D5 and B3 ran on CPU. F6 was a later Antioch CUDA run with regenerated A2 donors and the same seeds and budget. The original F6 CPU fits were stopped before calibration and contributed no PPO episodes.

Keyed shaping beat scratch on **6 of 9** evaluated target–seed pairs. The median paired change in safe success was +1.56 percentage points (range -0.78 to +4.69).

At the 80% safe-success threshold, scratch had 0 observed crossings and keyed shaping had 0. 9 of 9 pairs lack a measurable step ratio.

These runs use one A2 source and the simulated arm bodies shown above. The fixed-budget differences describe early task performance. [Per-seed counts](final_counts.csv) · [Gate decisions, run IDs and threshold crossings](paired.csv) · [Preregistration](../PREREG.md) · [Verifier](../fleet.py)
