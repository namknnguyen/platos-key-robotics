# Cross-robot PPO results

Each accepted target and seed received 131,072 training steps per variant and 128 paired held-out episodes. Each cell gives **safe reaches / plate contacts**. All other episodes timed out.

| Target | Episodes per variant | Scratch | Keyed | Random key | Target-labelled |
|---|---:|---:|---:|---:|---:|
| [D5](../figures/D5_learning_curves.png) | 384 | 2 / 24 | 14 / 94 | 3 / 56 | 16 / 58 |
| [B3](../figures/B3_learning_curves.png) | 384 | 2 / 28 | 3 / 78 | 3 / 38 | 6 / 82 |
| F6 | 0 | No completed comparison | — | — | — |

**Incomplete at the handoff cutoff:** F6 seed 21 (fit incomplete), F6 seed 22 (fit incomplete), F6 seed 23 (fit incomplete). The table counts completed comparisons.

Keyed shaping beat scratch on **4 of 6** evaluated target–seed pairs. The median paired change in safe success was +1.17 percentage points (range +0.00 to +4.69).

At the 80% safe-success threshold, scratch had 0 observed crossings and keyed shaping had 0. 6 of 6 pairs lack a measurable step ratio.

These runs use one A2 source and the simulated arm bodies shown above. The fixed-budget differences describe early task performance. [Per-seed counts](final_counts.csv) · [Gate decisions, run IDs and threshold crossings](paired.csv) · [Preregistration](../PREREG.md) · [Verifier](../fleet.py)
