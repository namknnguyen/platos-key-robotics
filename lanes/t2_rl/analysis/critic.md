# Exploratory critic initialization

The critic learns the borrowed cost estimate before PPO practice. Both policies then receive the ordinary task reward. Times include online training and evaluation; the warm start also includes distillation. Other experiment processes shared the laptop.

| Seed | Initial critic | Safe reaches / 128 | Contacts / 128 | Wall seconds | GPU minutes |
|---:|---|---:|---:|---:|---:|
| 21 | scratch | 2 | 18 | 99.2 | 0 |
| 21 | critic_init | 1 | 12 | 117.4 | 0 |
| 22 | critic_init | 1 | 14 | 115.7 | 0 |
| 22 | scratch | 0 | 3 | 89.8 | 0 |
| 23 | scratch | 0 | 3 | 74.5 | 0 |
| 23 | critic_init | 2 | 24 | 88.1 | 0 |

Completed 3 of 3 planned matched pairs.
No completed pair established time saved to 80% safe success.

The source and target model/head fits were already available. Their original elapsed times are listed separately from online training. [Verified timing rows and run IDs](critic_pairs.csv)

[Stretch protocol](../PREREG.md) · [Runner](../critic.py)
