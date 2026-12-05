# T3 budget experiment

Local development branch: `t3_budget`. All experiment files live in this lane.

From the repository root, install the repository's requirements, then choose a run:

```sh
python -m lanes.t3_budget.budget --mode pilot
python -m lanes.t3_budget.budget --mode confirmatory --workers 4
```

The pilot runs seed 30 with reduced training and task evaluation. The full run trains one fixed donor library per seed and evaluates all 24 seed/target/budget combinations. It saves both methods' metrics and individual episode outcomes after each completed combination. The final run directory contains `csv/paired.csv` and `budget_curve.png`. A completed confirmatory run also writes `verdict.json`; a null minimum means no tested budget met the registered rule.

The experiment protocol is in [PREREG.md](PREREG.md). The runnable comparison covers the floor in [BRIEF.md](BRIEF.md). Warm-start and puck experiments are pending.

The [full confirmation and pilot](RESULTS.md) are complete. All 24 confirmatory comparisons were verified. No tested budget met the preregistered rule across both robots and seeds.
