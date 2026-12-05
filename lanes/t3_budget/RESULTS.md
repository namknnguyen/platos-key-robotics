# T3 budget experiment results

## Exploratory pilot

Run [20261205-132740](runs/20261205-132740/config.json) exercised the synthetic planar-arm experiment on seed 30. It produced 64 episode rows across four target/budget pairs and two methods. Each method saw the same eight task layouts per target. Per-episode success rates were recomputed from the CSVs and matched all eight metric rows.

- [Paired pilot measurements](runs/20261205-132740/csv/paired.csv)
- [Pilot figure](runs/20261205-132740/budget_curve.png)
- [Donor gate diagnostics](runs/20261205-132740/library_30.json)
- [Runner](budget.py) and [completion log](runs/20261205-132740/events.csv)

Both pilot donors exceeded the 0.10 leave-one-out read-back threshold, triggering the standard ring's fallback to all donors. The pilot used 40 model updates and eight episodes per target layout set. Its purpose was to verify the data and control paths. The minimum qualifying budget remains unmeasured.

## Confirmatory results

Run [20261205-133932](runs/20261205-133932/config.json) completed the [registered comparison](PREREG.md) on simulated D5 and F6 arms with seeds 31 and 32. The CPU run took 35 minutes 59 seconds using four workers. All 9,600 episode outcomes were checked against the 48 method summaries and the 24 paired comparisons.

**No tested play budget qualified across both targets and both seeds.** All 24 combinations passed the calibration and value-prediction thresholds. Task success and the gap to the own-label baseline determined the failed comparisons. See the [decision](runs/20261205-133932/verdict.json), [paired comparisons](runs/20261205-133932/csv/paired.csv) and [success curves by target](runs/20261205-133932/budget_curve.png).

| Play trajectories | Keyed success | Own-label success | Robot/seed combinations passing all criteria |
|---:|---:|---:|---:|
| 25 | 43.1% | 30.1% | 2/4 |
| 50 | 57.0% | 52.3% | 2/4 |
| 100 | 66.8% | 72.3% | 3/4 |
| 250 | 67.8% | 88.1% | 1/4 |
| 500 | 67.8% | 91.1% | 2/4 |
| 1,000 | 65.5% | 92.4% | 1/4 |

Percentages pool 800 outcomes per method per budget; the same task layouts are reused across budgets and methods. At 25 trajectories, transfer improved task success in all four robot/seed comparisons. At 1,000 trajectories F6 succeeded in 49% of tasks with the fleet heads on each seed, versus 93% and 92% with its own heads. Strong value predictions alone did not establish reliable control in this simulation. These descriptive comparisons cover two targets and two seeds.

Per-episode evidence, including hazard contacts and final distances, is in the [run CSV directory](runs/20261205-133932/csv).
