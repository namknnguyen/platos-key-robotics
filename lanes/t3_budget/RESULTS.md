# T3 results: does a new robot benefit from the fleet’s experience?

![After 25 practice runs, own examples yielded 241 safe reaches and transferred predictions yielded 345, out of 800 attempts each.](figures/25_practice_runs.png)

At 25 practice trajectories the experimental group completed **104 more tasks out of 800**. The lead narrowed to 38 at 50 trajectories. The control completed more tasks at all four larger budgets.

Both groups used the same new robot, practice data, planner and test layouts. Success meant reaching the goal without hitting the hazard.

- **Control (own labels):** The robot learned to score routes and hazard clearance from labelled examples in its own practice data.
- **Experimental (fleet transfer):** The robot used its key to reuse the fleet’s route and clearance predictions, with zero target task labels.

[Watch the 21-second side-by-side replay (MP4)](figures/platos-key-side-by-side.mp4)

The replay shows one selected test after 25 practice runs. Starting from the same pose, the simulated gripper touched the hot plate at step 5 using its own examples and reached the goal safely at step 21 using Plato’s Key. [Recorded outcomes for D5, seed 31, episode 15](runs/20261205-133932/csv/episodes_31_D5_25.csv)

## Confirmatory results

Run [20261205-133932](runs/20261205-133932/config.json) completed the [registered comparison](PREREG.md) on simulated D5 and F6 arms with seeds 31 and 32. The CPU run took 35 minutes 59 seconds using four workers. All 9,600 episode outcomes were checked against the 48 method summaries and the 24 paired comparisons.

**No tested play budget qualified across both targets and both seeds.** All 24 combinations passed the calibration and value-prediction thresholds. Task success and the gap to the own-label baseline determined the failed comparisons. See the [decision](runs/20261205-133932/verdict.json), [paired comparisons](runs/20261205-133932/csv/paired.csv) and [success curves by target](runs/20261205-133932/budget_curve.png).

Each method was tested on 800 episodes per budget. Both methods used the same task layouts. At 25 trajectories, transfer improved task success in all four robot/seed comparisons. At 1,000 trajectories F6 succeeded in 49% of tasks with the fleet heads on each seed, versus 93% and 92% with its own heads. Strong value predictions alone did not establish reliable control in this simulation. These descriptive comparisons cover two targets and two seeds.

Per-episode evidence, including hazard contacts and final distances, is in the [run CSV directory](runs/20261205-133932/csv).

## Exploratory pilot

Run [20261205-132740](runs/20261205-132740/config.json) exercised the synthetic planar-arm experiment on seed 30. It produced 64 episode rows across four target/budget pairs and two methods. Each method saw the same eight task layouts per target. Per-episode success rates were recomputed from the CSVs and matched all eight metric rows.

- [Paired pilot measurements](runs/20261205-132740/csv/paired.csv)
- [Pilot figure](runs/20261205-132740/budget_curve.png)
- [Donor gate diagnostics](runs/20261205-132740/library_30.json)
- [Runner](budget.py) and [completion log](runs/20261205-132740/events.csv)

Both pilot donors exceeded the 0.10 leave-one-out read-back threshold, triggering the standard ring's fallback to all donors. The pilot used 40 model updates and eight episodes per target layout set. Its purpose was to verify the data and control paths.
