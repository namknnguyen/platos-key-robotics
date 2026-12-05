# T3 budget experiment results

## Exploratory pilot

Run [20261205-132740](runs/20261205-132740/config.json) exercised the synthetic planar-arm experiment on seed 30. It produced 64 episode rows across four target/budget pairs and two methods. Each method saw the same eight task layouts per target. Per-episode success rates were recomputed from the CSVs and matched all eight metric rows.

- [Paired pilot measurements](runs/20261205-132740/csv/paired.csv)
- [Pilot figure](runs/20261205-132740/budget_curve.png)
- [Donor gate diagnostics](runs/20261205-132740/library_30.json)
- [Runner](budget.py) and [completion log](runs/20261205-132740/events.csv)

Both pilot donors exceeded the 0.10 leave-one-out read-back threshold, triggering the standard ring's fallback to all donors. The pilot used 40 model updates and eight episodes per target layout set. Its purpose was to verify the data and control paths. The minimum qualifying budget remains unmeasured.

## Confirmatory results

Pending the full seed 31–32 sweep specified in [PREREG.md](PREREG.md).
