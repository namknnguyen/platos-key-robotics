# t4_pixels · synthetic cross-robot transfer

This lane trains one CNN world model for each of three planar arms with different 32×32 NumPy cameras and scores transfer across all six directions. The two-dimensional end-effector and six-dimensional image features make up the shared-world latent. The original robot body and task dynamics come from the core.

Read [PREREG.md](PREREG.md) for the fixed protocol and [RESULTS.md](RESULTS.md) for the outcomes. Seed 40 was development. Seeds 41 and 42 train independent world models from fresh weights. The calibration test scenes are shared by design.

## Reproduce with the hackathon starter

Use the [pinned starter](https://github.com/antioch-robotics/alloy-hackathon/tree/6bf63626f99d539df2fad90b978fd113aaf96baa), its locked dependencies and its locally generated project identity. In the starter configuration add two source mappings to the sim service: this lane directory to `/workspace/project/lanes/t4_pixels` (exclude runs and caches) and the repository's `robokey` directory to `/workspace/project/robokey`. Copy this lane's `scenario.py` to the starter's `sim/t4_confirm.py`, include that file in `scenario_paths` and keep the sim source mapping to `/workspace/project/sim`. Use the core at commit `891396eccb115e7f5665f8e7c335662b701bb855` for the exact reference code. From the starter:

```sh
uv run antioch scenario collect t4_confirm
uv run antioch scenario run t4_confirm --set seed=41,42 --no-stream --timeout 30m
```

For each run save its JSON record and download the named `transfer_evidence.zip` artifact. The archive includes the registered text, raw NumPy predictions, seed-level config, scores, training summaries and per-episode CSVs. Download the three model checkpoint artifacts into the same directory. In an environment with NumPy, run the verifier for each seed with its record and files.

```sh
python verify.py RECORD_JSON ARCHIVE_ZIP runs/seed41 --core PATH_TO_ROBOKEY --weights CHECKPOINT_DIR
```

Use `runs/seed42` for the second seed. The verifier checks the downloaded files against the run record and recomputes the reported scores. With both verified runs in place, `python report.py` regenerates the tables and `python figure.py` regenerates the PNG (requires Matplotlib).

The package uses pre-existing repository code for the world-model structure, kinematics, calibration, play, Procrustes keys, probes, task heads and logging. The pixel model and camera were developed in the synthetic seed-40 pilot.
