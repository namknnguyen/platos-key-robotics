# t4_pixels · synthetic cross-robot transfer

This lane trains one CNN world model for each of three planar arms with different 32×32 NumPy cameras and scores transfer across all six directions. The two-dimensional end-effector and six-dimensional image features make up the shared-world latent. The original robot body and task dynamics come from the core.

Read [PREREG.md](PREREG.md) for the fixed protocol and [RESULTS.md](RESULTS.md) for the outcomes. Seed 40 was development. Seeds 41 and 42 train independent world models from fresh weights. The calibration test scenes are shared by design.

## Start here

- [Team handover](HANDOVER.md) summarizes the findings, replay provenance and remaining work.
- [2D confirmation](RESULTS.md) contains the preregistered results for [seed 41](runs/seed41/) and [seed 42](runs/seed42/).
- [2D pilot and camera work](pilot_2d/README.md) contains seed 40, camera checks, archived source and checkpoints.
- [3D pilot and native Isaac replay](pixels3d/README.md) contains the separate SO-101 workflows and the [Alloy report](https://aus.usealloy.ai/reports/rpt_H7ZjBEzDhmcq).
- [Replay exports](replays/README.md) lists the interactive HTML, video, GIF and 2D USD assets.

## Reproduce with the hackathon starter

Set up the [pinned starter](https://github.com/antioch-robotics/alloy-hackathon/tree/6bf63626f99d539df2fad90b978fd113aaf96baa) with its locked dependencies and a local project identity. For exact reruns, extract the reference core into a scratch directory. Git history records the version used even if the current branch has newer core files.

From the repository root, with `STARTER` pointing at the initialized starter:

```sh
core_snapshot=$(mktemp -d)
git archive 891396eccb115e7f5665f8e7c335662b701bb855 robokey | tar -xf - -C "$core_snapshot"
uv run --project "$STARTER" python -B lanes/t4_pixels/antioch/prepare.py "$STARTER" --core "$core_snapshot/robokey"
cd "$STARTER"
uv run antioch scenario collect t4_confirm t4_camera_check t4_pixels3d t4_so101_reach t4_hazard_replay
uv run antioch scenario run t4_confirm --set seed=41,42 --no-stream --timeout 30m
```

The preparation script copies the lane's scenario launchers and preserves the starter's existing project identity and settings.

For each run save its JSON record and download the named `transfer_evidence.zip` artifact. The archive includes the registered text, raw NumPy predictions, seed-level config, scores, training summaries and per-episode CSVs. Download the three model checkpoint artifacts into the same directory. In an environment with NumPy, run the verifier for each seed with its record and files.

```sh
python verify.py RECORD_JSON ARCHIVE_ZIP runs/seed41 --core PATH_TO_ROBOKEY --weights CHECKPOINT_DIR
```

Use `runs/seed42` for the second seed. The archived records, evidence ZIPs and checkpoints are already in both run folders. Use a scratch output directory when verifying an existing run. The verifier checks the downloaded files against the run record and recomputes the reported scores. With both verified runs in place, `python report.py` regenerates the tables and `python figure.py` regenerates the PNG (requires Matplotlib).

The package uses pre-existing repository code for the world-model structure, kinematics, calibration, play, Procrustes keys, probes, task heads and logging. The pixel model and camera were developed in the synthetic seed-40 pilot.
