# T2 F6 on Antioch

This post-cutoff run used the simulated six-joint F6 arm. The CUDA port uses the frozen T2 settings and regenerates the A2 donor for each seed. The original CPU F6 jobs were stopped before calibration. The exact CUDA source and checksums are in [source](source/) and [provenance.json](source/provenance.json).

The confirmed runtime used Python 3.12.3, PyTorch `2.11.0+cu130`, NumPy `2.2.6` and an NVIDIA RTX PRO 6000 Blackwell Server Edition. The original [Dockerfile](Dockerfile) installs version ranges. For close reproduction, check the resolved versions against the saved run configs. World-model and head fits and PPO ran on CUDA. The existing NumPy simulator ran on the remote CPU. [Execution plan](source/execution_plan.json) · [Runtime](records/hardware.json) · [Session record](records/session.json)

## Rebuild or verify

From the repo root, run `python3 lanes/t2_rl/antioch/stage.py /tmp/t2-f6-bundle` to create a fresh source bundle. For a new run, place it at `bundle/` in a configured Antioch project alongside the lane's Dockerfile and use the mapping in [antioch.example.yaml](antioch.example.yaml). Use your own Antioch project identity and keep its manifest out of Git. The historical tools used Antioch SDK 0.6.21. Once an RTX PRO 6000 session is ready, run the following inside `/workspace/project/t2_f6_gpu` through `antioch service exec`.

```sh
python -u gpu_runner.py --smoke
python -u gpu_runner.py
python -u gpu_report.py
python -u verify_exports.py
```

`--smoke` is a seed-20 pilot check. The full run uses seeds 21–23 and applies the gate before PPO. Retrieve `lanes/t2_rl/runs/`, `lanes/t2_rl/.cache/`, `analysis/` and the JSON records before releasing a new session.

To replay the saved policies, stage to a new location with `--with-evidence`. That restores run directories and the model cache layout expected by the original code. Transfer that bundle to a CUDA environment and run `python -u verify_exports.py` there. The exports are policy and optimizer snapshots. An exact mid-run resume would also require environment and RNG state. For a CPU-only check of the saved tables, use the lane's [fleet verifier](../fleet.py).

## Artifacts

The original stdout for each seed is under its preparation run. The `models/` directory in that run holds the A2 and F6 world models and the fitted transfer bundle. Each PPO run contains its four policy exports and per-episode CSVs. The [checkout handover](../HANDOVER.md) lists all six run IDs and links to the results.
