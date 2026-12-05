# 2D camera development · seed 40

This folder preserves the synthetic camera and development work that preceded the preregistered confirmation. The historical Python source and protocol are under [t4_pixels](t4_pixels/). Training and transfer have separate reports and verifiers.

| Stage | Evidence |
|---|---|
| Local NumPy cameras | [Initial check](runs/20261205-132513/), [updated check](runs/20261205-134019/) |
| Antioch infrastructure | [Stock falling-cube smoke check](runs/cloud_smoke.json), [first headless attempt](runs/cloud_camera_cancelled.json), [streaming retry](runs/cloud_camera_stream_cancelled.json) |
| Isaac camera validation | [Ghosted capture rejected on visual review](runs/antioch_09b7b2a3775c4645a46f857c2306a68b/visual_review.json), [cold-start timeout](runs/cloud_camera_cold_timeout.json), [accepted nine-camera-frame check](runs/antioch_7b11109712f74abda684908397d6dd47/) |
| Independent pixel models | [Training report](TRAINING.md), [three weights and per-episode rows](runs/antioch_2b56b54a96a046149785b2f25085ebb7/) |
| Alignment and borrowed heads | [Transfer report](TRANSFER.md), [raw predictions and scores](runs/antioch_6373f8a9bfc14510a333d0f94f63b9ba/) |

The accepted camera check verified CUDA, matched pose identifiers, all three RGB views, marker visibility and centroids, and zero stale marker pixels. The acceptable images used 512×512 native renders downsampled to 32×32. The trained seed-40 models and confirmation used the deterministic NumPy cameras.

The [Antioch setup](../README.md#reproduce-with-the-hackathon-starter) registers `t4_camera_check`, `t4_training_pilot` and `t4_transfer_pilot`. For a local camera check from the repository root, run `PYTHONPATH=.:lanes/t4_pixels/pilot_2d python -B -m t4_pixels.local_check` in an environment with NumPy and Pillow. The verifiers accept the exact `robokey` snapshot as `--core`. Checkpoints are synthetic model state dictionaries and the corresponding run records carry their digests.

The stock falling-cube smoke scenario belongs to the [pinned hackathon starter](https://github.com/antioch-robotics/alloy-hackathon/tree/6bf63626f99d539df2fad90b978fd113aaf96baa). The Isaac camera lifecycle was adapted from its workcell example. The camera, fixtures, pixel encoder and pilot evaluation were built for T4.
