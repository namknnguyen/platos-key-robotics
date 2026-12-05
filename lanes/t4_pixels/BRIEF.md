# Lane t4_pixels — do world models trained on CAMERA IMAGES from different viewpoints align by one rotation?

You are a coding agent on a 5-person hackathon team. Read `AGENTS.md`, `HANDOFF.md` and `lanes/README.md`
first. Work only in `lanes/t4_pixels/` on branch `lane/t4_pixels`. Seeds 40–49 (pilot: 40). Deadline for results: 15:45 AEDT.

## Why this lane matters
Real robots see through cameras. In the core study the "camera-like" heat-map robots were the ones that did
NOT align (the end effector was encoded nonlinearly), and the calibration read-back gate rejected them.
This is the highest-risk lane; its floor is designed to give a verdict either way.

## What to build (in `lanes/t4_pixels/`)
- A numpy rasteriser: each robot gets its own camera (different position / yaw / field of view; optionally a
  different colour scheme) and renders small images (32×32 or 48×48) of the scene: goal (green disc), hot plate
  (red disc), the arm's links. Keep the robots' bodies from `robokey.env.ZOO_SPEC`.
- Observation = joints (sin/cos) + EE in base frame + image. A world model with a small CNN encoder for the image
  stream (copy `robokey/wm.py` into the lane and add the CNN; keep split latent `zw=8`, group-balanced loss,
  calibration whitening, per-stream encoders as in `streams=2`).
- Calibration anchors, keys, heads, gate and MPC as in `experiments/main.py`.

## Rungs
- **Floor (bank by ~14:00):** for ≥ 3 pixel robots (2 seeds, 41–42), compute the calibration read-back gate
  and the swap-test R², and report whether the gate's deploy/don't-deploy verdict matches actual transfer quality.
  A clean negative ("pixels don't align by rotation, and the gate catches it") is a valid result.
- **Target:** rotation-key swap-test R² above both controls (random rotation, shuffled anchors) in every ordered pixel pair.
- **Stretch:** zero-shot MPC from pixels with keyed heads, above controls.

## Output
`lanes/t4_pixels/runs/<run-id>/` via `robokey/runlog.py`, per-row CSVs; `PREREG.md` first; `RESULTS.md`;
one PNG (include a strip of example images from each camera); `STATUS.md`. PR by 15:45.

## Compute
CNN training wants a GPU: use your Antioch session (`infra/antioch/README.md`); keep images small on a laptop.
