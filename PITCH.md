# 3-minute pitch outline (numbers to be filled from REPORT.md only)

**0:00 Hook (20 s).** "Every time a robotics team gets new hardware, it throws away what the old robot
learned — the value functions, the safety knowledge it paid for in crashes, the success detectors.
But only the body changed. The world didn't."

**0:20 The idea (30 s).** "Ten days ago Hazy Research showed Plato's Key: two different LLMs store a fact
so similarly that one rotation moves it from one model into the other. We asked: is that true for robots?
Do world models trained on completely different bodies — different joints, different sensors, different
mounting — learn the same world, up to a rotation?"

**0:50 Live demo (75 s).** Judges pick a robot that has never existed (links, base, sensor).
`python3 demo/bring_up_new_robot.py --links ... --modality heat`
1. It plays randomly for ~1 minute (no rewards, no labels, never needs to touch the hot plate).
2. It runs the calibration routine: its own IK to a fixed list of poses.
3. One rotation, computed in about a millisecond, keys it into the fleet's KeyRing; the read-back gate says DEPLOY.
4. It reaches the goal around the hot plate with zero task labels; the same robot with a random rotation hits the plate.

**2:05 Numbers (35 s).** Swap test across all robot pairs; zero-shot control success vs a robot trained on its own
labels; what the key is worth in labels; the gate catching the robots it shouldn't trust.

**2:40 Why it matters (20 s).** "A KeyRing is a stage in the training pipeline: every robot you train
deposits a key; the next robot starts with the fleet's knowledge. Cheaper and faster next hardware."
Be honest: 2-D simulated arms, privileged labels for the library's heads.
