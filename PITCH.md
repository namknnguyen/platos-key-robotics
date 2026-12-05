# 3-minute pitch outline (every number copied from REPORT.md; section in brackets)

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

**2:05 Numbers (35 s).** Say "in simulation" once, up front.
- "Six robots, different joints and sensors: one rotation lets each read another's world in all 60 tests (30 robot pairs × 2 seeds)." [§4.1, §4.2]
- "Zero task labels: 67.1% success, against 1.3% with a random rotation and 35.5% for a straight line that knows the goal." [§4.2]
- "The key is worth 100 to 1,000 of the robot's own labels, and it is fitted in 0.37 milliseconds." [§4.7]
- "Real arm geometry: on UR5e and Franka Panda it beats every baseline (62.0%, 69.2%). On SO-101 it doesn't, and our gate
  didn't catch that. We report it." [§4.8]
- "The gate works where robots really are incompatible: deployed 61.8% vs refused 7.9%." [§4.1]
- "Twenty random robots that never existed: the gate deployed 19, and every one of those 19 beat both baselines,
  68.1% vs 35.9% for the straight line, with zero labels. The one it refused, we predicted before running." [§4.9]

**2:40 Why it matters (20 s).** "A KeyRing is a stage in the training pipeline: every robot you train
deposits a key; the next robot starts with the fleet's knowledge instead of collecting its own labels."
Be honest: 2-D simulated arms, privileged labels for the library's heads.
