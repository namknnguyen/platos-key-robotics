# Pitch: Plato's Key for robots (3 minutes)

Every number is copied from `REPORT.md` (section in brackets) and checked against saved runs by `evidence/`.
Say "in simulation" once, up front. Slides: `showcase/deck.html` (slide numbers in brackets).

---

**0:00 Hook (20 s) [slide 1–2]**
"This hackathon is about the learning loop: run, capture, find the failure, fix, run again. Every robot team runs that
loop for months. Then new hardware arrives, more joints, a different camera, and the loop restarts from zero. The new
robot has to fail again, get labelled again, learn the same hazards again. But only the body changed. The world didn't."

**0:20 The idea (30 s) [slide 3]**
"Ten days ago Hazy Research showed Plato's Key: two different language models store a fact so similarly that one
rotation moves it from one model into the other. We asked whether that is true for robots. Do world models trained on
completely different bodies learn the same world, up to a rotation? If so, every robot you train leaves a key behind,
and the next robot unlocks the fleet's knowledge with one rotation, fitted in closed form on a short calibration
routine. No labels, no fine-tuning, no gradient steps."

**0:50 It's real (25 s) [slide 4]**
"In simulation, across six arms with different joints, action spaces and sensors, one rotation beat both controls in
60 of 60 pair-seeds, pre-registered [§4.2]. On the real kinematic chains of a UR5e, a Franka Panda and an SO-101 in 3-D,
12 of 12 [§4.8]."

**1:15 Demo (45 s) [slide 7, video]**
"Here's a robot that never existed: four links, a heat-map sensor. It collects random play with no rewards and no labels
and trains its own world model. It runs the calibration routine. One rotation keys it into the fleet, and a label-free gate says deploy.
Now it reaches the goal around the hot plate using knowledge it never learned itself. Left: with the key, it succeeds in 67% of 100 episodes and
touches the plate in 7%. Right: the same robot with a random rotation, 0% [§4.6]."

**2:00 The numbers (40 s) [slides 5, 6, 8, 9]**
- "Zero task labels: 67.1% success, against 35.5% for a straight-line controller that knows the goal [§4.2]."
- "It fails less: it touches the hazard in 12.5% of episodes, against 62.1% [§4.1]."
- "Twenty random robot designs we ran on Antioch: the gate cleared 19, and all 19 beat both baselines, 68.1% against
  35.9% [§4.9]."
- "Real arm kinematics: 69.3% on a Franka Panda, better than the Panda's own fully labelled heads [§4.8]."
- "The key is worth about 300 of the robot's own labels [§4.2], and with only 25 practice runs it beats the robot's own
  labelled experience, 43.1% to 30.1% [§4.11]. Fitting the key takes about a millisecond: median 0.37 ms [§4.7]."

**2:40 Why it matters (20 s) [slide 10]**
"KeyRing is a stage in the learning loop. Every robot you train deposits a key. The next robot starts with the fleet's
safety and value knowledge instead of paying for it again in failures. Every number on these slides links to the run
that produced it. Every robot you train leaves a key behind."

---

## 60-second version
"New robot hardware restarts the learning loop from zero. We show that world models trained on different robot bodies
learn the same world up to one rotation. One closed-form rotation, fitted in about a millisecond on a calibration routine, lets
a brand-new robot use the fleet's knowledge with zero task labels. In simulation: 67.1% success against 35.5% for a
straight line that knows the goal, hazard touches cut from 62.1% to 12.5%, all 19 gate-cleared random robot designs beat
both baselines, and on Franka Panda kinematics the borrowed knowledge beat the Panda's own labelled heads. Every robot you
train leaves a key behind."

## Likely questions (short, true answers)
- *Is this real hardware?* No. Kinematic simulation; §4.8 uses the published UR5e, Panda and SO-101 joint chains in 3-D.
- *Where do the library's labels come from?* In this simulator they are exact geometry. In a fleet they would come from RL,
  human labels or the robot's own failures; the point is that a new robot doesn't have to collect them again.
- *What does the new robot need?* Its own reward-free play and world model (in the demo: 40,000 play transitions and 635 s of world-model training on a busy laptop [§4.6]; median 262 s per robot on Antioch [§4.9]) and the shared calibration routine, which
  it reaches with its own inverse kinematics.
- *How do you know when not to trust a key?* A label-free read-back gate on held-out calibration poses decides before
  any task episode; in the 20-robot sweep it refused one robot, predicted in advance, and cleared 19 that all beat both baselines.
- *Is anything cherry-picked?* Designs and success bars were written down before the runs (`PREREGISTRATION.md`, lane
  `PREREG.md` files); the full report keeps every result, including what did not work (`REPORT.md`).
