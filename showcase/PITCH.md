# Pitch: Plato's Key for robots

Two formats, both scored by the brief's rubric (each /10, equal weight):
- **3-minute video** (decides the top 10: Fun, Problem worth solving, Degree of difficulty). The film (no voice-over: kinetic
  text, animations, real simulation clips, original music) and its scene list: `FINAL/platos_key_film.mp4`, `FINAL/README.md`.
- **Live finals** (3 min + 2 min Q&A; adds Live demo, "strongly preferred over a deck"). Script below.

Every number is copied from `REPORT.md` (section in brackets) and checked against saved runs by `evidence/`.
Say "in simulation" once, up front. Slides: `showcase/deck.html` (slide numbers in brackets).

---

## Live finals script (3 minutes)

**Before you walk up:** stop every other job on the laptop; check the KeyRing cache exists
(`runs/_cache_main/keyring_A2B3C4D5E3F6_s3_streams2.pt`); open the deck and a terminal in the repo root.

**0:00 Hand a judge the controls (20 s) [slide 1]**
"Pick a robot that has never existed: how many links, which corner of the table, and its sensor: Cartesian, polar or
heat-map." Type it in and start the run, then talk while it trains:
```bash
python3 demo/bring_up_new_robot.py --links 0.7,0.6,0.5 --base=0.7,-0.6 --theta 2.43 --modality polar --steps 1500 --episodes 50 --gif_episodes 2
```
(Base inside the 0.75–1.0 ring around the centre, theta pointing at the centre: theta ≈ atan2(−y, −x); `--base=x,y` with
the `=` when x is negative.)

**0:20 The problem (25 s) [slide 2]**
"Every robot has different joints, sensors and physics. So everything a robot learns, where the goal is worth going and
where the hazards are, is locked inside its body. New hardware arrives and the new robot relearns it all through its own
failures. What breaks at robot 100? Everything robot 1 already knew."

**0:45 The insight from another field (25 s) [slide 3]**
"Ten days ago, language-model researchers showed Plato's Key: two different AI models store a fact so similarly that one
rotation moves it from one into the other. We asked whether robot world models work the same way. Your robot is now
playing randomly, with no rewards and no labels, and training its own world model."

**1:10 It's real (40 s) [slides 4, 5, 6]**
- "Across six arms with different joints and sensors, one rotation beat both controls in 60 of 60 pre-registered tests,
  and 12 of 12 on real UR5e, Panda and SO-101 kinematics [§4.2, §4.8]."
- "With zero task labels, keyed robots succeed in 67.1% of episodes, against 35.5% for a straight line that knows the
  goal [§4.2], and touch the hazard in 12.5% of episodes instead of 62.1% [§4.1]."

**1:50 Back to your robot (40 s) [terminal]**
"It ran the calibration routine and fitted one rotation in about a millisecond; the label-free gate says deploy [read the
read-back line]. Zero task labels: keyed success [read it], random rotation [read it], straight line [read it]."
Open the animation: `open demo/out/<time>/episode_0.gif` (left: the key; right: the random rotation).

**2:30 Built today (20 s) [slides 8, 10]**
"On Antioch we generated twenty random robot designs: the gate cleared 19 and all 19 beat both baselines [§4.9]. On Franka
Panda kinematics the fleet's knowledge beat the Panda's own fully labelled model, 69.3% to 61.5% [§4.8]. All built today,
with pre-registered tests and 121 automated checks tying every number to its run."

**2:50 Close (10 s) [slide 11]** "Every robot you train leaves a key behind."

**If there is time:** "Bodies transfer too: with a second key for the body, a robot steered with another robot's
whole world model, dynamics included, 59.4% against 35.7% for the straight line, 12 of 12 pair-seeds [§4.12,
exploratory]."

**If the run is slow:** keep talking through slides 8–9 (labels and practice saved: about 300 labels [§4.2]; after 25
practice runs, 43.1% vs 30.1% [§4.11]); backup clip `showcase/videos/new_robot_heatmap_keyed_vs_random.mp4`.

---

## 60-second version
"Every robot has different joints and sensors, so what one robot learns is locked to its body and new hardware restarts
learning from zero. Borrowing an idea from language-model interpretability, we show that world models trained on
different robot bodies learn the same world up to one rotation. One closed-form rotation, fitted in about a millisecond
on a calibration routine, lets a brand-new robot use the fleet's knowledge with zero task labels. In simulation: 67.1%
success against 35.5% for a straight line that knows the goal, hazard touches cut from 62.1% to 12.5%, all 19
gate-cleared random robot designs beat both baselines, and on Franka Panda kinematics the borrowed knowledge beat the
Panda's own labelled model. Every robot you train leaves a key behind."

## Likely questions (short, true answers)
- *Is this real hardware?* No. Kinematic simulation; §4.8 uses the published UR5e, Panda and SO-101 joint chains in 3-D.
- *Where do the library's labels come from?* In this simulator they are exact geometry. In a fleet they would come from RL,
  human labels or the robot's own failures; the point is that a new robot doesn't have to collect them again.
- *What does the new robot need?* Its own reward-free play and world model (in the demo: 40,000 play transitions and 635 s
  of world-model training on a busy laptop [§4.6]; median 262 s per robot on Antioch [§4.9]) and the shared calibration
  routine, which it reaches with its own inverse kinematics.
- *How do you know when not to trust a key?* A label-free read-back gate on held-out calibration poses decides before any
  task episode; in the 20-robot sweep it refused one robot, predicted in advance, and cleared 19 that all beat both baselines.
- *Is anything cherry-picked?* Designs and success bars were written down before the runs (`PREREGISTRATION.md`, lane
  `PREREG.md` files); the full report keeps every result, including what did not work (`REPORT.md`).
