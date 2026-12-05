# Plato's Key for robots: headline results

**Every robot you train leaves a key behind. The next robot unlocks it with one rotation.**

The hackathon's learning loop is *Run → Capture → Find the failure → Fix → Run again*. Today a new robot body restarts
that loop from zero: its own failures, its own labels. Plato's Key carries what the fleet already learned (where the goal
is worth going, where the hazard is) into a brand-new body through one closed-form rotation, so the new robot fails less
from its first run, with **zero task labels of its own**.

All results are in simulation. Each number below is copied from the audited report (`REPORT.md`, section in brackets),
where every number is checked against saved run files by `evidence/` (121 checks of 866 numbers, 0 failures).

## The headlines

1. **One rotation links different robot bodies.** Across six simulated arms with different joints, action spaces and
   sensors, a key fitted in closed form on shared calibration poses beat a random rotation and a shuffled-anchor key in
   **60 of 60** pair-seeds (pre-registered H1, one-sided sign test p = 8.7e-19). On the published kinematic chains of three
   real arms (UR5e, Franka Panda, SO-101) it passed in **12 of 12** pair-seeds, world-state R² 0.950 to 0.973. [§4.2, §4.8]

2. **A new robot steers with the fleet's knowledge and zero task labels.** Keyed robots succeeded in **67.1%** of
   episodes, against 35.5% for a straight-line controller that knows the goal and 1.3% with a random rotation
   (pre-registered H2, 12 robot-seeds × 200 episodes). [§4.2]

3. **It fails less.** The keyed robot touched the hazard in **12.5%** of episodes, against **62.1%** for the straight line.
   [§4.1 table, v2 column]

4. **It works on robots that never existed.** 20 new arm designs drawn at random (2 to 6 links, three sensor types).
   The label-free gate cleared 19, and **all 19 beat both baselines**: mean success 68.1% against 35.9% (straight line) and
   2.6% (random rotation); hazard touches 16.3% against 62.8%. The one robot the gate refused was predicted before running.
   Run on Antioch, 8 robots at a time. [§4.9]

5. **It works on real arm kinematics in 3-D.** Zero-label success **62.0%** on UR5e (straight line 49.8%) and **69.3%** on
   Franka Panda (straight line 54.3%). On Panda the borrowed knowledge beat the Panda's own fully labelled heads (61.5%).
   [§4.8]

6. **The key is worth about 300 of the robot's own labels.** A value head trained from scratch needed 300 of the new
   robot's own labels to match the keyed head in 11 of 12 robot-seeds. With 30 labels, scratch reached R² 0.32; the key
   gives 0.96 with none. Keyed robots also out-steered robots using heads trained on 100 of their own labels (67.1% against
   43.5%). [§4.2, §4.3, §4.1 table]

7. **With little practice, the fleet's knowledge beats the robot's own.** After only 25 practice runs, the keyed robot
   succeeded in **43.1%** of episodes against **30.1%** with heads trained on all 1,025 of its own labelled states, better in
   all 4 robot-seeds (pre-registered lane t3). [§4.11]

8. **It is instant.** The key is one rotation and one scale, fitted in closed form with no gradient steps: a median
   **0.37 ms** in the head-start race and 0.50 ms per robot in the 20-robot sweep. Bringing up a new robot took a median
   262 s of play and world-model training plus 2.1 s of calibration. [§4.7, §4.9]

9. **Bodies transfer too (exploratory).** With a second key for the body part of the latent, a robot steered with
   another robot's entire world model, its dynamics included: the fleet's D5 arm with each of three sensors succeeded in
   **59.4%** of episodes, against 35.7% for the straight line, 34.3% with the body key replaced by a random rotation and
   1.4% with both keys random, better than all three in **12 of 12** pair-seeds. Between two similar but different
   3-link arms (B3, E3): 49.5% against 34.5%, in 4 of 4 pair-seeds. The new robot still trains its own encoder; the keys
   map it into the donor's frame. [§4.12]

## Where to see it

| What | File |
|---|---|
| Submission kit: rubric mapping, form answers, 3-minute video script, live run-of-show | `showcase/SUBMISSION.md` |
| 3-minute film (no voice-over, original music) | `FINAL/platos_key_film.mp4` |
| Interactive plots + videos | `showcase/live.html` |
| Pitch script | `showcase/PITCH.md` |
| Slide deck (arrow keys) | `showcase/deck.html`; for Google Slides import: `showcase/deck.pptx` |
| Headline figures | `showcase/figures/` (`hero_success.png`, `hero_fails_less.png`, `labels_saved.png`, `little_practice.png`, `never_seen_robots.png`) |
| Videos | `showcase/videos/` |
| Full audited report (method, all results, limits) | `REPORT.md`; claim-by-claim evidence: `evidence/index.html` |

Videos: `new_robot_heatmap_keyed_vs_random.mp4` (live demo robot, first three hazard-in-the-way episodes, not chosen by
outcome), `panda_3d_key_avoids_hazard.mp4` (chosen episode), `ur5e_to_panda_3d_key_vs_random.mp4`, and two random sweep
designs re-run on a laptop for video (`random_robot_05_cartesian.mp4`, `random_robot_08_heatmap_6link.mp4`; illustrations
chosen for variety, their own run summaries are in `showcase/videos/sweep_demo_runs/`).
