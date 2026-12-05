# Lane t5_body plan (written 15:40 AEDT, 5 Dec 2026, before any run; code base `a1a7b3c`)

**Status: exploratory.** The idea came up after the main results were known, and there is no time for a pilot.
Everything below is fixed before the first run. Seeds 50 and 51 are this lane's own range (50–59); they are not re-rolled.

## Question
The main method keys only the **world** part of the latent (goal, plate, end effector). Each robot's **body** part
(its joints) is never transferred. Can the body part move through a key too, so that a robot can borrow another
robot's whole world model (body dynamics included), not only its value and safety heads?

## Robots (same v2 recipe as the main lane: split latent, per-stream encoders, balanced loss, calibration whitening)
- **2-D, same body, different sensors:** the fleet's D5 arm (5 links) with each of the three sensors (Cartesian, polar,
  heat map). 6 ordered recipient/donor pairs.
- **2-D, similar but different bodies:** B3 and E3 (both 3 links; different link lengths, base, joint gain, sensor). 2 ordered pairs.
- **3-D, real kinematics, similar but different arms:** UR5e and xArm6 (both 6 joints). 2 ordered pairs.
- **3-D, SO-101:** the fleet SO-101 (heat-map-style sensor) as recipient; donor = an SO-101 twin with a Cartesian sensor
  (same body, different sensor). Cross-body reference = the 3-D lane's ring of UR5e + Panda.

## Keys
- World key: orthogonal Procrustes + scale on 512 shared calibration poses (seed 333), as in the main lane.
- **Body key:** orthogonal Procrustes + scale on the body latents of 512 matched joint configurations (both robots set the
  same joint angles; drawn from the recipient's play, seed 333); held-out check on 1,000 others (seed 444).
- Controls: random rotation (same means and scale) and shuffled pairs.

## Measures and bars (each per pair-seed)
1. **Body swap test.** Recipient body latent → body key → donor's body decoder; R² of the joint sin/cos channels on the
   1,000 held-out configurations. Bar: R² ≥ 0.9 and above both controls.
2. **Borrowed dynamics.** From held-out recipient play, encode the recipient's state, key world and body into the donor's
   frame, roll the **donor's** dynamics with the recipient's actions for 5 steps, decode the end effector. Bar: 5-step
   end-effector error below the random-rotation keys and below "no motion"; reported next to the recipient's own model.
3. **Control with a borrowed world model.** Zero target labels: MPC uses the donor's dynamics and the donor's heads
   (`borrowed_world_model`). Compared with the main method (own dynamics + donor heads), body key replaced by a random
   rotation, both keys random, own labels, and the straight-line reach. 200 episodes per recipient-seed in 2-D, 100 in 3-D,
   same episodes for every condition. Bar: borrowed_world_model beats both random-key conditions and the straight line.
4. **SO-101.** Bar: heads from the body-matched twin (keyed, zero labels) succeed more often than heads from the
   UR5e + Panda ring, in both seeds.

Same MPC settings as the main lane (2-D) and the 3-D lane (3-D). Results are descriptive (2 seeds); no p-values claimed.

## Deviations (16:20 AEDT, before any result existed; no model had finished training)
The laptop was overloaded (load ~28 on 8 cores) and no world model had finished after 35 minutes. To finish before the
18:00 submission: (1) the 3-D runs use seed 50 only (seed 51's 3-D training was stopped), so the SO-101 bar is judged on
one seed; (2) 2-D control uses 100 episodes per recipient-seed instead of 200. Nothing else changed.
