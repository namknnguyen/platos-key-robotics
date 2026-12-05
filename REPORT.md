# Plato's Key for robots: one rotation moves a fleet's knowledge into a new robot body

*Alloy Robotics × OpenAI Physical AI Hackathon, 5 December 2026. Everything below is simulation: 2-D
planar arms, plus the kinematics of three real arm models in §4.8 (see "What is simulated"). Every number is checked
against the saved output that produced it; the evidence page `evidence/index.html` shows each one highlighted in its file.*

## Summary

Separately trained world models of different robot bodies learned the same world up to one rotation, and a new robot
used the fleet's value and hazard knowledge through that rotation with zero task labels of its own. All of this is in
simulation.

- **One rotation links different bodies (pre-registered H1, supported).** Six simulated 2-D arms differ in joints, action
  space and sensors. A key fitted in closed form on shared calibration poses beat a random rotation and a shuffled-anchor
  key in 60 of 60 pair-seeds, in both recipes. With the improved (v2) recipe every pair could read the other robot's world
  state (R² ≥ 0.9 in 60 of 60); with the pre-registered v1 recipe only 24 of 60 reached R² ≥ 0.9 (§4.1, §4.2). On the published
  kinematics of UR5e, Franka Panda and SO-101 (SO-101 scaled ×2; bases, task and sensors ours) the test passed in 12 of 12
  pair-seeds, R² 0.950 to 0.973 (§4.8).
- **A new robot steers with the fleet's knowledge and no task labels (H2, supported).** Keyed robots succeeded in 67.1%
  of episodes (v2; v1: 61.8%), against 1.3% with a random rotation and 35.5% for a straight-line controller that knows
  the goal. On real arm kinematics the key beat every baseline on UR5e (62.0%) and Panda (69.3%) but not on SO-101.
- **It works on robots that never existed (exploratory).** Of 20 new arm designs drawn at random from the fleet's design
  family (§4.9 gives the ranges), the gate deployed 19, and on all 19 the keyed robot beat both the random rotation and the straight line (mean success 68.1% vs 35.9%),
  with zero task labels (§4.9).
- **With little practice, the fleet's knowledge beats the robot's own (lane t3).** With only 25 play trajectories a new
  robot succeeded in 43.1% of episodes through its key, against 30.1% with heads trained on its own 1,025 labelled states,
  better in all 4 target-seeds; with 100 or more trajectories its own labels did better (§4.11).
- **The key is worth about 100 to 300 of the robot's own labels and is fitted in about a millisecond.** With v2, a value
  head trained from scratch needed 300 of the robot's own labels to match the keyed head in 11 of 12 target-seeds (100 were
  enough in the other one; §4.2); with v1, 100 labels already matched it in 5 of 8. In the head-start race 100 labels were not enough on any of 6 robots (§4.7, exploratory).
  Fitting the rotation took a median 0.37 ms in the race and 1.0 ms in the demo.
- **In v1, keys the label-free gate deployed and keys it refused differed sharply, with a confound.** Deployed: 61.8% of
  episodes succeeded; refused: 7.9% (pooled, descriptive); one deployed target-seed (A2, seed 1, fallback ring) still fell
  below the straight line (27.0% vs 39.5%). Ignoring the gate cut success to 24.0%.
  But every refused robot had a heat-map sensor, those robots also did worse with their own heads, and an MLP key worked
  on them; in v2 the gate refused nothing, and in 3-D it did not flag SO-101's failure (§4.8).
- **What did not work.** An MLP adapter fitted on the same calibration poses steered better than the rotation (90.5% vs
  67.1% in v2), at about 5,500 times the fitting cost (seconds instead of milliseconds, still small next to training a
  world model). The robot's own heads trained on 1,000 labels beat the key (92.0%).
  Keys without paired calibration poses failed (median R² −0.82). From synthetic camera images the key still beat both
  controls in 12 of 12 pair-seeds, but world-state R² stayed below 0.4 (§4.10). The pre-registered v1 recipe did not key heat-map
  robots and its head-start hypothesis (H3) was not supported; v2 fixed both but was chosen after the pilot and after
  seeing some v1 ring-membership logs.

## 1. The problem and the idea

When a team moves to new robot hardware, the expensive learned parts usually start again from zero: value
functions, safety knowledge paid for in failures, success detectors. The body changed, but the world did not.

[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Hazy Research, 25 Nov 2026)
showed that one language model can read another model's internal representation of a fact after one
closed-form rotation and scale. We asked the robotics version: do world models trained separately on different
bodies, action spaces and sensors learn the same world up to a rotation, and can a new robot use the fleet's
learned knowledge through that rotation with no task labels of its own?

`robokey` is a stage in the training pipeline. After any robot is trained, it deposits a key into a KeyRing.
A new robot trains only its own world model on reward-free play, runs a fixed calibration routine with its
own inverse kinematics, and gets the fleet's value and hazard heads through one closed-form rotation, after a
label-free check decides whether the key can be trusted.

## 2. What is new

Compared with the closest work we found (`sources/SOURCES.md`):

- **Plato's Key** maps hidden states between language models using shared facts. We apply the same closed-form
  map (one rotation and one scale) to *world models of different robot bodies*, and use it to transfer
  value and hazard heads into a planner.
- **Policy Stitching and Perception Stitching** (arXiv 2309.13753, 2406.19971) align modules using relative
  representations, which have to be built into training. **Cross-embodiment latent alignment** (arXiv
  2406.01968) and **UniLatent** (arXiv 2611.10061) train an alignment network. Our key is fitted after
  training in closed form, in about a millisecond, from a calibration routine.
- Additions we did not find in prior work: (a) **calibration anchors**, a fixed list of task-space poses that
  every past and future robot visits with its own IK, standing in for Plato's Key's shared facts; (b) a
  **key-ready world-model recipe** that makes separately trained world models rotation-compatible, including
  **calibration whitening** (whiten the world latent on the shared calibration poses, not each robot's own
  play data); (c) a **label-free read-back gate** that decides whether to deploy a key and which robots join
  the ring; (d) a **KeyRing**, which uses generalised Procrustes analysis to put a whole fleet in one frame.

This novelty statement comes from a literature search on 5 December 2026 (abstracts and summaries, not full
papers). It is not an exhaustive review.

## 3. Setup and method

**Fleet.** Six simulated planar arms share one world (`robokey/env.py`, `ZOO_SPEC`). They differ in body
(2 to 6 links, different link lengths, joint gains and base poses), in action space (one joint-velocity
command per joint) and in sensors. Each robot observes the sine and cosine of its joint angles, its
end-effector position in its own base frame, and the goal and hot-plate positions in its own base frame
through one of three sensor types: Cartesian (A2, D5), polar range-and-bearing (B3, F6), or a 6×6
radial-basis "heat-map" code standing in for a coarse camera (C4, E3).

**Task.** Move the end effector to within 0.06 of the goal in 80 steps without touching a hot plate of
radius 0.15. In about two-thirds of task episodes (67% in the confirmatory runs) the plate sits on the straight line from start to goal.

**World models.** Each robot trains its own latent world model (encoder, residual latent dynamics,
decoder) on reward-free random play only: 1,000 trajectories of 40 steps. No rewards, labels or plate contact are needed.

**Knowledge heads (the expensive part).** A library robot's value head (shortest-path cost-to-go around the
plate) and clearance head (distance to the plate edge) are trained on its own labelled states. In this
simulator the labels are exact geometry. In a real fleet they would come from RL, human labels or failures.

**Calibration anchors.** A fixed list of task-space configurations (goal position, plate position,
end-effector position). Every robot visits the same list with its own inverse kinematics. Three
disjoint lists are used: whitening during training (seed 777, 2,048 poses), key fitting (seed 333, 512 poses)
and held-out testing (seed 444, 1,000 poses).

**Key.** Plato's-Key map from the new robot's world latent to the library's: one orthogonal rotation and
one global scale, `z_lib ≈ μ_lib + s·R(z_new − μ_new)`, with `R = UVᵀ` from the SVD of the centred
cross-covariance and `s` the ratio of Frobenius norms. Closed form, no gradient steps.
Controls: a random rotation with the same means and scale, and Procrustes fitted on shuffled anchor pairs.
Alternatives: ridge regression (closed form, penalty by 5-fold CV) and an MLP adapter trained by gradient descent.

**KeyRing.** Generalised Procrustes analysis over the library robots puts every member in one universal
frame. Heads are trained on the pooled, keyed experience of all members. A new robot fits one key into the ring.

**Read-back gate.** Calibration poses are known by construction. The ring trains a probe on its members'
calibration latents only. A new robot's keyed held-out calibration latents are read back through it, and the
gate statistic is the worst of the median goal, plate and end-effector position errors. Deploy if ≤ 0.10. The
same test, leave-one-out, decides which library robots join the ring. No task data is used.

**Control.** Random-shooting MPC in the new robot's own latent world model (256 candidate actions, horizon 3),
scoring candidates with the (keyed) value head plus a penalty when the (keyed) clearance head drops below 0.08.

**The key-ready recipe** (found in the development-seed pilot):
1. Split the latent into an 8-dimensional world part (keyed) and a body part (never transferred).
2. Balance the reconstruction loss across sensor groups (joints, end effector, goal sensor, plate sensor).
3. Calibration whitening: compute the isotropy penalty `‖Cov(z) − I‖²` on the shared training-calibration poses,
   not on each robot's own play data.
4. (v2 only) Per-stream encoders: the end-effector stream and the exteroceptive stream get separate encoders
   inside the world latent (2 + 6 dimensions).

**Checks of the machinery.** The closed-form value labels (shortest path around the plate) match a brute-force
visibility-graph search to within 3.86e-06 over 60 random cases (`tests/test_geodesic.py`). On synthetic data the
Procrustes key recovers a known rotation to 1.78e-14 and a known scale of 2.5 (2.500000 recovered), and GPA puts all members in
one frame to 7.98e-17 (`tests/test_keys.py`).

## 4. Results

### 4.1 Pre-registered recipe (v1), fresh seeds 1 and 2

Runs `20261205-114143` (seed 1) and `20261205-114144` (seed 2); analysis `analysis/v1/` (`summary.json`).

**H1, v1 (swap test): supported.** The rotation key beat the random-rotation control and the shuffled-anchor control in
60 of 60 pair-seeds each (one-sided sign test p = 8.7e-19; pairs within a seed share models, so p is approximate).
World-state R² through the rotation: median 0.97 (minimum 0.95) over the 24 pair-seeds between metric-sensor robots,
median 0.56 over the 36 involving a heat-map robot.

**Gate, v1.** The read-back gate deployed all 8 metric-sensor target-seeds (read-back 0.036–0.085) and refused all 4
heat-map target-seeds (0.196–0.362). For seed 1, A2's ring fell back to all five candidates (ERRATA 3), and D5's and
F6's rings had a single member (B3), which the later KeyRing class would refuse.

**H2, v1 (zero-shot control): supported.** On the 8 deployed target-seeds × 200 episodes, the keyed rotation heads
succeeded in 61.8% of episodes (95% interval 59.5–64.0%), against 1.4% (random rotation), 0.9% (shuffled anchors) and
37.1% (privileged straight line). Lower 99% bounds of the differences: +57.6, +58.2 and +20.9 points. Without the
fallback target the differences stay positive (lower bounds +62.1, +63.0, +25.9 points; 7 target-seeds).
The keyed robot hit the plate in 14.4% of episodes against 61.1% for the straight line. The table also holds the v2
results (§4.2).

| Condition (deployed target-seeds × 200 episodes; v1: 8, v2: 12) | v1 success | v1 plate hits | v2 success | v2 plate hits |
|---|---|---|---|---|
| Keyed rotation, zero labels | 61.8% | 14.4% | 67.1% | 12.5% |
| Keyed ridge, zero labels | 64.3% | 10.8% | 68.1% | 11.9% |
| Keyed MLP adapter, zero labels | 84.8% | 9.6% | 90.5% | 4.2% |
| Own heads, 41,000 labels | 95.8% | 0.6% | 93.9% | 1.7% |
| Own heads, 1,000 labels | 94.8% | 1.2% | 92.0% | 2.8% |
| Own heads, 100 labels | 57.6% | 25.9% | 43.5% | 31.7% |
| Ungated ring (all five sources) | 24.0% | 50.8% | 67.1% | 12.5% |
| Straight line (knows the goal) | 37.1% | 61.1% | 35.5% | 62.1% |

**H3, v1 (head start): not supported.** The keyed value head beat a head trained on 100 of the robot's own labels in 3 of
8 deployed target-seeds (median R² 0.92 vs 0.93). Measured as labels, the key was worth 100 labels in 5 target-seeds
and 300 in the other 3 (`analysis/v1/label_equivalent.csv`).

**H4, v1 (gate validity, descriptive).** Keyed-rotation success was 61.8% on deployed targets and 7.9% on refused ones.
This is confounded with sensor type: all 4 refused target-seeds are heat-map robots, which also did worse with their own
heads (1,000 labels: 41.5% against 94.8% on deployed targets), so the gap cannot be attributed to the key alone.

In v1, two results go against the Plato's-Key picture: a small MLP adapter fitted on the same 512 calibration poses beat
the rotation (84.8% vs 61.8% success), and it also worked on the refused heat-map robots (87.6%). The calibration
anchors carry the transfer; in v1 a single rotation is not enough for every sensor.

Figures: `figures/v1/fig1_control.png`, `fig2_label_curve.png`, `fig3_anchors.png`, `fig4_swap_matrix.png`.

### 4.2 Improved recipe (v2, chosen after the pilot), fresh seeds 3 and 4

Runs `20261205-121047` (seed 3) and `20261205-121050` (seed 4); analysis `analysis/v2/` (`summary.json`). Same
hypotheses, sets, gate and planner as v1; the only change is per-stream encoders. Because v2 was chosen after the pilot
(and after some v1 ring-membership log lines had been printed; addendum A), read these as a post-hoc recipe tested on
fresh seeds.

**H1, v2 (swap test): supported.** The rotation key beat both controls in 60 of 60 pair-seeds each (one-sided sign test
p = 8.7e-19). Every one of the 60 pair-seeds reached world-state R² ≥ 0.9 (minimum 0.92). Pairs involving a heat-map robot
now transfer as well as the others: median 0.96 (v1: 0.56), against 0.97 between metric-sensor robots.

**Gate, v2.** Every robot passed. All five candidates joined every ring (no fallback), and all 12 target-seeds were
deployed (read-back 0.035–0.079), heat-map robots included.

**H2, v2 (zero-shot control): supported.** On all 12 target-seeds × 200 episodes, the keyed rotation heads succeeded in
67.1% of episodes (95% interval 65.3–68.9%), against 1.3% (random rotation), 1.6% (shuffled anchors) and 35.5% (privileged
straight line); lower 99% bounds of the differences +63.7, +63.3 and +28.7 points. The heat-map robots, refused in v1, now
work: keyed success 61–70% on C4 and E3 (v1: 3–11%). Keyed heads with zero labels beat the robot's own heads trained on 100
labels by 23.7 points (lower 99% bound +20.8); own heads with 1,000 labels still do better (92.0%). Table in §4.1.

![Task success on new robots, v2 recipe](figures/v2/fig1_control.png)

**H3, v2 (head start): supported.** The keyed value head beat a head trained on 100 of the robot's own labels in 11 of 12
target-seeds (median R² 0.96 vs 0.91). Measured as labels, the key was worth 300 labels in 11 target-seeds and 100 in 1
(`analysis/v2/label_equivalent.csv`).

**H4, v2 (gate validity).** Not testable: the gate refused no robot. The ungated ring is therefore identical to the gated one.

### 4.3 Exploratory comparisons

These comparisons were listed as secondary in the pre-registration and are reported without pre-registered tests (the
ring-size p-values are descriptive). Restricting the fine-tune and calibration-pose tables to robots that pass the gate
was decided after the v1 results (post hoc).

**Which key?** A small MLP adapter, fitted by gradient descent on the same 512 calibration poses, is the best key in both
recipes: swap-test R² median 0.99 (v1) and 1.00 (v2), against 0.75 and 0.96 for the rotation and 0.82 and 0.97 for ridge;
task success 84.8% and 90.5%, against 61.8% and 67.1% for the rotation (table in §4.1). Unlike Plato's Key for language
models, where learned maps rarely beat the rotation, here a nonlinear key helps. All three keys use only calibration poses,
no task labels.

**Gating matters when some robots are not compatible (v1).** Building the ring from all five other robots instead of the
gated members cut keyed success from 61.8% to 24.0% and raised plate hits from 14.4% to 50.8% on the same targets.

**Fine-tuning with a few labels (E7, robots that pass the gate).** Median held-out value-head R²:

| Own labels used | v1 scratch | v1 keyed, no labels | v1 keyed + fine-tune | v2 scratch | v2 keyed, no labels | v2 keyed + fine-tune |
|---|---|---|---|---|---|---|
| 30 | 0.59 | 0.92 | 0.91 | 0.32 | 0.96 | 0.92 |
| 100 | 0.93 | 0.92 | 0.95 | 0.87 | 0.96 | 0.96 |
| 300 | 0.97 | 0.92 | 0.97 | 0.97 | 0.96 | 0.97 |
| 1,000 | 0.98 | 0.92 | 0.97 | 0.98 | 0.96 | 0.98 |

With 30 labels the keyed head (with or without fine-tuning) is far ahead of training from scratch; scratch catches up
with the zero-shot keyed head by 100 labels in v1 and by 300 in v2. Fine-tuning the keyed head on 30 labels slightly lowers it in v2 (0.92 against 0.96 with no labels).

**How many calibration poses?** For the rotation key (robots that pass the gate, median value-head R²): 0.13 / 0.47 with 8
poses (v1 / v2), 0.78 / 0.87 with 16, 0.86 / 0.91 with 32, and 0.92 / 0.93 with 512. A few dozen poses give most of the
benefit. These curves use an anchor consensus without unit normalisation (ERRATA 4).

**Bigger rings?** For metric-sensor targets with metric-sensor sources, value-head R² rose with ring size in v1 (Spearman
ρ = 0.35, p = 0.009, 56 rings) but not clearly in v2 (ρ = 0.22, p = 0.10).

### 4.4 How the recipe was found (pilot, development seed 0, exploratory)

The recipe was developed on development seed 0, whose results are not used in any test. Swap test
(30 ordered robot pairs): a key is fitted on 512 calibration poses; the donor's latents for 1,000 other
calibration poses are keyed into the recipient's frame and read by the recipient's own world-state probe (trained on
the recipient's play data). The score is R² of the decoded goal, plate and end-effector positions.
Source: `analysis/pilot/recipe_progression.csv` (from `runs/_pilot/`).

| Recipe step | Rotation R², median (all 30 pairs) | Pairs of metric-sensor robots (12) | Pairs involving a heat-map robot (18) | Random-rotation control |
|---|---|---|---|---|
| 1. Plain world model (32-d latent, whitened on own play data) | 0.72 | 0.77 | 0.69 | −1.31 |
| 2. + split world / body latent (world part keyed) | 0.03 | 0.95 | −5.26 | −1.37 |
| 2b. Split, without the isotropy term | 0.63 | 0.84 | −3.59 | −1.62 |
| 3. + sensor-group-balanced reconstruction | 0.83 | 0.95 | 0.80 | −1.35 |
| 3b. Same, 6-d world latent | 0.61 | 0.90 | 0.38 | −1.47 |
| 4. + calibration whitening (**v1 recipe**) | 0.68 | 0.97 | 0.53 | −1.10 |
| 5. + per-stream encoders (**v2 recipe**) | 0.96 | 0.97 | 0.94 | −0.87 |

Two steps helped one kind of robot and hurt the other. Splitting the latent raised metric-sensor pairs from
0.77 to 0.95 but broke pairs involving a heat-map robot (median −5.26); the median keyed end-effector error rose
from 0.25 to 0.55. Calibration whitening raised metric-sensor pairs to 0.97 but lowered heat-map pairs from 0.80 to
0.53. Per-stream encoders (a separate encoder for the end-effector stream) brought heat-map pairs to 0.94 while
keeping metric-sensor pairs at 0.97, and cut the median keyed end-effector error to 0.02.

**Replication on fresh seeds (pre-registered as exploratory, addendum C).** The three main recipes were re-run with the same
swap test on seeds 5 and 6 (60 pair-seeds per recipe), all on one Antioch cloud session (Python 3.12, torch 2.11) rather than
the laptop. Source: `analysis/ablation/recipe_fresh_seeds.csv` (run `20261205-033455`; the run id is in UTC).

| Recipe (seeds 5 and 6, 60 pair-seeds) | Rotation R², median | Metric-sensor pairs | Pairs involving a heat-map robot | Pairs with R² ≥ 0.9 |
|---|---|---|---|---|
| Plain world model | 0.73 | 0.75 | 0.70 | 0% |
| v1 recipe | 0.79 | 0.97 | 0.52 | 40% |
| v2 recipe | 0.96 | 0.96 | 0.96 | 100% |

The pre-registered prediction holds on fresh seeds: on pairs involving a heat-map robot, v2 beats both v1 and the plain
model, and v2 is the only recipe in which every robot pair is rotation-compatible. Unlike the pilot, v1 beats the plain
model on the all-pairs median.

### 4.5 Stretch: keys without paired calibration poses (exploratory)

Can a new robot be keyed in without visiting the same poses as the library, by matching the two latent
distributions instead? Design and prediction were written before running (`PREREGISTRATION.md`, addendum B):
Wasserstein Procrustes (alternate Hungarian matching and Procrustes, 20 random restarts) on two independently
sampled calibration sets of 512 poses each, v2 seed-3 models, all 30 ordered pairs, scored with the same swap test.

| Key (v2 models, seed 3, 30 ordered pairs) | World-state R², median | Range | Pairs with R² ≥ 0.9 | Pairs where the decoded goal sits nearer the true plate on most poses |
|---|---|---|---|---|
| Paired calibration poses (Procrustes) | 0.97 | 0.94 to 0.99 | 30 of 30 | 0 of 30 |
| Unpaired (Wasserstein Procrustes) | −0.82 | −1.25 to 0.18 | 0 of 30 | 13 of 30 |

As predicted, the unpaired key failed. Goal and plate positions are drawn from the same distribution, so distribution
matching has no way to tell them apart. In 6 of 30 pairs the key clearly swapped them: the decoded goal lay nearer the
true plate than the true goal on more than three-quarters of held-out poses (a cut-off chosen after seeing the values).
In most other pairs that share was between 0.4 and 0.6, close to chance. With paired poses it never exceeded 0.023.
The other channels fail too: the median end-effector error is 0.45 against 0.03 with paired poses. A likely reason
is that in this calibration design all three positions are spread almost uniformly over the same square, and the square's
own rotations and reflections leave that distribution unchanged, so distribution matching has many equally good answers.
Paired calibration poses are what make the key work here.
Source: `analysis/stretch/unpaired_summary.csv` (from run `20261205-125950`). The best-restart selection uses an
approximate matching cost (ERRATA 7).

### 4.6 Live demo: bring up a robot that has never existed

`demo/bring_up_new_robot.py` brings up a robot that is not in the fleet: 4 links (0.55, 0.5, 0.45, 0.3), base at
(−0.75, 0.6), a heat-map sensor. The library is the v2 fleet of seed 3; all six robots passed the leave-one-out
read-back gate (0.034–0.066) and joined the KeyRing. The recorded run (`demo/final/`, one run, descriptive only):

1. The new robot collected 40,000 reward-free play transitions and trained its own world model (3,000 steps, 635 s on
   the laptop while other experiments were running).
2. It ran the calibration routine with its own IK (1.8 s, every pose reached) and fitted the key in 1.0 ms.
3. Read-back error 0.050, under the 0.10 gate: deploy.
4. On 100 task episodes (61% with the plate in the way) it succeeded in 67% with zero task labels and hit the plate in
   7%. The same robot with a random-rotation key succeeded in 0% (plate hits 20%); the straight-line controller that
   knows the goal succeeded in 40% (plate hits 60%).

The GIFs (`demo/final/episode_*.gif`) show the first three episodes with the plate in the way, keyed robot next to the
random-rotation control; they were not selected by outcome.

### 4.7 What the key saves: labels, not compute (exploratory)

Design written before running (`PREREGISTRATION.md`, addendum E). Each robot of the v2 seed-3 fleet in turn is the
new robot, keyed into a KeyRing built from the other five. On 10,000 held-out play states of the new robot we score
its value and clearance heads: the keyed head with no labels and no training; heads trained from scratch on 100,
1,000 or all 31,000 of the new robot's own labels; and the keyed head fine-tuned on the same labels. R² is recorded
at 0, 25, 50, 100, 200, 500, 1,000 and 2,000 gradient steps. Medians over the 6 robots; descriptive, no test.
Source: `analysis/race/race_summary.csv` (run `20261205-144958`, laptop, 4 threads).

| Median of 6 robots | Keyed, zero-shot | Scratch, 100 labels | Scratch, 1,000 labels | Scratch, 31,000 labels | Keyed + fine-tune, 1,000 labels |
|---|---|---|---|---|---|
| Value R² (keyed zero-shot: no training; others: after 2,000 steps) | 0.96 | 0.90 | 0.98 | 0.98 | 0.98 |
| Robots where scratch reaches the keyed zero-shot value R² | — | 0 of 6 | 6 of 6 | 6 of 6 | — |
| Clearance R² (same) | 0.97 | 0.94 | 0.99 | 0.99 | 0.99 |
| Robots where scratch reaches the keyed zero-shot clearance R² | — | 1 of 6 | 6 of 6 | 6 of 6 | — |

- With 100 labels of its own, a value head trained from scratch did not reach the keyed zero-shot R² on any of the 6
  robots within 2,000 steps. With 1,000 labels it did on all 6, by the 500-step checkpoint (median 0.56 s of training).
  The race grid therefore places the key between 100 and 1,000 of the new robot's own labels; the finer grid of §4.2
  places it at 300 labels in 11 of 12 v2 target-seeds.
- The saving is labels, not compute: a head trains in seconds here. In a real fleet, labels are what cost robot time,
  human effort or crashes (§5).
- When labels exist, the keyed head is a better starting point: with 1,000 labels, after 25 steps the fine-tuned keyed
  head has value R² 0.97 against 0.61 for a scratch head (`figures/race/fig_race.png`). With 100 labels, fine-tuning
  lowered the keyed head slightly (0.96 to 0.95 after 2,000 steps), as in §4.3.

![Head-start race](figures/race/fig_race.png)

**Cost of a key.** Fitting the rotation key took a median 0.37 ms per new robot (0.17 to 0.99 ms). Ridge took 2.9 to
17.6 ms. The MLP adapter, trained by gradient descent, took 1.3 to 3.8 s, a median of about 5,500 times the rotation's
time; it does give higher control success (§4.1, §4.2). Building the ring from five members (generalised Procrustes plus
two pooled heads of 3,000 steps each) took 7 to 19 s. Source: `analysis/race/key_times.csv`.

### 4.8 Real 3-D arm kinematics: UR5e, Franka Panda and SO-101 (lane t1_3d)

A second team lane repeated the swap and control tests on the published kinematic chains of three real arms:
UR5e (6 joints), Franka Panda (7) and SO-101 (5, geometry scaled ×2 to reach the same workspace). Kinematics only:
no dynamics, contact, real sensors or hardware; base placement, task and sensor encodings are ours. Both tests were
pre-registered (`lanes/t1_3d/PREREG.md`) before the confirmatory seeds 11 and 12 ran. Full write-up and sources:
`lanes/t1_3d/RESULTS.md`.

**Swap test (H1, passes in 12 of 12 pair-seeds).** Through one rotation fitted on 512 calibration poses, each arm reads
another arm's 3-D world state (goal, hazard, end effector) with R² 0.950 to 0.973. Random-rotation and shuffled-anchor
controls give −0.505 or lower; an arm reading its own latents gets 0.985 to 0.990. Mean position error through the key:
goal 3.3 cm, hazard 3.4 cm, end effector 2.5 cm, against 22 to 25 cm for the controls.
Source: `lanes/t1_3d/analysis/floor_verdict.json`.

**Zero-shot control (H2, passes on 2 of 3 arms, the pre-registered bar).** Each arm plans with value and clearance
heads trained only on the other two arms' data, reached through the key, with no task labels of its own. H2 holds for
an arm if the key's success is above all three baselines. Source: `lanes/t1_3d/analysis/target_h2.csv`.

| Target arm (seeds 11 and 12, 400 episodes each) | Key, zero-shot | Straight line | Random rotation | Shuffled anchors | Own labels (reference) | Key − straight line, 95% CI (points) |
|---|---|---|---|---|---|---|
| UR5e | 62.0% | 49.8% | 0.5% | 1.8% | 64.8% | +12.3 [+7.5, +17.0] |
| Franka Panda | 69.3% | 54.3% | 1.3% | 0.0% | 61.5% | +15.0 [+9.3, +21.0] |
| SO-101 | 45.8% | 50.0% | 0.3% | 0.3% | 67.5% | −4.3 [−9.0, +0.8] |

Each entry is rounded from the unrounded value, with exact .5 ties rounded away from zero, so a difference can differ by 0.1
from the difference of the rounded rates (e.g. UR5e +12.3 from 0.1225). The lane's own `RESULTS.md` rounds ties differently.

On UR5e and Panda, heads borrowed from other arms steer about as well as the arm's own labelled heads. SO-101 is a
negative result: with borrowed heads it fell 4.3 points below the straight-line controller (95% CI −9.0 to +0.8), so H2
fails for it. In a post hoc check (exploratory, run
`20261205-143012`), the read-back gate deployed all three arms in both seeds (read-back error 2.8 to 3.6 cm, under the
5 cm threshold fixed before it was computed), so it did not flag SO-101. SO-101's world state translates as accurately as
the others'. Our untested guess is that what fails is steering its body with heads learned on other bodies. A position
read-back alone was not enough here to decide when to trust borrowed skills. The lane's pre-registered five-arm stretch
(a gated ring of four arms, and a test of the gate) was not run.

### 4.9 Twenty robots that never existed (exploratory)

Design written before running (`PREREGISTRATION.md`, addendum D). `experiments/random_robot_sweep.py` drew 20 new arms at
random (fixed seeds 7000 to 7019): 2 to 6 links with random lengths, base position, heading and joint gain, and a
Cartesian, polar or heat-map sensor. None is in the fleet, but all come from its design family: link count (2 to 6),
joint gain (0.8 to 1.2) and the three sensor encodings span the fleet's own ranges. Base distance (0.75 to 1.0 from the
workspace centre), heading (facing the centre within ±0.4 rad) and total reach (1.35 to 1.95, and at least (d + 0.64)/0.95
for base distance d) vary more widely than in the fleet (0.88 to 0.95, facing the centre exactly, 1.75 to 1.80). Each trained its own v2 world model on reward-free play
(3,000 steps), ran the calibration routine and fitted one closed-form key into the cached v2 seed-3 KeyRing, then was
scored on 100 task episodes with zero task labels. All ran on one Antioch session (run `20261205-034851`, UTC).
Descriptive, no test; no robot was dropped or re-drawn. Source: `analysis/sweep/sweep_summary.json`, `analysis/sweep/robots.csv`.

- The gate deployed 19 of 20 robots. It refused robot 2, a 2-link arm that reached only 42% of the calibration poses
  (read-back 0.142); this refusal was predicted before running from a local IK check. Its keyed success was 5%.
- On all 19 deployed robots, keyed success was higher than both the random-rotation key and the straight-line controller,
  by at least 13 points over the straight line. Mean success: keyed 68.1%, straight line 35.9%, random rotation 2.6%. Plate hits: 16.3%, 62.8% and 27.7%.
- Mean keyed success by sensor (deployed robots): Cartesian 80.4% (5 robots), heat-map 70.0% (5), polar 60.1% (9).
- Per robot (median): play data and world-model training 262 s, calibration 2.1 s, key fit 0.50 ms (at most 0.63 ms), on shared cloud
  CPUs (3 threads per robot, 8 robots at a time).

![Sweep of never-seen robots](figures/sweep/fig_sweep.png)

### 4.10 Synthetic camera images (lane t4_pixels)

A third lane gave three planar arms synthetic 32×32 RGB camera images (plus joint sensors and a measured gripper position)
instead of state sensors, and trained each arm's image world model from scratch on Antioch, seeds 41 and 42. The design
was pre-registered (`lanes/t4_pixels/PREREG.md`) before both runs. Offline scoring only, with no closed-loop control.
Full write-up: `lanes/t4_pixels/RESULTS.md`.

- **Alignment (pre-registered target, met).** The rotation key beat the random-rotation and shuffled-anchor controls in
  12 of 12 ordered pair-seeds. But world-state R² through the key was low, 0.094 to 0.381, partly because the image world
  models themselves barely encode the goal: each arm reading its own latents reached only 0.387 to 0.526, with goal R² below zero
  for every arm (the key also loses some hazard information). The image models were trained much less than the main
  lanes' models: 500 steps on 192 play trajectories of 16 steps, against 3,000 steps on 1,000 trajectories of 40 steps.
- **Borrowed heads.** The keyed clearance head beat both controls and the mean in all 6 target-seeds (R² 0.627 to 0.768).
  The keyed cost-to-go head did so in only 2 of 6.
- **Gate.** The read-back gate refused all 6 target-seeds, including the 2 that met the pre-registered "useful" rule (cost-to-go R² 0.235 and 0.005), so this
  lane could not test whether the gate picks out good transfers.

### 4.11 A new robot with little practice (lane t3_budget)

A fourth lane asked how much reward-free play a new robot needs before the fleet's heads, reached through its key, are
enough. For each of seeds 31 and 32 it trained two library robots (A2, B3) on 1,000 play trajectories, built one KeyRing
(both passed the leave-one-out gate) and then trained fresh world models for two held-out targets (D5, F6) on 25, 50,
100, 250, 500 or 1,000 play trajectories of 40 steps. Keyed heads (zero task labels) were compared with heads trained on
every labelled state of the target's own play at the same budget, on 200 task episodes per target, seed and budget. The
design was pre-registered before any T3 seed (`lanes/t3_budget/PREREG.md`). Full write-up: `lanes/t3_budget/RESULTS.md`.

- **With 25 play trajectories the key beat the robot's own labels.** 345 of 800 episodes succeeded with the key (43.1%)
  against 241 (30.1%) with heads trained on the robot's own 1,025 labelled states, better in all 4 target-seeds. At 50
  trajectories the key was still ahead overall (456 against 418 of 800), in 3 of 4 target-seeds.
- **With more play, own labels won.** From 100 trajectories on, own-label heads did better (at 1,000 trajectories 92.4%
  against 65.5%), mostly on F6: its keyed success stayed between 49.0% and 57.0% while its own-label success rose to 93.0%
  and 92.0%.
- Every key passed the read-back gate (24 of 24 target-seed-budgets) and keyed value R² was 0.94 to 0.97 throughout, so a
  good value fit did not guarantee good control on F6.
- **Pre-registered verdict: no tested budget qualified.** The rule required, at a budget and every larger one, on both
  targets and both seeds: gate passed, keyed value R² ≥ 0.80, keyed success ≥ 50% and at most 10 points below own labels.

![Practice budget: key vs own labels](lanes/t3_budget/runs/20261205-133932/budget_curve.png)

### 4.12 Borrowing a whole world model, body included (lane t5_body, exploratory)

The key moves only the world part of the latent; each robot's body part (its joints) has always stayed its own. A sixth
lane, added after the main results and therefore exploratory, asked whether the body part can be keyed too, so that a
robot can plan with another robot's whole world model. The recipient encodes its own observation; a world key (fitted on
the calibration poses, as before) and a body key (orthogonal Procrustes plus scale on the body latents of 512 matched joint
configurations) map it into the donor's frame; the donor's latent dynamics and the donor's heads do the planning. Zero
task labels. Seeds 50 and 51, plan and bars written before any run (`lanes/t5_body/PREREG.md`); 100 task episodes per
recipient-seed, the same episodes in every condition. Full write-up: `lanes/t5_body/RESULTS.md`.

- **Same body, other sensor (2-D): the whole world model transfers.** The fleet's D5 arm with each of the three sensors
  (6 ordered pairs, 2 seeds). Steering with the donor's whole world model succeeded in 59.4% of episodes, against 34.3%
  when the body key was replaced by a random rotation, 1.4% with both keys random and 35.7% for the straight line. It
  beat all three in 12 of 12 pair-seeds and came within 10 points of the main method (own dynamics, donor heads: 62.8%)
  in 10 of 12. Through the keys, the donor's dynamics predicted the recipient's end effector 5 steps ahead with a mean
  error of 0.074 workspace units, against 0.737 with random keys and 0.186 for predicting no motion (its own model: 0.045).
- **Similar but different arms (2-D).** B3 and E3 (both 3 links; different link lengths, base, gain and sensor; 2
  ordered pairs, 2 seeds): 49.5% against 34.5% for the straight line, beating both random-key conditions and the
  straight line in 4 of 4 pair-seeds. Body read-back R² was 0.91 to 0.96.
- **SO-101 (3-D, seed 50 only).** Heads borrowed from a body-matched SO-101 twin with a Cartesian sensor succeeded in
  66.0% of episodes, against 60.0% for heads from the UR5e + Panda ring (one seed, 100 episodes; own labels 80.0%,
  straight line 49.0%). Its borrowed whole world model only matched the straight line (49.0%).
- **Where it did not transfer.** The pre-set body read-back bar (R² ≥ 0.9) was missed for the same-body D5 pairs (0.81 to 0.86,
  against −0.77 or lower for both controls). Between two different real 6-joint arms (UR5e and xArm6, 3-D, seed 50) the
  body key did not hold (read-back R² 0.17 and 0.18) and the borrowed world model failed (1% and 2% success). Both
  deviations were decided before any result existed, because the laptop was overloaded: 3-D used seed 50 only, and 2-D
  used 100 episodes per recipient-seed instead of 200.

![Body transfer: steering with another robot's whole world model](lanes/t5_body/figures/body_control.png)

### 4.13 Keyed reward shaping for reinforcement learning (lane t2_rl)

A fifth lane asked whether the fleet's keyed knowledge speeds up reinforcement learning on a new arm. PPO trained each
target for 131,072 environment steps per variant: no shaping (scratch), reward shaped by the cost head borrowed from A2
through the key, shaped through a random-rotation key, and shaped by a head trained on the target's own labels. Arms D5
and B3, seeds 21 to 23, 128 held-out episodes per variant and seed; every key passed the read-back gate (read-back 0.027
to 0.066). The D5 comparison was pre-registered (`lanes/t2_rl/PREREG.md`) but finished after the 15:45 results freeze;
B3 is an exploratory extension. Full write-up: `lanes/t2_rl/RESULTS.md`, `lanes/t2_rl/analysis/fleet.md`.

- **D5 (pre-registered): keyed shaping met the criterion, but success stayed low and plate contacts rose.** Keyed shaping
  gave more safe reaches than scratch on all 3 seeds (the two-of-three criterion): 14 of 384 (3.6%) against 2 (0.5%) for
  scratch; random key 3, own labels 16. Keyed policies touched the plate in 94 episodes against 24 for scratch.
- **B3 (exploratory extension): no advantage.** Keyed 3 of 384, random key 3, scratch 2, own labels 6; plate
  contacts 78 keyed against 28 for scratch.
- No variant came near 80% safe success at this budget, so time-to-80% and compute savings were not measured. The F6
  extension was still running at submission.

## 5. What is simulated, mocked or limited

- Everything runs in a simple simulator: 2-D planar arms, kinematic joint-velocity control, contact checked
  for the end effector only. No physics engine and no real hardware. §4.8 uses the published kinematic chains of three
  real arms in three dimensions, but still kinematics only, with our own task, sensors and base placement (`lanes/t1_3d/RESULTS.md`).
- The library robots' value and clearance heads are trained on exact geometric labels from the simulator
  (shortest path around the hot plate). In a real fleet these labels would come from RL, human labels or
  failures. This prototype tests what happens after a robot has them.
- "Heat-map" sensors are a 6×6 radial-basis code standing in for a coarse camera. They are not images.
- The calibration routine assumes every robot can reach the listed poses with its own IK and can observe the
  goal and plate positions there. In this simulator, sensors report world positions directly.
- Six robots and two seeds per recipe. Sign-test p-values treat robot pairs within a seed as independent,
  but they share models. The bootstrap resamples episodes within each robot-seed, not robots.
- A third head (success detector) is trained and scored in the head tables (`success_auc`) but is not used by
  the planner and is not part of any hypothesis. It is not discussed here.
- Sections 4.3 to 4.13 (except the 3-D lane's H1 and H2, the pixel lane's alignment target, the practice-budget lane's
  verdict and the RL lane's D5 comparison) are exploratory and descriptive. The recipe ablation was listed in the
  original plan as exploratory; its fresh-seed design, the never-seen-robot sweep and the head-start race were added
  after the confirmatory results were known, to answer headline questions (cost, labels, unseen bodies). Each was written
  down before it ran (`PREREGISTRATION.md`, addenda C to E).
- The experiments ran on the main laptop (confirmatory runs, race, demo), Antioch cloud machines (ablation and sweep on
  one CPU session with a newer Python and torch and pandas installed there; the pixel lane on another host with a GPU), the 3-D lane's Windows
  laptop and the practice-budget lane's own CPU machine. Each run's
  `config.json` records its environment. Wall-clock times come from shared machines with other jobs running and are rough.
- The head-start race scores heads on held-out play states, not on control. Its label equivalent holds for this
  simulator's exact labels; noisier real labels could move it either way.

## 6. Provenance

Every number in this report is checked by `evidence/claims_*.py` against a saved output of the code that produced
it (`cd evidence && python3 build.py ../REPORT.md --html`); the evidence page (`evidence/index.html`, open it in a
browser) shows each claim with the value highlighted in its file. The finding → code → run → raw-output table is `PROVENANCE.md`. Pipeline problems and their
effect on results are in `ERRATA.md`; audits are in `AUDIT.md`.

## AI tools used

Claude Code (Claude Opus 5.5) did the research, code, experiments, analysis and this write-up. Codex
(OpenAI) did a read-only code review (`codex_work/REVIEW.md`), the slide deck and the video shot list, in
`codex_work/`.
