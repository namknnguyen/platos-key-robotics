## Setup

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
