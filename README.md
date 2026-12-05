# Plato's Key for Robots — `robokey`

**Every robot you train leaves a key behind. The next robot unlocks it with one rotation.**

When a robotics team gets new hardware (more joints, different link lengths, a different camera), it
usually throws away what the old robot learned and pays again for the expensive parts: reward and
value models, safety knowledge learned from failures, success detectors. Only the *body* changed; the
*world* did not.

[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Hazy Research, 25 Nov 2026)
showed that one LLM can use another LLM's internal representation of a fact after a single closed-form
rotation. `robokey` asks the robotics version: **do world models trained independently on different robot
bodies and sensors learn the same world, up to a rotation? And can a new robot reuse the fleet's
knowledge through that rotation, with zero task labels?**

`robokey` is a pipeline stage that sits after training:

```
  every trained robot ──export──► KeyRing ◄──fit_new── new robot (own play data only)
     (world model + labelled              │  closed-form rotation (ms)
      experience)                         │  read-back gate (deploy / don't)
                                          ▼
                       plug-in value + hazard heads for the new robot's planner
```

## What is new here

1. **Cross-embodiment keys for world models.** Different bodies (2–6 joints), different action spaces,
   different sensors (Cartesian, polar, camera-like heat-map) and different mounting frames. The key is the
   Plato's-Key map: one orthogonal rotation + one scale, fitted in closed form, no gradient training.
2. **Calibration anchors.** Plato's Key pairs "facts both models know". A robot's equivalent is a
   *calibration routine*: a fixed list of task-space poses (end-effector position + where the goal and hot plate
   are) that every robot, past or future, visits with its own IK. No paired demonstrations, no teleop, no rewards.
3. **A key-ready world-model recipe** (found in the pilot, then confirmed on fresh seeds):
   - split the latent into a *world* part (keyed) and a *body* part (never transferred);
   - balance the reconstruction loss across sensor groups;
   - **calibration whitening**: whiten the world latent under the shared calibration distribution instead of
     each robot's own play distribution (robots explore different regions; whitening on different measures
     leaves a stretch that no rotation can undo);
   - (v2) **per-stream encoders**: a camera-like sensor otherwise warps the end-effector geometry nonlinearly.
4. **Calibration read-back gate.** Calibration poses are known by construction, so a new robot's keyed
   held-out calibration latents should read back the commanded positions. This label-free check decides
   whether to deploy the transferred knowledge and which fleet members join the ring.
5. **KeyRing** — generalised Procrustes over the whole fleet gives one universal frame; a new robot keys in once.

## Results

**Judges, start here: [`FINAL/`](FINAL/)**: the 3-minute film ([`FINAL/platos_key_film.mp4`](FINAL/platos_key_film.mp4), no voice-over, original music) and the index of everything to submit. Then [`showcase/`](showcase/): submission kit and rubric mapping ([`SUBMISSION.md`](showcase/SUBMISSION.md)), headline sheet ([`HEADLINES.md`](showcase/HEADLINES.md)), interactive plots and
videos ([`live.html`](showcase/live.html), open in a browser), pitch ([`PITCH.md`](showcase/PITCH.md)) and slide deck
([`deck.html`](showcase/deck.html)).

Headlines (all in simulation; every number is copied from [`REPORT.md`](REPORT.md), where each is checked against saved runs):
- **One rotation links different robot bodies.** It beat a random rotation and a shuffled-anchor key in 60 of 60
  pair-seeds across six arms with different joints and sensors (pre-registered), and in 12 of 12 on the real kinematic
  chains of UR5e, Franka Panda and SO-101.
- **Zero task labels, 67.1% success**, against 35.5% for a straight-line controller that knows the goal and 1.3% with a
  random rotation (pre-registered H2). **It fails less:** hazard touches 12.5% against 62.1%.
- **Robots that never existed:** of 20 random new arm designs the label-free gate cleared 19, and all 19 beat both
  baselines (68.1% vs 35.9%).
- **Real arm kinematics:** 62.0% on UR5e and 69.3% on Franka Panda with zero labels; on Panda the borrowed knowledge beat
  the Panda's own fully labelled heads (61.5%).
- **Labels and practice saved:** a from-scratch head needed 300 of the robot's own labels to match the key; after only 25
  practice runs the keyed robot succeeded in 43.1% of episodes against 30.1% with its own 1,025 labelled states.
- **Instant:** one closed-form rotation, fitted in a median 0.37 ms.
- **Bodies transfer too (exploratory):** with a second key for the body, a robot steered with another robot's whole
  world model, dynamics included: 59.4% against 35.7% for the straight line, better than every control in 12 of 12 pair-seeds.

The full report, [`REPORT.md`](REPORT.md), has every result (including what did not work), the method, the limits and
the provenance of each number; [`evidence/index.html`](evidence/index.html) (open in a browser) traces each claim to its
saved output.

## Run it

```bash
pip install numpy torch pandas scipy scikit-learn matplotlib
python3 experiments/main.py --seeds 3 --streams 2 --tag v2_seed3     # full experiment for one seed (CPU only; hours on a laptop)
python3 experiments/analyze.py v2 runs/<run-id-seed3> runs/<run-id-seed4>
python3 experiments/figures.py v2
python3 demo/bring_up_new_robot.py --links 0.55,0.5,0.45,0.3 --base -0.75,0.6 --modality heat   # live demo (first run also builds the KeyRing cache)
python3 experiments/headstart_race.py runs/_cache_main/<keyring>.pt   # head-start race on the cached v2 ring (§4.7)
python3 experiments/random_robot_sweep.py launch <ring.pt> 20 8 100   # 20 never-seen robots (§4.9; we ran it on Antioch)
python3 experiments/analyze_extra.py race|sweep|ablation runs/<run-id>
cd evidence && python3 build.py ../REPORT.md --html                   # re-check every number in REPORT.md, write evidence/index.html
python3 showcase/make_showcase.py && python3 showcase/check_numbers.py # headline figures + live.html; numbers cross-checked against REPORT.md
```

Layout: `robokey/` (env, world model, keys, keyring, MPC, render) · `experiments/` · `runs/<run-id>/` (raw
per-row CSVs, events, config) · `analysis/` · `figures/` · `PREREGISTRATION.md` · `findings.md` · `ERRATA.md`.

## Scope

- Everything is in a simple simulator: 2-D planar arms, kinematic joint-velocity control, end-effector-only
  hazard contact. No physics engine, no real hardware. Lane `t1_3d` uses the published kinematic chains of UR5e, Franka
  Panda and SO-101 (SO-101 scaled ×2), still kinematics only; lane `t4_pixels` uses synthetic 32×32 camera images.
- The library robots' value / clearance heads are trained on privileged geometric labels from the simulator
  (shortest path around the hot plate). In a real fleet these would come from RL, human labels or failures;
  the point here is what happens *after* a robot has them.
- "Heat-map" sensors are a 6×6 radial-basis population code standing in for a coarse camera, not images.
- The pre-registered recipe (v1) and the improved recipe (v2, chosen after the pilot and after some v1 log lines) are
  reported separately; exploratory results are labelled as such.

## AI tools used

- Claude Code (Claude Opus 5.5): research, code, experiments, analysis and write-up.
- Codex (OpenAI): read-only code review (`codex_work/REVIEW.md`), an explainer page, a draft slide deck and video shot list (`codex_work/`).
- The showcase deck, live plots and pitch in `showcase/` were written by Claude Code from the checked report.
