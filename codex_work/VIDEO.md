# Plato’s Key for Robots · recording script

## Shot list

| Playback time | Screen | Narration cue (full take below) |
|---|---|---|
| 0:00–0:21 | Slide 5. Point first at a short arm, then at a heat-sensor arm. | “Imagine replacing the arm…” |
| 0:21–0:43 | Slides 3 and 4. Follow the key into the planner. | “The question came from language models…” |
| 0:43–1:09 | Slide 6, then an operator-recorded terminal close-up of calibration and fit time. Cut the training wait. | “Here’s what the new arm actually has to do…” |
| 1:09–1:34 | Terminal gate line, then diagnostic simulation. Keep the decision visible. | “Before the planner uses those predictions…” |
| 1:34–2:00 | Slide 8 and slide 9. Match recipe, condition and population to the spoken claims. | “We tested two different questions…” |
| 2:00–2:27 | Slide 10, then slide 11. Point to the own-label curve and refused targets. | “A robotics team can also ask…” |
| 2:27–2:55 | Slide 15, then slide 1. Hold the closing frame. | “There’s a clear limit…” |

## Word-for-word narration

**0:00** Imagine replacing the arm on a workbench. The new arm bends in different places, and its sensor describes the goal differently. But the hot plate is exactly where you left it. Why pay again to teach the new arm what the fleet already knows about getting around that plate?

**0:21** The question came from language models. Hazy Research aligned the internal coordinates of different models, then tested whether a fact could travel between them. We tried the same idea with robots. The thing we want to carry across is a prediction the planner can use when it chooses the next move.

**0:43** Here’s what the new arm actually has to do. It learns how its own joints move from random play. Then it visits the same calibration scenes the library arms visited. Each body reaches those poses in its own way. We pair the resulting internal readings and fit a rotation and scale. The time on this line measures just that fit. Play and training happened earlier.

**1:09** Before the planner uses those predictions, we ask the arm to read the scene back. Where does it think the goal is? Where is the plate? Where is its own tip? Watch the decision in the terminal. If the gate refuses the arm, the movements that follow are a diagnostic replay in simulation. A refusal is a result worth showing.

**1:34** We tested two different questions. Can another model read the scene through the key? And can the arm actually reach the goal without a collision? For the revised recipe, keyed control succeeded in a fraction {{v2.H2_control.ci_keyring_procrustes.mean}} of {{v2.H2_control.ci_keyring_procrustes.n}} trials on arms that passed the gate. Look at the random-key and own-label comparisons on the same slide.

**2:00** A robotics team can also ask what that head would cost to replace. We train a fresh value head with increasing amounts of labelled experience and look for the first tested budget that matches the borrowed head. We keep the rejected arms visible. In the original recipe, one library even fell back to all its donors when every donor failed the membership test.

**2:27** There’s a clear limit to what you’ve seen. These are simulated arms. The simulator supplies the library’s distance and clearance labels. A real deployment would need calibrated sensors and collision checks for the whole body. What this experiment lets us test today is narrower and concrete. When a new arm arrives, can it borrow a useful prediction before anyone labels a task for it?

**Binding at recording time.** Look up each exact key in the latest `codex_work/slides/numbers.json`. Read the success fraction as a percentage and the matched trial count as an integer. If either is pending, replace the two final sentences at 1:34 with “The revised recipe’s control analysis is still pending. The dashboard distinguishes raw runs from the final comparisons, so we can show exactly which questions have evidence today.” Keep pending language even if a single demonstration reaches the goal.

## Recording and stage backup

- Turn on Do Not Disturb, close other apps, hide private terminal history and set terminal text to at least 20 pt. Open the offline deck and stage the slides in order.
- Presenter, when the experiment owner releases the laptop, run the demo once to warm its caches. Use `nice -n 19 python3 demo/bring_up_new_robot.py --links 0.55,0.5,0.45,0.3 --modality heat`. Check the measured gate decision before choosing footage.
- In QuickTime Player choose File → New Screen Recording. Select the presentation area and microphone. Record a short sound check. Cut training waits and preserve the result labels.
- Backup on stage: switch to slide 11 and say “Here is the saved read-back decision for each robot we tested, including the arms we refused.” If using `demo/out/20261205-121517/episode_0.gif`, keep this caption on screen: “Smoke test (development seed, shortened training) — not a result.”
- Trim to the shot-list limit. Upload to YouTube as **Unlisted**. Play the link in a private window, verify sound and legible labels, and confirm the full ending plays.

## Judge Q&A

**Isn’t this just a 2-D toy?** Yes, these experiments use simulated planar arms and kinematic control. They test whether task predictions survive a change of body and sensor under known geometry. (`README.md`, Honest scope)

**Where do the library’s value labels come from?** The simulator computes shortest-path cost around an inflated disc and physical clearance to the plate. The new target borrows heads trained on that privileged donor data. (`robokey/env.py`, geodesic and labels)

**Why a rotation instead of a learned adapter?** A rotation plus scale has a closed-form fit, so we can test a specific geometric hypothesis without gradient training on the target pairs. Ridge and MLP adapters are explicit comparisons at the same target-anchor budgets, with the anchor-curve scale caveat recorded in the audit. (`experiments/main.py`, anchor sweep; `codex_work/REVIEW.md`)

**Does it work with cameras?** The core heat sensor encodes marker coordinates on a radial-basis grid. Claims about images require separate evidence from the pixel lane. (`robokey/env.py`, Robot._ext; `lanes/t4_pixels/RESULTS.md`)

**What if a new robot cannot run paired calibration?** The exploratory stretch matches independent scene distributions. A low matching cost can still confuse the goal with the hazard, so we evaluate decoded identity on held-out scenes. (`PREREGISTRATION.md`, Addendum B; `experiments/stretch_unpaired.py`)

**How does this differ from policy or perception stitching?** The project’s source digest describes stitching work that aligns modules through anchors or matched representations. Here the transferred objects are value and clearance heads that score plans generated with the new body’s own dynamics. (`sources/SOURCES.md`; `robokey/control.py`)

**What breaks on real hardware?** Commanded and achieved calibration poses can diverge, and an elbow can collide while the tip stays clear. The simulator scores tip position at discrete steps, so its read-back gate cannot certify hardware safety. (`robokey/env.py`, anchor_obs; `robokey/control.py`, run_mpc)

**How much compute does it save?** The demo times key fitting separately from calibration and world-model training. The label-equivalent comparison measures a target annotation budget, and an end-to-end compute savings claim would require a matched training-cost comparison. (`robokey/keyring.py`, fit_new; `experiments/analyze.py`, label_equivalent)

