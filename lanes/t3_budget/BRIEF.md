# Lane t3_budget — how little does the next robot need, and can the world model itself transfer?

You are a coding agent on a 5-person hackathon team. Read `AGENTS.md`, `HANDOFF.md` and `lanes/README.md`
first. Work only in `lanes/t3_budget/` on branch `lane/t3_budget`. Seeds 30–39 (pilot: 30). Deadline for results: 15:45 AEDT.

## Why this lane matters
In the core pipeline the new robot still trains its own world model from 40,000 play transitions before it
is keyed. Two questions: how much of that is actually needed, and can the fleet's world model (not just its
value/safety heads) be reused, so the next robot trains even less?

## Rungs
- **Floor (bank by ~14:00) — the budget curve, a pure measurement on the existing pipeline.**
  Fixed library (train it on your seeds with `build_robot(..., split=True, zw=8, balanced=True, calib_white=True, streams=2)`).
  New robot's play budget `n_traj` ∈ {25, 50, 100, 250, 500, 1000} trajectories × 40 steps (and optionally
  training steps ∈ {500, 1000, 3000}). For each budget: calibration read-back error, keyed value-head R², and
  zero-shot MPC success (200 episodes), vs the same robot's own-label heads. Seeds 31–32, ≥ 2 targets that pass
  the gate. Output: "minimum play needed for the key to work" with the rule that defines "works" written in PREREG.md first.
- **Target — ring-warm-started world model.** While the new robot trains its world model, add a loss that pulls
  its calibration-anchor world latents onto the ring's consensus anchors (`robokey.key.gpa` over the library;
  `calibration_set(…, seed=333)`). This trains the new robot directly in the shared frame. Compare against
  scratch training + post-hoc key at the small budgets. Bar: better keyed value R² / MPC success at ≤ 250 trajectories.
- **Stretch — transfer the world dynamics.** Copy `robokey/env.py` into the lane and add a pushable puck
  (circle contact with the end effector, sliding with friction). Train the library's world models with the puck,
  key a new robot, and test whether the library's latent dynamics predict the puck's motion from the new robot's
  keyed latents better than a new-robot model trained on the same small data. Then a push-to-goal task.

## Output
`lanes/t3_budget/runs/<run-id>/` via `robokey/runlog.py` with per-row CSVs (seed, target, budget, metric);
`PREREG.md` first; `RESULTS.md`; one PNG of the budget curve; `STATUS.md`. PR by 15:45.

## Compute
Many small world-model trainings: run several processes in parallel; Antioch helps (`infra/antioch/README.md`).
