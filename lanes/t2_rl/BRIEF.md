# Lane t2_rl — does the key make the next robot's RL training cheaper and faster?

You are a coding agent on a 5-person hackathon team. Read `AGENTS.md`, `HANDOFF.md` and `lanes/README.md`
first. Work only in `lanes/t2_rl/` on branch `lane/t2_rl`. Seeds 20–29 (pilot: 20). Deadline for results: 15:45 AEDT.

## Why this lane matters
The project's promise is a *head start*: the next robot trains faster and cheaper. The core lane shows
zero-shot planning; this lane measures the training speed-up directly with reinforcement learning.

## What to build (in `lanes/t2_rl/`)
- A vectorised RL setup on the existing 2-D fleet (`robokey.env`), task = `task_episodes` reach-without-touching-the-plate.
  Policy input: the robot's observation (or its world-model latent; pick one and keep it fixed). Reward:
  +1 success, −1 plate contact (both terminal), small per-step cost; define it once in `PREREG.md`.
- Algorithm: PPO (or SAC) in torch, written in the lane or from a small dependency added to your own requirements.
  Tune hyper-parameters for the SCRATCH baseline on the pilot seed, then freeze them for every variant.
- Variants, same seeds and budget:
  1. scratch;
  2. **keyed shaping**: potential-based shaping F = γΦ(s′) − Φ(s) with Φ = −V_keyed(s), where V_keyed is the
     library's value head reached through the new robot's Procrustes key (`KeyRing` or as in `experiments/main.py`).
     Potential-based shaping leaves the optimal policy unchanged (Ng, Harada & Russell 1999);
  3. control: the same shaping through a **random-rotation** key;
  4. upper bound: shaping with the new robot's own value head trained on all its labels.
- Library + new-robot world models: train them yourself with the recipe
  `build_robot(name, seed, split=True, zw=8, balanced=True, calib_white=True, streams=2)` on your seeds
  (MAIN's model cache is not in git). Use targets whose key passes the read-back gate.

## Rungs
- **Floor (bank by ~14:00):** one new robot (e.g. D5 with library A2, B3, F6), 3 seeds: learning curves
  (success vs environment steps) for scratch vs keyed shaping vs random-key control.
  Bar: environment steps to reach 80% success (or success at a fixed budget, pre-registered) better for keyed than scratch on ≥ 2 of 3 seeds.
- **Target:** ≥ 3 new robots including different joint counts (2, 3, 5 or 6 links); report the median speed-up and its spread.
- **Stretch:** initialise the critic from the keyed value; report wall-clock / GPU-minutes saved.

## Output
`lanes/t2_rl/runs/<run-id>/` via `robokey/runlog.py` with per-evaluation rows (seed, variant, env_steps,
success, hazard_rate); `PREREG.md` before confirmatory seeds; `RESULTS.md`; one learning-curve PNG; `STATUS.md`. PR by 15:45.

## Compute
RL benefits from a GPU and many parallel envs: consider Antioch (`infra/antioch/README.md`); the laptop works for the floor.
