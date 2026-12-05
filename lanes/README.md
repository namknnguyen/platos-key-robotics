# Lanes — a portfolio, so at least one novel, well-tested result lands

Each lane has three rungs. **Bank the floor first** (commit + push + RESULTS.md entry), then climb.
Floors are chosen to be nearly certain *and* still new; two of them are pure measurements on the existing
pipeline, so they produce a verdict either way. The two most important claims each have two independent
attacks ("the next robot trains cheaper": t2 + t3; "it works beyond the toy": t1 + t4).

| Lane | Owner | Risk | Floor | Target | Stretch | Seeds |
|---|---|---|---|---|---|---|
| `main` | lead + main Claude session | low | core result on fresh seeds (swap test, read-back gate, zero-shot control) | camera-robot fix (per-stream encoders) on fresh seeds | key without paired calibration (distribution matching) | 1–9 |
| `t1_3d` | teammate 1 | medium | swap test across 3 real arm kinematic models in 3-D | zero-shot control above both controls | 5 arms + keyring | 10–19 |
| `t2_rl` | teammate 2 | low | RL learning curves on one new robot: scratch vs keyed-value reward shaping, 3 seeds | 3+ robots incl. a different joint count | critic init + compute saved | 20–29 |
| `t3_budget` | teammate 3 | medium | keyed zero-shot success vs the new robot's play-data budget | ring-warm-started world model needs less play data than scratch | pushable puck: object dynamics transfer through the key | 30–39 |
| `t4_pixels` | teammate 4 | high | does the read-back gate predict success/failure for image-based robots? | image world models from different cameras align by one rotation | zero-shot control from pixels | 40–49 |

Gates: 13:15 check-in, **14:00 go/no-go**, 15:45 results freeze (see `HANDOFF.md`).

## The core API you build on (read-only; copy into your lane to modify)

```python
from robokey.env import Robot, ZOO, ZOO_SPEC, make_robot, play_data, calibration_set, anchor_obs, task_episodes, labels, geodesic
from robokey.pipeline import build_robot, flat_states, anchors, train_head, head_np, r2
from robokey.key import procrustes, fit_key, gpa, key_residual          # fit_key(kind in procrustes|ridge|mlp|random_rot|shuffled, Zdonor, Zrecipient)
from robokey.control import KeyedHeads, run_mpc, run_straight
from robokey.keyring import KeyRing                                     # export -> build -> fit_new -> heads_for
from robokey.runlog import new_run, log_event, save_table, save_json
```

- **Fleet** (`env.ZOO_SPEC`): A2, B3, C4, D5, E3, F6 — planar arms, 2–6 links, different bases/gains, sensors
  `cart` (A2, D5), `polar` (B3, F6), `heat` (C4, E3; a 6×6 radial-basis code standing in for a camera).
  Observation = [sin q, cos q, EE in base frame, goal sensor, hazard sensor]; action = joint velocities.
- **Task**: reach the goal (within 0.06) without the end effector touching the hot plate (radius 0.15); ~60% of
  episodes put the plate on the straight line. `task_episodes(n, seed)`.
- **Key-ready world model** (the recipe): `build_robot(name, seed, split=True, zw=8, balanced=True, calib_white=True, streams=2)`
  trains on reward-free play data; the first `zw=8` latent dims are the *world* latent that gets keyed.
- **Calibration anchors**: `calibration_set(n, seed)` = task-space poses every robot visits with its own IK;
  `anchors(R, calib, seed, world_only=True)` → world latents. Key-fit set seed 333, held-out set seed 444,
  training-whitening set seed 777 (keep these).
- **Key**: `procrustes(Z_new, Z_lib)` → callable mapping new-robot world latents into the library frame.
- **Heads**: `train_head(Z, y)`; labels from `flat_states(data)` → `v` (shortest-path cost-to-go around the plate),
  `clr` (plate clearance), `succ`, `world` (goal, hazard, EE positions).
- **Control**: `run_mpc(robot, model, KeyedHeads(v_head, c_head, key, zw=8), episodes, rng, lam=10.0, margin=0.08)`
  plans in the robot's own world model with (possibly keyed) heads.
- `experiments/main.py` is the reference for how everything fits together (read it before writing your own).

## Files every lane keeps
`BRIEF.md` (given) · `PREREG.md` (fill before confirmatory) · `RESULTS.md` (claims → files) · `STATUS.md` · `QUESTIONS.md` · `runs/`
