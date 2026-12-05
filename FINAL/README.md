# Final submission: Plato's Key for robots

Alloy Robotics × OpenAI Physical AI Hackathon, 5 December 2026. Everything here was built today. All results are in
simulation, and every number on screen or in text is copied from the audited report [`REPORT.md`](../REPORT.md).

**In one sentence:** Plato's Key for robots: one closed-form rotation, fitted on a short calibration routine, lets a
brand-new robot body reuse its fleet's learned value and safety knowledge with zero task labels.

## What to submit

| Form field / round | File | Notes |
|---|---|---|
| 3-minute video (video round) | [`platos_key_film.mp4`](platos_key_film.mp4) | 2:45, 1080p. No voice-over: kinetic text, animated arms, real latent data, real simulation clips, and an original background track synthesized in code ([`make_music.py`](../showcase/film/make_music.py), no samples, no licence needed). Upload as an unlisted YouTube video. |
| YouTube thumbnail | [`thumbnail.jpg`](thumbnail.jpg) | Title frame. |
| YouTube description | below | |
| One-sentence description | above | |
| Slides (optional, must be a live link) | [`../showcase/deck.pptx`](../showcase/deck.pptx) | Import into Google Slides (File → Import slides) and share the link. HTML version: [`../showcase/deck.html`](../showcase/deck.html). |
| Repo link | the GitHub repo | Currently private: make it public or share it before 18:30. See "Before going public" in [`../showcase/SUBMISSION.md`](../showcase/SUBMISSION.md). |
| AI tools used | [`../README.md`](../README.md) | Claude Code and Codex, listed with what each did. |

Live finals: the judge-picks-a-robot live demo, its command and the 3-minute run-of-show are in
[`../showcase/PITCH.md`](../showcase/PITCH.md). Backup clip if the laptop is slow:
[`../showcase/videos/new_robot_heatmap_keyed_vs_random.mp4`](../showcase/videos/new_robot_heatmap_keyed_vs_random.mp4).

## The film, scene by scene

| Time | Scene | What is on screen (source) |
|---|---|---|
| 0:00 | Title | "Plato's Key for robots. Every robot you train leaves a key behind." Rotating cloud: real world-model latents of fleet robot C4 on 512 calibration poses. |
| 0:09 | The problem | The six fleet arms (`robokey/env.py`), each locked to its own body. The brief's question: "What breaks at robot 100 that did not break at robot 1?" |
| 0:26 | The insight | From language-model interpretability (Plato's Key, Hazy Research): robot A2's latents (Cartesian sensor) fly through one closed-form rotation onto robot C4's (heat-map sensor). Real latents from the cached v2 models (`showcase/film/latents.py`), labelled as an illustration. |
| 0:45 | A robot that never existed | The live-demo robot (4 joints, heat-map sensor, zero task labels): key 67% vs random rotation 0% (§4.6; clip: first three plate-in-the-way episodes). |
| 1:06 | Six arms, zero labels | Animated bars: 67.1% vs 35.5% vs 1.3% success; hazard touches 12.5% vs 62.1%; 60/60 pre-registered tests (§4.1, §4.2). |
| 1:25 | 20 robots nobody had built | The 20 random sweep designs drawn from their specs (`analysis/sweep/robots.csv`); the gate refuses robot 02; all 19 others beat both baselines, 68.1% vs 35.9% (§4.9, Antioch). |
| 1:44 | Real arm kinematics in 3-D | Franka Panda replay (example episode, seed 11): 69.3% with the fleet's knowledge vs 61.5% with its own labelled model (§4.8). |
| 2:00 | Fewer labels, less practice | Label curve 0.32 → 0.98 vs the key's 0.96 with zero labels (§4.3); 25 play trajectories: 43.1% vs 30.1% (§4.11). |
| 2:18 | Built today | 60/60, 12/12, 20 robots on Antioch, about a millisecond per key, 112 checks for 773 numbers, three research lanes. |
| 2:33 | Close | "Every robot you train leaves a key behind." |

Rebuild: `python3 showcase/film/make_music.py 175 && python3 showcase/film/make_film.py` (needs ffmpeg and the cached
models for `latents.py`; the film script reads `showcase/film/latents_A2_C4.npz`). Text numbers are checked against
`REPORT.md` by `python3 showcase/check_numbers.py`.

## YouTube description (paste)

> Plato's Key for robots. Every robot has different joints, sensors and physics, so what one robot learns is locked
> inside its body. Borrowing an idea from language-model interpretability, we show that world models trained on
> different robot bodies learn the same world up to one rotation. One closed-form rotation, fitted on a short
> calibration routine, lets a brand-new robot use its fleet's value and safety knowledge with zero task labels.
> All results in simulation. Built in one day at the Alloy Robotics × OpenAI Physical AI Hackathon (5 Dec 2026).
> Music: original, synthesized in code. No AI voice.

## The research lanes, and where each result lives

| Lane | State | Where |
|---|---|---|
| Main (2-D fleet, KeyRing, gate, sweep on Antioch) | done | `REPORT.md` §4.1–§4.7, §4.9 |
| t1_3d (UR5e, Panda, SO-101 kinematics) | done, merged | `REPORT.md` §4.8; `lanes/t1_3d/` |
| t3_budget (practice budget) | done, merged | `REPORT.md` §4.11; `lanes/t3_budget/` |
| t4_pixels (image observations) | done, merged | `REPORT.md` §4.10; `lanes/t4_pixels/` |
| t2_rl (keyed reward shaping for PPO) | finished after the results freeze; extension still running | branch `t2_rl`, `lanes/t2_rl/RESULTS.md` there: met its pre-registered criterion (more safe reaches than scratch on all three seeds), but success stayed low and plate contacts rose. Not in `REPORT.md` or the film. |
| t5_body (more bodies, exploratory) | still running | not included |

`REPORT.md` keeps every result, including what did not work; the film, deck and headline sheet show only results that
held up, each with its section number.
