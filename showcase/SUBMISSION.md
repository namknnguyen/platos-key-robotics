# Submission kit (Alloy Robotics | OpenAI Physical AI Hackathon, 5 Dec 2026)

Hard cutoff **18:30** at tally.so/r/VpJGLa (every builder fills the form; one person submits video, repo and slides).
Video round (decides the top 10): **Fun, Problem worth solving, Degree of difficulty**. Live finals add **Live demo**;
each criterion /10, equal weight. All numbers below are copied from `REPORT.md` (all in simulation).

## Form answers (for the person submitting)

- **What you built, in one sentence:** Plato's Key for robots: one closed-form rotation, fitted on a short calibration
  routine, lets a brand-new robot body reuse its fleet's learned value and safety knowledge with zero task labels.
- **Repo link:** the GitHub repo (currently private: make it public or share it before submitting; see "Before going
  public" below).
- **3-minute video:** unlisted YouTube: `FINAL/platos_key_film.mp4` (2:53, no voice-over; kinetic text, animated arms,
  real latent data and simulation clips, original synthesized music). Thumbnail and description: `FINAL/README.md`.
- **Slides (backup):** must be a live Google Slides / Canva / Pitch / Figma link. Import `showcase/video/slides/` PNGs
  (one per slide) or `showcase/deck.pptx` into Google Slides.
- **AI tools:** listed in `README.md` (Claude Code, Codex).

## How we score against the rubric

| Criterion | What earns the 8 ("anchor") | Our evidence |
|---|---|---|
| **Problem worth solving** | "A gap only their outside field could see; insiders say 'huh, true'" | The brief says every robot has different joints, sensors, compute and physics. So everything a robot learns (where the goal is worth going, where the hazard is) is locked to its body, and every new robot relearns it through its own failures. Our idea comes from LLM interpretability (Plato's Key, Hazy Research, 25 Nov 2026: two language models store a fact so similarly that one rotation maps one onto the other). We show robot world models behave the same way. It answers two of the organisers' questions: "What breaks at robot 100 that did not break at robot 1?" and "How does every run make the next run better?" |
| **Degree of difficulty** | "You wouldn't have believed it could be done in a day" | Built from scratch today: world-model pipeline, closed-form key, KeyRing, label-free read-back gate, latent MPC. Pre-registered hypotheses tested on fresh seeds; 60 of 60 pair-seeds; 20 never-seen robot designs trained and evaluated on Antioch; real UR5e / Franka Panda / SO-101 kinematics in 3-D; five research lanes (3-D arms, pixels, practice budget, RL, body transfer: a robot steering with another robot's whole world model, 59.4% vs 35.7%, 12 of 12 pair-seeds); 121 automated checks tie all 866 numbers in the report to saved runs. |
| **Fun** | "The room laughs or gasps, and judges ask to try it themselves" | A judge designs a robot (links, base, sensor) and watches it get keyed in and steer around the hot plate, side by side with the same robot on a random rotation driving into it. |
| **Live demo** | "Live, first try, end to end" | `demo/bring_up_new_robot.py` runs the whole loop live on a laptop: random play, world-model training, calibration, key fit, gate, 50 to 100 zero-label episodes, side-by-side animation. With the fleet's KeyRing cached, a full bring-up took 145 s before rendering while another job shared the laptop (sweep robot 05 re-run, `showcase/videos/sweep_demo_runs/152433/summary.json`). Stop other jobs before pitching. |

**Best Use of Antioch** ("training or evaluating policies in Antioch"; "full sense-think-act loop in sim"): the 20-robot
sweep trained 20 new world models and evaluated each robot's closed-loop planner (its own sensors → latent MPC with the
fleet's keyed heads → joint commands) on Antioch, 8 robots at a time; the recipe ablation and the pixel lane (GPU) also
ran there. Our simulator is our own kinematic arm world, run on Antioch compute (not Isaac Sim).

**Best Use of Alloy:** not used yet. Option if time allows: sign up and upload the sweep's per-robot run tables
(`runs/20261205-034851/csv/`) to compare runs in Alloy.

## 3-minute video (video round: Fun, Problem, Difficulty)

`FINAL/platos_key_film.mp4` tells the story in on-screen text, with no voice: the problem (every robot's knowledge is
locked inside its body), the outside-field insight (Plato's Key from language-model interpretability, shown with real
latents of two fleet robots), the live-demo robot (67% vs 0%), the fleet results (67.1% vs 35.5%, hazard 12.5% vs
62.1%, 60/60), 20 never-seen robots on Antioch (all 19 cleared by the gate beat both baselines), Franka Panda in 3-D
(69.3% vs its own labelled 61.5%), bodies transfer too (59.4% vs 35.7%, 12 of 12 pair-seeds, exploratory), labels and
practice saved, and what was built today. Scene-by-scene list with
sources: `FINAL/README.md`. The earlier narrated draft used a synthetic voice and was removed.

## Live pitch run-of-show (3 min + 2 min Q&A)

- **Before going on:** laptop idle (stop other jobs), the KeyRing cache present (`runs/_cache_main/keyring_A2B3C4D5E3F6_s3_streams2.pt`),
  `showcase/deck.html` open, a terminal ready.
- **0:00** Ask a judge for a robot: number of links and lengths, base corner, sensor (cart / polar / heat). Start the run
  (fast profile, about a minute or two on an idle laptop):
  ```bash
  python3 demo/bring_up_new_robot.py --links 0.7,0.6,0.5 --base=0.7,-0.6 --theta 2.43 --modality polar --steps 1500 --episodes 50 --gif_episodes 2
  ```
  Use `--base=x,y` (with the `=`) when x is negative. Point the base toward the centre: theta ≈ atan2(−y, −x).
- **0:15–1:45** Talk through slides 2–6 while it trains (problem, insight, 60/60, hero chart, fails less).
- **1:45–2:30** Switch to the terminal: read out the gate verdict and the three success rates; open the GIF from the
  printed `demo/out/<time>/` folder (`open demo/out/<time>/episode_0.gif`).
- **2:30–3:00** Slides 8–11 (never-seen robots, Panda, built today, close).
- **Backup:** if the run is slow, show `showcase/videos/new_robot_heatmap_keyed_vs_random.mp4`.

## Before going public
- Some raw run files contain the laptop's username or hostname (`runs/*/config.json`, `runs/*.log`,
  `demo/final/console.txt`, `demo/logs/final_heat_console.txt`). Raw outputs were not edited; decide whether to
  scrub them before making the repo public.
- No secrets in git (checked by `AGENTS.md` rules: no API keys, tokens, `.env` or `antioch.yaml` with a project id).
