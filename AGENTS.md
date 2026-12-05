# Rules for every coding agent in this repo (Claude, Codex, anything else)

Project: "Plato's Key for robots". Robot world models trained separately on different bodies and
sensors are linked by one closed-form rotation (orthogonal Procrustes + scale), fitted on shared
calibration poses. That lets a NEW robot reuse the fleet's value and safety knowledge with zero task labels.
Hackathon: Alloy Robotics × OpenAI Physical AI Hackathon, Sat 5 Dec 2026, submissions close 18:30 AEDT (we submit 18:00).

Read in this order: this file → `HANDOFF.md` → `lanes/README.md` → your lane's `lanes/<lane>/BRIEF.md`.

## Team rules (5 people, 5 agents, working at the same time)

1. **Stay in your lane.** Write only inside `lanes/<your-lane>/` and your own run folders
   (`lanes/<your-lane>/runs/<run-id>/`). Everything else is read-only for you, especially
   `robokey/` (the core), `experiments/`, `runs/`, `analysis/`, `figures/`, `report/`, `evidence/`,
   `PREREGISTRATION.md`, `findings.md`, `ERRATA.md`, `README.md`. To change a core function, copy it into
   your lane folder and change the copy. Core changes go only through the MAIN lane.
2. **Git.** One agent per clone. Work on branch `lane/<your-lane>`. Commit often, push your branch, open a
   PR into `main`; MAIN merges. Never force-push, rebase `main`, or commit to `main` directly (MAIN excepted).
   To get core updates: `git fetch origin && git merge origin/main` into your branch.
3. **Seeds are allocated, never shared.** main 1–9 · t1_3d 10–19 · t2_rl 20–29 · t3_budget 30–39 · t4_pixels 40–49.
   Use seed 0 or your lane's first seed only for pilots.
4. **Every run is traceable.** Use `robokey/runlog.py`: `RUN = new_run("lanes/<lane>/runs", config={...})`,
   `log_event(...)`, `save_table(...)`. Put in the config: lane, seeds, machine, Python/torch versions,
   and `compute: laptop | antioch`. Save per-row CSVs (one row per episode / pair / trial), not only averages.
   A number that was only printed to a terminal does not count.
5. **Pilot vs confirmatory.** Pilots are for development and are labelled as such. Before a confirmatory run,
   write your success bar, metric, seeds and test into `lanes/<lane>/PREREG.md` and commit it. After seeing
   results, do not re-roll seeds or change the metric; any later change is labelled post hoc.
6. **Report claims with their source.** `lanes/<lane>/RESULTS.md`: each claim, the number, the CSV/JSON
   it comes from and the code that made it. Negative results are reported too.
7. **Bank the floor first.** Each lane has floor / target / stretch rungs. Commit + push the floor result
   before climbing.
8. **Honesty.** Anything toy, synthetic or mocked says so on screen and in RESULTS.md. Never present a toy
   or pilot number as a result. Do not copy pre-written code from before 5 Dec without saying so in RESULTS.md.
9. **No secrets in git.** No API keys, tokens, `.env`, or `antioch.yaml` with a project id.
10. **Status.** Keep `lanes/<lane>/STATUS.md` current (what works, what's next, blockers). Questions for MAIN go in
    `lanes/<lane>/QUESTIONS.md`.

## Local Codex on the lead's laptop (extra rules; these predate the team rules and still apply)

A Claude Code session is running the main experiments on this laptop at the same time.

### Where you may write
- `codex_work/` (create it): everything you build goes here.
- `tests/`: only if your task says so.

### Read-only for you (do not edit, move or delete)
`robokey/`, `experiments/`, `runs/`, `analysis/`, `figures/`, `demo/`, `PREREGISTRATION.md`,
`findings.md`, `ERRATA.md`, `.git/`. Do not run `git commit`, `git checkout`, `git stash` or `git reset`.

### Compute
All CPU cores are busy with the main experiments. Do not train neural networks or run anything that
takes more than about 30 seconds of CPU. In Python, call `torch.set_num_threads(1)` if you import torch.

### Honesty
Anything toy, synthetic or mocked must say so on screen and in its README line. Never present a toy
number as an experimental result. Real results only come from `analysis/` files the Claude session produces.

### Reporting back
When done (or blocked), write `codex_work/STATUS.md`: what you built, how to open/run it, what you
checked, and anything unfinished. Put questions in `codex_work/QUESTIONS.md`.
