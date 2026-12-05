# Rules for coding agents (Codex) working in this repo

Project: "Plato's Key for robots". Robot world models trained separately on different bodies and
sensors are linked by one closed-form rotation (orthogonal Procrustes + scale), fitted on shared
calibration poses. That lets a NEW robot reuse the fleet's value and safety knowledge with zero task labels.
A Claude Code session is running the main experiments here at the same time.

## Where you may write
- `codex_work/` (create it): everything you build goes here.
- `tests/`: only if your task says so.

## Read-only for you (do not edit, move or delete)
`robokey/`, `experiments/`, `runs/`, `analysis/`, `figures/`, `demo/`, `PREREGISTRATION.md`,
`findings.md`, `ERRATA.md`, `.git/`. Do not run `git commit`, `git checkout`, `git stash` or `git reset`.

## Compute
All CPU cores are busy with the main experiments. Do not train neural networks or run anything that
takes more than about 30 seconds of CPU. In Python, call `torch.set_num_threads(1)` if you import torch.

## Honesty
Anything toy, synthetic or mocked must say so on screen and in its README line. Never present a toy
number as an experimental result. Real results only come from `analysis/` files the Claude session produces.

## Reporting back
When done (or blocked), write `codex_work/STATUS.md`: what you built, how to open/run it, what you
checked, and anything unfinished. Put questions in `codex_work/QUESTIONS.md`.
