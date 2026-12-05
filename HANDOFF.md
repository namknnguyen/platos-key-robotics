# Handoff — state of the project (written 2026-12-05 12:20 AEDT)

## What this is
`robokey`: a pipeline stage that lets a NEW robot reuse what a fleet of OTHER robots learned, through one
closed-form rotation between world-model latents (the robotics version of Hazy Research's Plato's Key,
25 Nov 2026). Full pitch and method summary: `README.md`. Pre-registered hypotheses: `PREREGISTRATION.md`.

## Where things live
| Path | What | Owner |
|---|---|---|
| `robokey/` | core library: `env.py` (2-D arm fleet, IK, sensors, calibration, tasks), `wm.py` (world model + key-ready recipe), `key.py` (Procrustes / ridge / MLP / controls / GPA), `keyring.py` (the pipeline stage), `control.py` (latent MPC), `pipeline.py`, `render.py`, `runlog.py` | MAIN |
| `experiments/` | `main.py` (all confirmatory stages), `analyze.py`, `figures.py`, pilots | MAIN |
| `runs/<run-id>/` | raw per-row CSVs + `events.csv` + `config.json` per run (immutable) | MAIN |
| `demo/` | live "new robot arrives" demo | MAIN |
| `lanes/<lane>/` | each teammate's lane: BRIEF, PREREG, RESULTS, STATUS, code, runs | that lane |
| `scripts/smoke_test.py` | 1-minute end-to-end check after cloning | — |
| `sources/SOURCES.md` | external sources and what we take from them | MAIN |

## Status (only what is saved in files)
- Pilot (dev seed 0), exploratory: `runs/_pilot/*.csv`, summarised in `findings.md`. The key-ready recipe
  (split latent + sensor-group-balanced loss + calibration whitening) came out of this pilot.
- Confirmatory v1 recipe, seeds 1–2: running on the lead's laptop (`runs/20261205-114143`, `runs/20261205-114144`).
  Saved so far for seed 1: `csv/swap_seed1.csv`, `csv/gate_seed1.csv`. In `gate_seed1.csv` the calibration
  read-back gate (threshold 0.10) accepts A2, B3, D5, F6 (metric sensors) and rejects C4, E3 (heat-map sensors).
  Control / heads results not saved yet.
- Confirmatory v2 recipe (+ per-stream encoders, `--streams 2`), seeds 3–4: launched 12:10
  (`runs/20261205-121047`, `runs/20261205-121050`); see the addendum in `PREREGISTRATION.md`.
- Known weakness: heat-map ("camera-like") robots encode the end-effector nonlinearly, so one rotation does not
  align them (pilot: linear-probe R² 0.44–0.55 for EE vs ≥ 0.95 elsewhere). v2 targets this; lane t4 tests pixels.

## Timeline (AEDT)
- now → 12:50 clone, `python3 scripts/smoke_test.py`, read your BRIEF, start your pilot.
- 13:15 check-in: each lane posts STATUS.md (does the pilot run?).
- **14:00 go/no-go**: a lane that hasn't banked its floor shrinks to the floor or moves its person to the strongest lane (own seeds, own sub-question).
- 14:00–15:45 confirmatory runs (PREREG.md committed first).
- **15:45 results freeze**: PRs in, with run folders + RESULTS.md + one chart.
- 15:45–16:45 MAIN integrates into the report + evidence. 16:45–17:45 demo + video. 18:00 submit.

## Setup for a teammate
```bash
git clone https://github.com/namknnguyen/platos-key-robotics.git && cd platos-key-robotics
git checkout -b lane/<your-lane>
python3 -m pip install -r requirements.txt
python3 scripts/smoke_test.py          # ~1 min, prints SMOKE OK
```
Then give your agent: "Read AGENTS.md, HANDOFF.md, lanes/README.md and lanes/<your-lane>/BRIEF.md, then do the brief."
Cloud GPUs: `infra/antioch/README.md`.

## Open questions
- Antioch for our code is untested: the first lane to run there records what worked in `infra/antioch/NOTES.md`.
- Whether v2 fixes heat-map robots: answered by `runs/20261205-121047`, `-121050` (MAIN).
