# Handoff — state of the project (written 2026-12-05 12:20 AEDT)

> **MAIN update 15:40:** report complete through §4.11 (lane t3 merged), second independent audit applied, evidence build
> 112 claims / 773 numbers / 0 failures. Positive-only showcase for judges in `showcase/` (HEADLINES, PITCH, deck,
> live plots, videos). Lane t2_rl still running (draft PR #2); add it as §4.12 when its runs finish.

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

## MAIN update 14:10 AEDT (usage limit reached; state for the next session)
Done: v1 confirmatory complete + analysed (`analysis/v1/`, figures `figures/v1/`), REPORT §4.1 written (numbers not yet
in evidence claims), stretch §4.5 + pilot §4.4 + method §3 with claims (evidence build was 0 failures before §4.1).
Codex review fixes in ERRATA 3–7. 14:00 go/no-go: t1_3d GO (branch `lane/t1_3d`, merge at 15:45; all files in its lane), others NO-GO.
Left: (1) v2 runs (`runs/20261205-121047`, `-121050`) finish ~15:15 → `python3 experiments/analyze.py v2 runs/20261205-121047 runs/20261205-121050`,
`python3 experiments/figures.py v2`, write §4.2/§4.3; (2) `evidence/claims_v1.py`, `claims_v2.py` until `build.py` gives 0 failures,
0 uncovered; publish evidence page; (3) final demo is running (log `demo/logs/final_heat_console.txt`, output `demo/out/<time>/`) →
copy to `demo/final/`, write §4.6; (4) Summary, README results, PITCH numbers, AUDIT.md, independent audit; (5) merge t1_3d at 15:45.
Antioch was not used (session creation blocked by the local permission check).

## MAIN update 15:10 AEDT
Done since 14:10: v2 confirmatory analysed (§4.2), exploratory §4.3, fresh-seed ablation (§4.4, Antioch), head-start race
(§4.7), 3-D lane integrated (§4.8; PRs #1 and #3 merged), 20-robot sweep (§4.9, Antioch run `20261205-034851`, copied
back; Antioch session released). Summary, limits, provenance filled. `evidence/build.py` on REPORT.md: 98 claims,
0 failures, 0 uncovered. Evidence page is `evidence/index.html` (publishing it as an artifact was blocked by the local
permission check; open it locally or the user can publish it). ERRATA 8–9 added.
Open: independent audit of REPORT.md (running) → fix findings, log in AUDIT.md; t2_rl draft PR #2 and t3_budget/t4 branches
not yet proposed for merge; repo stays private until the user says otherwise.

## MAIN update, 16:40 AEDT: final judging set
- `FINAL/` is the submission index: the 3-minute film `FINAL/platos_key_film.mp4` (no voice-over, original synthesized
  music, rebuilt by `showcase/film/make_film.py`), thumbnail, YouTube description and the form answers.
- The narrated (text-to-speech) draft was removed at the user's request.
- t2_rl (branch `t2_rl`) and t5_body (local, running) are not in REPORT.md or the film; `FINAL/README.md` says where they are.
