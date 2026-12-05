# Provenance

Every number in `REPORT.md` is checked by `evidence/claims_*.py` against the files below
(`cd evidence && python3 build.py ../REPORT.md --html`). Times are AEDT (UTC+11), except run ids made on Antioch, which are UTC (ERRATA 8). Raw run folders are never edited.

| Findings | Code (commit) | Run ID, date | Raw outputs | Analysis output | Re-checked by |
|---|---|---|---|---|---|
| Pilot recipe progression (§4.4, exploratory) | `experiments/pilot_swap.py`, `experiments/analyze_pilot.py` | development seed 0, 2026-12-05 morning | `runs/_pilot/swap_*.csv` | `analysis/pilot/recipe_progression.csv` | `evidence/claims_pilot.py` |
| v1 confirmatory H1–H4 + exploratory (§4.1, §4.3) | `experiments/main.py` at `d56db6b` (pre-registered); `experiments/analyze.py` | `20261205-114143` (seed 1), `20261205-114144` (seed 2), launched 11:41 | `runs/<id>/csv/{swap,gate,heads,control,anchors,ring,finetune}_seed*.csv`, `events.csv`, `config.json` | `analysis/v1/` | `evidence/claims_v1.py` |
| v2 confirmatory H1–H4 + exploratory (§4.2, §4.3) | `experiments/main.py --streams 2` at `954e680` | `20261205-121047` (seed 3), `20261205-121050` (seed 4), launched 12:10 | same layout | `analysis/v2/` | `evidence/claims_v2.py` |
| Stretch: unpaired keys (§4.5, exploratory) | `experiments/stretch_unpaired.py`, `experiments/analyze_stretch.py` | `20261205-125950` (seed 3 models) | `runs/20261205-125950/csv/unpaired_seed3.csv` | `analysis/stretch/` | `evidence/claims_stretch.py` |
| Recipe ablation on fresh seeds (§4.4, exploratory, addendum C) | `experiments/ablation_swap.py` at `d20fe97`; `experiments/analyze_extra.py ablation` | `20261205-033455` (UTC; Antioch), seeds 5–6 | `runs/20261205-033455/csv/`, `events.csv`, `config.json` | `analysis/ablation/recipe_fresh_seeds.csv` | `evidence/claims_ablation.py` |
| Head-start race (§4.7, exploratory, addendum E) | `experiments/headstart_race.py` at `2f329b6`; `experiments/analyze_extra.py race`; `experiments/figures_extra.py race` | `20261205-144958` (laptop), v2 seed-3 cached ring | `runs/20261205-144958/csv/{race,keytimes}.csv`, `runs/headstart_race.log` | `analysis/race/`, `figures/race/` | `evidence/claims_race.py` |
| Twenty never-seen robots (§4.9, exploratory, addendum D) | `experiments/random_robot_sweep.py` at `12cb757`; `experiments/analyze_extra.py sweep`; `experiments/figures_extra.py sweep` | `20261205-034851` (UTC; Antioch) | `runs/20261205-034851/csv/robot*.csv`, `log_robot*.txt`, `config.json` | `analysis/sweep/`, `figures/sweep/` | `evidence/claims_sweep.py` |
| Real 3-D arm kinematics (§4.8; lane t1_3d) | `lanes/t1_3d/swap3d.py`, `control3d.py`, `gate3d.py`, `analyze3d.py`, `analyze_control3d.py` (PREREG `30b7403`, `64a3547`) | floor `20261205-125926`/`-125929`, target `20261205-133343`/`-133346`, gate `20261205-143012` (Windows laptop) | `lanes/t1_3d/runs/<id>/csv/` | `lanes/t1_3d/analysis/` | `evidence/claims_t1_3d.py`; lane write-up `lanes/t1_3d/RESULTS.md` |
| Synthetic camera images (§4.10; lane t4_pixels) | `lanes/t4_pixels/training.py`, `confirm.py`, `verify.py` (PREREG `ff78beb`) | seeds 41, 42 on Antioch (run ids in `lanes/t4_pixels/RESULTS.md`) | `lanes/t4_pixels/runs/seed*/csv/` | recomputed in the claims | `evidence/claims_t4.py`; lane write-up `lanes/t4_pixels/RESULTS.md` |
| Practice budget (§4.11; lane t3_budget) | `lanes/t3_budget/budget.py` (PREREG before any T3 seed; run at `a8fd2c5`) | `20261205-133932` (lane CPU machine), seeds 31–32 | `lanes/t3_budget/runs/20261205-133932/csv/{episodes,metrics}_*.csv`, `paired.csv`, `verdict.json` | recomputed in the claims | `evidence/claims_t3.py`; lane write-up `lanes/t3_budget/RESULTS.md` |
| Showcase (positive-only headline sheet, pitch, deck, live plots, videos) | `showcase/make_showcase.py`, `showcase/check_numbers.py` | — | the analysis tables and lane CSVs above; videos from `demo/final/`, `demo/out/20261205-15243{3,4}/`, `lanes/t1_3d/figures/` | `showcase/data/headline_data.json`, `showcase/figures/` | numbers cross-checked against REPORT.md by `showcase/check_numbers.py` |
| Summary and limits | — | — | — | the files above | `evidence/claims_summary.py` |
| Live demo (§4.6) | `demo/bring_up_new_robot.py`, `robokey/keyring.py` | `demo/final/` | `demo/final/summary.json`, `console.txt`, GIFs | — | `evidence/claims_demo.py` |
| Unit tests | `tests/test_geodesic.py`, `tests/test_keys.py` | 2026-12-05 | `tests/out/*.txt` | — | `evidence/claims_method.py` |
| External facts | — | accessed 2026-12-05 | `sources/SOURCES.md` | — | quoted, not recomputed |

Pipeline problems and their effect on results: `ERRATA.md`. Audits: `AUDIT.md`.
| Pitch film (no voice) | `showcase/film/make_film.py`, `make_music.py`, `latents.py` | 2026-12-05 | `FINAL/platos_key_film.mp4`; latents from cached v2 seed-3 models (`runs/_cache_main/`) | — | on-screen numbers checked by `showcase/check_numbers.py` |
