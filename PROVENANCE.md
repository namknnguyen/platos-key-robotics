# Provenance

Every number in `REPORT.md` is checked by `evidence/claims_*.py` against the files below
(`cd evidence && python3 build.py ../REPORT.md --html`). Times are AEDT (UTC+11). Raw run folders are never edited.

| Findings | Code (commit) | Run ID, date | Raw outputs | Analysis output | Re-checked by |
|---|---|---|---|---|---|
| Pilot recipe progression (§4.4, exploratory) | `experiments/pilot_swap.py`, `experiments/analyze_pilot.py` | development seed 0, 2026-12-05 morning | `runs/_pilot/swap_*.csv` | `analysis/pilot/recipe_progression.csv` | `evidence/claims_pilot.py` |
| v1 confirmatory H1–H4 + exploratory (§4.1, §4.3) | `experiments/main.py` at `d56db6b` (pre-registered); `experiments/analyze.py` | `20261205-114143` (seed 1), `20261205-114144` (seed 2), launched 11:41 | `runs/<id>/csv/{swap,gate,heads,control,anchors,ring,finetune}_seed*.csv`, `events.csv`, `config.json` | `analysis/v1/` | `evidence/claims_v1.py` |
| v2 confirmatory H1–H4 + exploratory (§4.2, §4.3) | `experiments/main.py --streams 2` at `954e680` | `20261205-121047` (seed 3), `20261205-121050` (seed 4), launched 12:10 | same layout | `analysis/v2/` | `evidence/claims_v2.py` |
| Stretch: unpaired keys (§4.5, exploratory) | `experiments/stretch_unpaired.py`, `experiments/analyze_stretch.py` | `20261205-125950` (seed 3 models) | `runs/20261205-125950/csv/unpaired_seed3.csv` | `analysis/stretch/` | `evidence/claims_stretch.py` |
| Live demo (§4.6) | `demo/bring_up_new_robot.py`, `robokey/keyring.py` | `demo/final/` | `demo/final/summary.json`, `console.txt`, GIFs | — | `evidence/claims_demo.py` |
| Unit tests | `tests/test_geodesic.py`, `tests/test_keys.py` | 2026-12-05 | `tests/out/*.txt` | — | `evidence/claims_method.py` |
| External facts | — | accessed 2026-12-05 | `sources/SOURCES.md` | — | quoted, not recomputed |

Pipeline problems and their effect on results: `ERRATA.md`. Audits: `AUDIT.md`.
