# Task 02: live slide deck + numbers dashboard (rebuilds from files as results land)

Rules: `codex_work/QUEUE.md` (non-interference) and `AGENTS.md`. Write only in `codex_work/slides/`.

## Build
`codex_work/slides/build_slides.py` (run with `nice -n 19 python3 codex_work/slides/build_slides.py`, < 10 s CPU) writes:
- `codex_work/slides/deck.html`: one self-contained file (inline CSS/JS, images embedded as base64, no CDN).
  16:9 slides, ←/→ and space to navigate, slide counter, `N` toggles speaker notes, `@media print` gives one slide per
  page so Chrome "Print → Save as PDF" works.
- `codex_work/slides/numbers.json`: every number the deck shows: `{key, value, source_file, source_field, status}` with
  status `final` (from `analysis/`), `preliminary` (from `runs/*/csv/`) or `pending` (file missing or unreadable).
- `codex_work/slides/dashboard.html`: one table of everything in `numbers.json` (key, value, status, source), grouped by slide.
- `codex_work/slides/watch.sh`: `while true; do nice -n 19 python3 codex_work/slides/build_slides.py; sleep 300; done`
  (do not start it yourself; the user may).

Every slide footer: `Built <time AEDT> from result files · PRELIMINARY = raw run files, not yet analysed`.
Style: white background, text `#191919` / `#666666`, ours `#257de0`, baselines `#f47230`, controls `#9c9c9c`,
goal `#29a745`, hot plate `#e4572e`. Large type (title ≥ 40 px, body ≥ 24 px), at most ~25 words of body per slide;
details go into speaker notes. Plain language: say what was measured, with its condition and n.

## Where results live (discover at build time; never hard-code values)
- Final analysis: `analysis/<tag>/summary.json` + CSVs, one folder per tag. Expect tags `v1` (pre-registered recipe,
  seeds 1–2) and `v2` (post-hoc recipe with per-stream encoders, fresh seeds 3–4); also `analysis/pilot/` (exploratory).
  Keys produced by `experiments/analyze.py` (read it, do not run it): `H1_swap`, `gate_targets`, `H2_control`
  (`ci_<condition>` with mean/lo95/hi95/n; `diff_vs_<condition>` with diff/lo99/hi99), `H3_headstart`,
  `label_equivalent`, `H4_gate`, `ring_size_spearman_metric_targets_metric_sources`.
- Figures: `figures/<tag>/fig1_control.png`, `fig2_label_curve.png`, `fig3_anchors.png`, `fig4_swap_matrix.png`
  (made by the main session). If missing, show a grey "figure pending" box.
- Raw runs (PRELIMINARY only): v1 = `runs/20261205-114143` (seed 1), `runs/20261205-114144` (seed 2);
  v2 = `runs/20261205-121047` (seed 3), `runs/20261205-121050` (seed 4). Per-stage CSVs in `csv/`:
  `swap_seed*.csv`, `gate_seed*.csv`, `heads_seed*.csv`, `control_seed*.csv`, `anchors_seed*.csv`, `ring_seed*.csv`,
  `finetune_seed*.csv`. Stretch (unpaired keys): `runs/20261205-125950/csv/unpaired_seed3.csv` (running now; any other
  `runs/*/csv/unpaired_seed*.csv` too). Its pre-registered prediction is in `PREREGISTRATION.md`, Addendum B.
  Allowed PRELIMINARY values (and only these): median `r2` by `method` from `swap_seed*.csv`; per target
  `readback_median_err` and `accepted` from rows with `kind == "target"` in `gate_seed*.csv`; mean `success` and
  `hazard_hit` by `condition` from `control_seed*.csv`. Once `analysis/<tag>/summary.json` exists, use only it.
- Teammates: `lanes/*/RESULTS.md` and `lanes/*/STATUS.md` (show rows that cite a file; attribute to the lane).
- External: `sources/SOURCES.md` (Plato's Key numbers). Method text: `report/method.md`, `README.md`.
- Demo GIFs: `demo/out/20261205-121517/` is a **smoke test** (development library, shortened training, 40 episodes).
  If you use it, caption it "Smoke test (development seed, shortened training) — not a result". Any other
  `demo/out/*` folder: use only if the user tells you it is the final demo.

## Slides (bind each number to a file; "pending" if missing)
1. Title — Plato's Key for Robots. "Every robot you train leaves a key behind. The next robot unlocks it with one rotation."
2. The problem — new hardware means retraining value, safety and success models; only the body changed, the world didn't.
3. Inspiration — Plato's Key (Hazy Research, 25 Nov 2026); its numbers from `sources/SOURCES.md` only.
4. Our question + pipeline diagram (inline SVG): trained robots → export → KeyRing → closed-form key → plug-in heads → new robot's planner; read-back gate.
5. The fleet and task — 6 arms, 2–6 links, 3 sensor types; reach the goal, never touch the hot plate. Draw the fleet yourself:
   `robokey.env.make_robot(name).fk_all(q)` (numpy only) at one pose each → `codex_work/slides/assets/fleet.png`.
6. Calibration anchors + read-back gate (from `report/method.md`).
7. Key-ready recipe — 4 ingredients; pilot progression from `analysis/pilot/recipe_progression.csv` if present (exploratory label).
8. Swap test — `fig4_swap_matrix.png` + `H1_swap` (v1 and v2 side by side when both exist).
9. Zero-shot control — `fig1_control.png` + `H2_control` keyed vs controls vs own-label heads.
10. What the key is worth in labels — `fig2_label_curve.png` + `H3_headstart` / `label_equivalent`.
11. The gate catches robots it shouldn't trust — `gate_targets` (v1: which targets were refused, and their control success from `H4_gate`).
12. Rotation vs ridge vs MLP; anchors needed — `fig3_anchors.png`.
13. Stretch: unpaired keys — from the unpaired CSV / its `events.csv` if present, else "pending". Show the result whichever way it goes.
14. Team lanes — one row per lane with its banked rung and evidence file.
15. Honest scope — copy the four bullets of "Honest scope" in `README.md`.
16. Live demo — the command `python3 demo/bring_up_new_robot.py --links ... --modality heat` and what to watch for.
Appendix — link/embed of `dashboard.html` content.

## Done when
- `deck.html` opens offline, no console errors, every number has a source in `numbers.json`, missing files show "pending".
- You rebuilt it at least once after a new result file appeared, and the slides changed accordingly.
- `codex_work/STATUS.md` says how to open and rebuild it and lists any slide still pending.
- Rebuild at 13:15, 14:00, 14:45, 15:30, 15:50 and 16:30 AEDT (or when the user asks).
- Final export (only at ≥ 15:50, when the CPU is free): `deck.pdf` via Chrome headless print-to-PDF, and one PNG per slide in
  `codex_work/slides/png/` (for a Google Slides backup link).
