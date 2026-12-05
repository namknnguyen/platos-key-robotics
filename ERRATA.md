# Errata and pipeline problems

1. **2026-12-05, non-deterministic data seeds.** `pipeline.build_robot` first used Python's `hash(name)`, which is salted per process. Fix: `zlib.crc32`. Found before any saved result; no results affected.
2. **2026-12-05, gate statistic.** The read-back gate first pooled the median over goal, hazard and EE errors, which would hide a bad EE channel. Fixed to the worst per-entity median before the confirmatory runs started. No results affected.
3. **2026-12-05 13:10, ring fallback (found by Codex review, `codex_work/REVIEW.md`).** In `experiments/main.py`, if no
   candidate passes the leave-one-out read-back gate, the ring falls back to all five candidates (`... or cands`).
   The confirmatory runs (v1 seeds 1–2, v2 seeds 3–4) were already running with this code and were not restarted.
   `experiments/analyze.py` now flags each affected target (`gate_targets.csv`, column `ring_fallback_all_candidates`)
   and reports H2 a second time without those targets (labelled sensitivity, not pre-registered). The pipeline
   class `robokey/keyring.py` (used by the demo) now fails closed instead: it refuses to build a ring with fewer than
   two members.
4. **2026-12-05 13:10, anchor-curve consensus (Codex review).** E4 (`gpa_consensus_subset` in `experiments/main.py`)
   fits keys to the plain mean of the GPA-aligned anchors, without the unit-norm scaling that `robokey.key.gpa`
   applies to the deployed consensus. Rotation is unaffected; the fitted scale differs by a constant per subset,
   which the heads trained in the same frame absorb only approximately. E4 is exploratory; reported with this note.
5. **2026-12-05 13:10, analysis checks (Codex review).** `analyze.py` gained duplicate-row and missing-condition checks
   (it now stops on either), records sign-test ties (counted as non-wins), and notes that pairs within a seed share
   models, so sign-test p-values treat dependent pairs as independent. The H2 bootstrap resamples episodes
   within each target-seed (stratified); this detail was fixed in code before any control output was read.
6. **2026-12-05 13:10, demo labels (Codex review).** The demo printed the final training rollout loss as
   "1-step prediction mse"; relabelled. When the gate refuses a key the demo still runs the planner as a
   diagnostic; this is now printed and written on the GIF title.
7. **2026-12-05 13:20, stretch matching cost (Codex review).** In `experiments/stretch_unpaired.py` the cost used to
   pick the best of 20 restarts is computed with the last Hungarian assignment and the rotation updated after it, so it
   is an upper bound on that restart's matching cost rather than the exact cost. It affects only which restart is kept.
   The run was not restarted; the stretch is exploratory and reported with this note.
8. **2026-12-05 15:04, pre-registration timestamps.** The headers of addenda C, D and E in `PREREGISTRATION.md` give
   14:35, 14:50 and 14:58 AEDT, but git records the commits at 14:34:35 (`d20fe97`), 14:48:38 (`12cb757`) and
   14:49:50 (`2f329b6`). The git times are the true ones (the header times were typed ahead). Each commit still precedes
   its run: ablation `20261205-033455` (03:34:55 UTC = 14:34:55 AEDT), sweep `20261205-034851` (14:48:51 AEDT), race
   `20261205-144958` (14:49:58 AEDT). The addendum text is left unchanged. The same applies to the 3-D lane's target-rung
   entry (header "13:35"; commit `64a3547` at 13:33:35, runs launched 13:33:43). The main pre-registration commit
   `4a51e9d` (11:42:11) landed 28 s after the v1 runs launched (11:41:43), as the pre-registration itself records; the
   analysis and test code were fixed at 12:10, before any v1 output was read.
9. **2026-12-05 15:04, Antioch runs: commit recorded in a different field.** The Antioch copy of the code is synced
   without `.git`, so `env.git_commit` is empty in the ablation and sweep run configs. The commit is recorded instead in
   `config.code_commit`, passed at launch (`d20fe97` for the ablation, `12cb757` for the sweep). No result changes.
