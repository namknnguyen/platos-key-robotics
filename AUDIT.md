# Audit log

## 2026-12-05 14:45 AEDT — mechanical pass during writing (MAIN)
- `evidence/build.py` on REPORT.md §2–§4.1, §4.4–§4.6: 47 claims, 204 numbers checked.
- Correction found by the build: §4.1 H3 said the key was worth 100 labels in 4 target-seeds and 300 in 4; the saved
  `analysis/v1/label_equivalent.csv` gives 5 and 3 (miscounted when writing). Fixed in the report before any release.
- 14:58: §4.4 ablation table, v2 metric-sensor median written as 0.97 from a 3-decimal printout (0.965); the saved value is
  0.96491, which rounds to 0.96. Fixed before release.

## 2026-12-05 15:20 AEDT — mechanical pass on the full report (MAIN)
- `evidence/build.py` on all of REPORT.md (§Summary–§6): 98 claims, 598 numbers checked, 0 failures, 0 uncovered.
- §4.9 (sweep) re-computed independently from the raw `runs/20261205-034851/csv/robot*.csv` (not via the analysis
  files): 20 robots present, 19 deployed, robot 2 refused, keyed beats both baselines on 19/19, means and timing medians
  match `analysis/sweep/sweep_summary.json` exactly.
- Corrections during this pass: race claim for "scratch catches up at 300 labels" tightened to what the data show
  (scratch > keyed zero-shot and within 0.01 of keyed + fine-tune); report header and §5 no longer say "2-D only" now that
  §4.8 (3-D kinematics) is in; pre-registration header times vs git times logged as ERRATA 8.
