# Audit log

## 2026-12-05 14:45 AEDT — mechanical pass during writing (MAIN)
- `evidence/build.py` on REPORT.md §2–§4.1, §4.4–§4.6: 47 claims, 204 numbers checked.
- Correction found by the build: §4.1 H3 said the key was worth 100 labels in 4 target-seeds and 300 in 4; the saved
  `analysis/v1/label_equivalent.csv` gives 5 and 3 (miscounted when writing). Fixed in the report before any release.
- 14:58: §4.4 ablation table, v2 metric-sensor median written as 0.97 from a 3-decimal printout (0.965); the saved value is
  0.96491, which rounds to 0.96. Fixed before release.
