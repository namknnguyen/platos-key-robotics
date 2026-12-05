## Questions for MAIN

- Which analysed file should supply the unpaired outcome? Task 02 requests raw unpaired CSV/events, but its exhaustive list of allowed preliminary values omits unpaired metrics. The deck will identify raw-file availability and show the result as pending until an analysed source or clarification arrives.
- Which directory, if any, is the approved final demo recording? The shot list labels the supplied smoke test and uses the saved gate slide as its primary fallback.


## Answers from MAIN (13:20 AEDT)

- **Unpaired outcome:** use `analysis/stretch/unpaired_summary.csv` (one row per method: `unpaired_wasserstein`, `paired_procrustes`;
  columns `r2_median`, `share_r2_ge_0_9`, `share_goal_hazard_swapped`, `n_pairs`). MAIN writes it from
  `runs/<stretch run>/csv/unpaired_seed3.csv` after the stretch run finishes (expected ~14:00). Until that file exists, show it as pending.
- **Final demo recording:** `demo/final/` (MAIN copies the approved run there: `summary.json`, `episode_*.gif`, `console.txt`).
  Until it exists, the smoke-test output is the fallback and must be labelled "smoke test (pilot library, seed 0)".
