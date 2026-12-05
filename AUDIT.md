# Audit log

## 2026-12-05 14:45 AEDT — mechanical pass during writing (MAIN)
- `evidence/build.py` on REPORT.md §2–§4.1, §4.4–§4.6: 47 claims, 204 numbers checked.
- Correction found by the build: §4.1 H3 said the key was worth 100 labels in 4 target-seeds and 300 in 4; the saved
  `analysis/v1/label_equivalent.csv` gives 5 and 3 (miscounted when writing). Fixed in the report before any release.
- 14:58: §4.4 ablation table, v2 metric-sensor median written as 0.97 from a 3-decimal printout (0.965); the saved value is
  0.96491, which rounds to 0.96. Fixed before release.

## 2026-12-05 15:11 AEDT — mechanical pass on the full report (MAIN)
- `evidence/build.py` on all of REPORT.md (§Summary–§6): 98 claims, 598 numbers checked, 0 failures, 0 uncovered.
- §4.9 (sweep) re-computed independently from the raw `runs/20261205-034851/csv/robot*.csv` (not via the analysis
  files): 20 robots present, 19 deployed, robot 2 refused, keyed beats both baselines on 19/19, means and timing medians
  match `analysis/sweep/sweep_summary.json` exactly.
- Corrections during this pass: race claim for "scratch catches up at 300 labels" tightened to what the data show
  (scratch > keyed zero-shot and within 0.01 of keyed + fine-tune); report header and §5 no longer say "2-D only" now that
  §4.8 (3-D kinematics) is in; pre-registration header times vs git times logged as ERRATA 8.

## 2026-12-05 15:17 AEDT — independent audit (fresh subagent, read-only; report + code + saved outputs, not my reasoning)
Scope: all of REPORT.md except §4.9 (re-checked from raw CSVs by MAIN, entry above). The auditor recomputed the v2 and v1
control tables, H1 wins and swap medians, gate ranges, label equivalents, race and key-time numbers and the 3-D lane rows
from the raw run files; all matched apart from the items below. 15 findings; all addressed (text fixed and claims updated):
1. Summary said each robot could *read* another's world state in 60/60 pair-seeds (v1 included). 60/60 counts wins over
   the controls; with v1 only 24/60 pairs reach R² ≥ 0.9. Rewritten.
2. "Fitted in under a millisecond": the demo's key took 1.05 ms. Now "about a millisecond (median 0.37 ms; 1.0 ms in the demo)".
3. §3 "about 60% of episodes" came from the code parameter; realised share is 67% (rejection sampling). Now measured.
4. "Worth 100 to 1,000 labels" relied on the coarse race grid; the confirmatory grid gives 300 (v2, 11/12) and 100 (v1, 5/8).
   Summary and §4.7 rewritten.
5. Gate bullet overclaimed: refusals are confounded with heat-map sensors (own heads also weak there; MLP key works);
   now stated with the confound in the Summary and in §4.1 H4.
6. v2 was also chosen after some v1 ring-membership logs (addendum A); now said in the Summary and §4.2.
7. §4.4 "pilot's ordering holds": plain vs v1 reverses on fresh seeds; now states the pre-registered prediction that holds.
8. §4.5 "13 of 30 swapped": most pairs are near chance; 6 swap clearly (cut-off chosen after looking, stated).
9. §4.8 "what fails is steering ..." was untested; now labelled a guess; the unrun pre-registered 5-arm stretch is mentioned.
10. Inconsistent rounding of exact .5 ties. `evidence/check.py` now enforces round-half-away-from-zero on ties and
    `lib.hu()` formats that way; 13 values changed (e.g. Panda 69.2 → 69.3%, v1 ridge 64.2 → 64.3%, ungated plate hits
    50.7 → 50.8%, heat-map range 60–70 → 61–70%). The 3-D lane's own `RESULTS.md` keeps its original rounding.
11. §5 said the ablation was not in the original plan; it was (as exploratory). Fixed.
12. §4.3 intro now says the ring-size p-values are descriptive and that the deploy-only restriction was post hoc.
13. MLP cost now given in absolute terms (seconds, small next to world-model training) as well as the ratio.
14. Summary notes SO-101 scaling and our own bases/sensors; §4.3 catch-up corrected (100 labels in v1, 300 in v2);
    §4.1 discloses the one-member rings for D5 and F6 in seed 1.
15. Pre-registration timing: every addendum commit precedes its run; header-time mismatches (incl. the lane's target rung)
    and the 28 s gap of the main pre-registration are in ERRATA 8.
After fixes: `build.py` 100 claims, 646 numbers checked, 0 failures, 0 uncovered.
- 15:20: header times in this log, ERRATA 8–9 and HANDOFF were typed ahead of the clock; corrected to the git commit times.
