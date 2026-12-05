# STATUS — lane main

| Time (AEDT) | Rung | State | Evidence file | Blockers / asks |
|---|---|---|---|---|
| 14:00 | floor: v1 confirmatory (seeds 1, 2) | **banked**: H1, H2 supported; H3 not supported; H4 descriptive (gate separates) | `analysis/v1/summary.json` | none |
| 13:30 | stretch: unpaired keys (seed 3) | **banked (negative, as predicted)**: 0/30 pairs R² ≥ 0.9 | `analysis/stretch/unpaired_summary.csv` | none |
| 13:20 | floor: v1 confirmatory (seeds 1, 2) | running (control stage) | `runs/main_seed1.log`, `runs/main_seed2.log` | none |
| 13:20 | target: v2 confirmatory (seeds 3, 4) | running (heads/swap stage) | `runs/v2_seed3.log`, `runs/v2_seed4.log` | none |
| 13:20 | stretch: unpaired keys (seed 3) | running | `runs/stretch_unpaired_seed3.log` | none |

## 13:15 check-in (other lanes)
Read `lanes/{t1_3d,t2_rl,t3_budget,t4_pixels}/STATUS.md`: all "not started". Branches `origin/t3_budget`,
`origin/t4_pixels` exist with no commits beyond `main`; no branch for t1_3d or t2_rl. Next call: 14:00 go/no-go.

## 14:00 go/no-go (other lanes)
- **t1_3d: GO.** Branch `origin/lane/t1_3d` (c927e67): floor banked 13:25 (H1 12/12, seeds 11–12), target banked 13:50
  (H2 on 2 of 3 arms; SO-101 negative). All 57 changed files are inside `lanes/t1_3d/`. Merge at 15:45 freeze.
- **t2_rl, t3_budget, t4_pixels: NO-GO.** No commits beyond `main` on `origin/t2_rl`, `origin/t3_budget`, `origin/t4_pixels`; STATUS "not started".
  Per the plan, anyone on these lanes joins the strongest lane on its own seeds (t1_3d stretch, or MAIN v2 analysis).
