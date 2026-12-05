# STATUS — lane main

| Time (AEDT) | Rung | State | Evidence file | Blockers / asks |
|---|---|---|---|---|
| 13:20 | floor: v1 confirmatory (seeds 1, 2) | running (control stage) | `runs/main_seed1.log`, `runs/main_seed2.log` | none |
| 13:20 | target: v2 confirmatory (seeds 3, 4) | running (heads/swap stage) | `runs/v2_seed3.log`, `runs/v2_seed4.log` | none |
| 13:20 | stretch: unpaired keys (seed 3) | running | `runs/stretch_unpaired_seed3.log` | none |

## 13:15 check-in (other lanes)
Read `lanes/{t1_3d,t2_rl,t3_budget,t4_pixels}/STATUS.md`: all "not started". Branches `origin/t3_budget`,
`origin/t4_pixels` exist with no commits beyond `main`; no branch for t1_3d or t2_rl. Next call: 14:00 go/no-go.
