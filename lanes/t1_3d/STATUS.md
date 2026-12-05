# STATUS — lane t1_3d

Update at every gate (13:15 check-in, 14:00 go/no-go, 15:45 freeze). Newest entry on top. Facts only, each with a file.

| Time (AEDT) | Rung (floor/target/stretch) | State (not started / running / banked / failed) | Evidence file | Blockers / asks |
|---|---|---|---|---|
| 12:58 | floor | **pilot ran** (exploratory, seed 10). Procrustes key R² 0.953–0.973 in all 6 ordered pairs of UR5e / Panda / SO101 vs random-rotation and shuffled controls −0.69 to −1.03 (self 0.985–0.989). PREREG committed; confirmatory seeds 11–12 launched next. | `lanes/t1_3d/runs/20261205-124341/csv/swap3d_seed10.csv` | none |
| 12:45 | — | env3d built and checked: UR5e / Panda zero-pose FK match the published values to 0.0 mm; Jacobian vs finite differences < 2e-10; all 5 arms reach the shared box (IK 98–100%); 3-D geodesic vs brute force 2e-8 | `lanes/t1_3d/check_env3d.py` (prints ALL CHECKS PASS) | none |

Owner: Arthur · Agent: Claude Code (Claude Opus 5.5) · Compute: laptop (12-core Windows, CPU torch 2.15)
