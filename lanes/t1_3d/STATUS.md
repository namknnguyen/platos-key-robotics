# STATUS — lane t1_3d

Update at every gate (13:15 check-in, 14:00 go/no-go, 15:45 freeze). Newest entry on top. Facts only, each with a file.

| Time (AEDT) | Rung (floor/target/stretch) | State (not started / running / banked / failed) | Evidence file | Blockers / asks |
|---|---|---|---|---|
| 15:00 | **done** | Lane finished. Floor PASS (12/12), target PASS (2/3 arms; SO-101 negative), reduced stretch exploratory (gate does not flag SO-101), full 5-arm stretch not run. Three demo videos in `figures/` (steering: `demo_Panda_seed11_ep78.mp4`; swap test: `floor_demo_*.mp4`). PR #1 merged; videos in a second PR. | `lanes/t1_3d/RESULTS.md` | none |
| 14:37 | stretch (reduced) | **exploratory, post hoc: the read-back gate says DEPLOY for all 6 (arm, seed) cases, including SO-101 (read-back 2.8–3.1 cm), which fails control.** The gate does not predict the failure: SO-101's map translates fine; the borrowed heads are the weak link. Full 5-arm stretch not run. Demo video done. | `RESULTS.md`, `runs/20261205-143012/csv/gate3_exploratory.csv`, `figures/demo_Panda_seed11_ep78.mp4` | PR into main by 15:45 |
| 13:50 | target | **banked: H2 PASSES 2 / 3 arms** (confirmatory seeds 11, 12; 400 episodes per arm). Zero-shot key success UR5e 62.0%, Panda 69.2% vs straight line 49.8 / 54.2%, controls ≤ 1.8%, own labels 64.8 / 61.5%. **Negative: SO-101** key 45.8% < straight line 50.0% (own labels 67.5%). Next: stretch (5 arms + keyring + read-back gate). | `lanes/t1_3d/RESULTS.md`, `analysis/target_control_verdict.json`, `figures/target_control3d.png` | none |
| 13:25 | floor | **banked: H1 PASSES 12 / 12** (confirmatory seeds 11, 12). Key R² 0.950–0.973 in every ordered pair of UR5e / Panda / SO101; random-rotation and shuffled controls −0.505 to −1.343; self 0.985–0.990. Mean error key 2.5–3.4 cm vs controls 22–25 cm. Next: target rung (zero-shot MPC, `control3d.py` drafted, pilot seed 10 first). | `lanes/t1_3d/RESULTS.md`, `analysis/floor_verdict.json`, `figures/floor_swap3d.png` | none (pushed to `origin/lane/t1_3d`, df95f53) |
| 12:58 | floor | **pilot ran** (exploratory, seed 10). Procrustes key R² 0.953–0.973 in all 6 ordered pairs of UR5e / Panda / SO101 vs random-rotation and shuffled controls −0.69 to −1.03 (self 0.985–0.989). PREREG committed; confirmatory seeds 11–12 launched next. | `lanes/t1_3d/runs/20261205-124341/csv/swap3d_seed10.csv` | none |
| 12:45 | — | env3d built and checked: UR5e / Panda zero-pose FK match the published values to 0.0 mm; Jacobian vs finite differences < 2e-10; all 5 arms reach the shared box (IK 98–100%); 3-D geodesic vs brute force 2e-8 | `lanes/t1_3d/check_env3d.py` (prints ALL CHECKS PASS) | none |

Owner: Arthur · Agent: Claude Code (Claude Opus 5.5) · Compute: laptop (12-core Windows, CPU torch 2.15)
