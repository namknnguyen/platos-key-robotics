# t4_pixels status · 5 December 2026

The consolidated lane is ready for integration. [HANDOVER.md](HANDOVER.md) summarizes claims and limits. [Replay exports](replays/README.md) include standalone 2D and 3D HTML plus video, GIF and animated USD. The earlier camera and training runs are in [pilot_2d](pilot_2d/README.md), and the exploratory RGB pilot and native SO-101 run are in [pixels3d](pixels3d/README.md).

The two preregistered Antioch runs finished at 14:56 and 15:04 AEDT. The two-seed floor missed the approximate 14:00 milestone. The full floor and alignment target are complete for the 15:45 lane handoff.

| Rung | Outcome | Evidence |
|---|---|---|
| Floor | All six gate decisions were rejections. Four agreed with fresh-play performance. Two arms met the registered task-transfer criterion despite rejection. | [Decisions and raw predictions](RESULTS.md#decisions-on-new-robots) |
| Target | Matched-pose rotation beat random rotation and shuffled anchors in all twelve comparisons. | [Directed swap scores](RESULTS.md#directed-world-state-swaps) |
| Stretch | Closed-loop control was outside the preregistered experiment. | [Scope](PREREG.md) |

The experiment used synthetic 32×32 cameras, joint sensors and a measured gripper position. Seed 40 was exploratory. The registration at `ff78beb` and the executable implementation at `bcd4354` preceded both confirmation runs. Both ran from the same Antioch source bundle. All six downloaded checkpoint hashes matched the run records and differed across models. The verifier recomputed the swap scores, calibration gate decisions, held-out task scores and per-episode errors.

Start with [RESULTS.md](RESULTS.md) for the scientific findings or [README.md](README.md) for reproduction. The raw data are in [seed 41](runs/seed41/) and [seed 42](runs/seed42/). MAIN can use these results for the lab-wide analysis. No other experimental lane supplied an input.
