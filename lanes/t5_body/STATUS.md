# STATUS — lane t5_body (body transfer, exploratory)

Run by a side Claude session on the lead's laptop at the user's request ("run all of these, fast"). Seeds 50–51 (lane range 50–59).

| Time (AEDT) | State | Evidence |
|---|---|---|
| 16:45 | **done.** 2-D: borrowed whole world model 59.4% (same body, other sensor; 12 of 12 pair-seeds beat all controls) and 49.5% (B3/E3, 4 of 4). 3-D: SO-101 twin heads 66.0% vs ring 60.0% (1 seed); UR5e/xArm6 body key failed. In REPORT §4.12, evidence 0 failures. | `RESULTS.md`, `analysis/summary.json` |
| 16:20 | deviation before any result: 3-D seed 51 stopped, 2-D 100 episodes (laptop overloaded) | `PREREG.md` |
| 15:43 | running: 20 world models training (2-D: D5 ×3 sensors, B3, E3; 3-D: SO-101, SO-101 twin with Cartesian sensor, UR5e, Panda, xArm6; seeds 50, 51), then all tests | `PREREG.md`, `body.py`, `runs/launch.sh` |
| 15:42 | smoke test passed (20 training steps; numbers meaningless, not kept) | — |
| 15:40 | plan written before any run | `PREREG.md` |
