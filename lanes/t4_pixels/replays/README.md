# Simulation replay exports

Download either HTML file and open it directly in a browser. The visualizations embed the data and playback controls.

| Replay | Export | Provenance |
|---|---|---|
| Planar T4 evaluation | [Interactive HTML](planar.html) | The seed-40 pilot and one episode per arm in seeds 41 and 42. The motion and camera views are reconstructed from the simulation seeds, with both task labels checked against the original data. The curves are from saved model predictions. |
| B3 pilot hazard crossing | [MP4](b3_hazard/hazard-crossing.mp4) · [GIF](b3_hazard/hazard-crossing.gif) · [animated OpenUSD scene](b3_hazard/b3-replay.usda) | The gripper crossed the hazard boundary at step 5 while the borrowed estimate remained positive. The GIF and USD came from the Antioch replay run. The MP4 is a local playback export of the same clip. |
| Native SO-101 scripted reach | [Orbitable HTML](so101.html) · [GIF](../pixels3d/runs/7a2c83c578a54306a9cd3f0050cf5ded/so101-reach.gif) | The HTML uses the recorded Isaac joint angles and measured gripper position. The GIF was drawn on Antioch from measured link positions after native camera capture stalled. |

[Editable visualization sources](source/) are included. From the repository root, `python -B -m lanes.t4_pixels.replays.rebuild_planar` regenerates the seven planar cases against the stored run data. The B3 renderer takes the archived [reference predictions](b3_hazard/reference.json), and the original Antioch replay's [run record](b3_hazard/scenario.json) lists the artifact hashes.
