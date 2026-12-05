# Task 01 (10 minutes): interactive explainer, single HTML file

Build `codex_work/platos_key_explainer.html`. It must be one self-contained file: vanilla JS + canvas,
no network, no CDN, no build step. It must open offline by double-clicking. It is a **toy illustration**
for a hackathon pitch, and it must say "Toy illustration: synthetic latents, not the trained models" on screen.

## What it shows
1. **Two different robots, one world.** Left canvas: Robot A, a 2-link arm with its base at (-0.95, 0).
   Right canvas: Robot B, a 4-link arm with its base at (0, -0.95), rotated 90°. Both draw the same
   workspace square [-0.45, 0.45]², a green goal and a red "hot plate" disc (radius 0.15). The user can
   drag the goal and the plate in either canvas, and both canvases update. Each arm's end-effector
   follows the mouse via simple IK (Jacobian-transpose or CCD is fine).
2. **Each robot has its own latent space.** z_R = s_R · Q_R · f_R(world), where f_R is the 6-vector
   [goal, plate, end-effector] in that robot's own base frame, whitened, then padded to 8-D with small
   noise. Q_R is a fixed random 8×8 orthogonal matrix per robot (seeded PRNG, e.g. mulberry32 + QR via
   Gram–Schmidt). Show each robot's latent as a small 8-bar chart under its canvas.
3. **Calibration + key.** A slider for N anchors (4–256) and a "Run calibration" button. It samples N
   random world states, computes both latents, and fits the key in closed form: z_B ≈ μ_B + s R (z_A − μ_A),
   with R = U Vᵀ from the SVD of (Z_A − μ_A)ᵀ(Z_B − μ_B) and s = ‖Z_B − μ_B‖ / ‖Z_A − μ_A‖.
   Implement the SVD in JS (one-sided Jacobi on 8×8 is enough). Display "key fitted in X ms".
4. **The swap.** Take Robot A's latent for the current scene, map it through the key into B's space, and
   decode it with B's linear readout (least squares from B's latents to B's world vector, fitted on the
   anchors). Draw B's decoded belief as hollow ghost markers (goal, plate, end-effector) on B's canvas,
   and print the position error. A dropdown picks the key: "Plato's Key (rotation)",
   "Control: random rotation", "Control: shuffled anchors". The controls should visibly miss.
5. **A tiny chart:** decoded error vs number of anchors (4, 8, 16, 32, 64, 128, 256) for the key and
   the two controls. Thin lines, a legend, recessive axes.

Colours: key/ours `#257de0`, controls `#9c9c9c`, goal `#29a745`, hot plate `#e4572e`, text `#191919`.

## Done when
- It opens offline in a browser with no console errors.
- Moving the goal moves A's latent bars, and the ghost markers on B follow within a small error when
  the key is selected; with either control they miss by a lot.
- The SVD is checked: add a hidden self-test, run on load, that fits a known random rotation on 64 points
  and logs the max entry error of R to the console (it should be < 1e-6).
- You wrote `codex_work/STATUS.md`.
