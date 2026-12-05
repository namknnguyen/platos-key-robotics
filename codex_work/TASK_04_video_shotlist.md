# Task 04: 3-minute video shot list, narration, Q&A prep

Rules: `codex_work/QUEUE.md` (non-interference) and `AGENTS.md`. Write only `codex_work/VIDEO.md`.

The hackathon needs a 3-minute unlisted YouTube video (judged on Fun, Problem worth solving, Degree of difficulty),
then a 3-minute live pitch + 2 minutes Q&A for finalists (adds Live demo). Base it on `PITCH.md`.

## `codex_work/VIDEO.md` contains
1. **Shot list** (table): time range · what is on screen (deck slide number from `codex_work/slides/deck.html`, terminal running
   `demo/bring_up_new_robot.py`, or a GIF) · narration. Total ≤ 2:55.
2. **Narration script**, word for word, ~150 words per minute. **No typed numbers**: use placeholders bound to
   `codex_work/slides/numbers.json` keys, e.g. `{{v2.H2_control.ci_keyring_procrustes.mean}}`, so the numbers are filled from files.
3. **Recording checklist** (macOS): QuickTime screen recording, terminal font ≥ 20 pt, Do Not Disturb on, close other apps,
   run the demo once before recording to warm caches, upload as **unlisted** YouTube, check the link in a private window.
4. **Backup plan** if the live demo fails on stage: which slide/GIF to switch to, and the one sentence to say.
5. **Q&A prep**: the 8 hardest questions a robotics judge will ask, each with an honest 2-sentence answer that cites a file.
   Must include: "isn't this just a 2-D toy?", "where do the library's value labels come from?" (privileged simulator labels),
   "why a rotation and not a learned adapter?", "does it work with cameras?", "what if the calibration routine can't be run
   on the new robot?" (stretch: unpaired keys), "how is this different from policy/perception stitching?" (`sources/SOURCES.md`),
   "what breaks on real hardware?", "how much compute does it save?".

Done when `VIDEO.md` exists, its timings add up to ≤ 2:55, and it contains no hand-typed result numbers.
