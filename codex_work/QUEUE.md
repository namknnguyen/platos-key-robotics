# Codex queue (written 2026-12-05 12:58 AEDT)

Read `AGENTS.md` (section "Local Codex on the lead's laptop") first; those rules still apply.
Then do the tasks below **in this order**. After each task, update `codex_work/STATUS.md`.

| Order | Task file | What | Done by |
|---|---|---|---|
| 1 | `TASK_02_live_slides.md` | Slide deck that rebuilds itself from the result files as they land, plus a numbers dashboard | first build by 13:30, then rebuild at each checkpoint |
| 2 | `TASK_03_code_audit.md` | Read-only bug hunt of the core code; findings in `REVIEW.md` | 14:30 |
| 3 | `TASK_04_video_shotlist.md` | 3-minute video shot list, narration with number placeholders, Q&A prep | 15:00 |
| 4 | `TASK_01_explainer.md` | Toy interactive explainer (only if 1–3 are done) | — |

## Non-interference rules (stricter than AGENTS.md; they win if anything conflicts)

A Claude Code session (the MAIN lane) is running experiments and writing the report on this laptop right now.

1. **Write only inside `codex_work/`.** Never create, edit, move, rename or delete anything outside it:
   not `analysis/`, `figures/`, `runs/`, `report/`, `evidence/`, `demo/`, `robokey/`, `experiments/`, `tests/`,
   `lanes/`, `sources/`, `scripts/`, or any top-level file (`README.md`, `PITCH.md`, `PREREGISTRATION.md`, ...).
2. **No git commands at all**, not even `git status`, `git log` or `git diff`: they can take `.git/index.lock`
   and collide with the main session's commits.
3. **Do not run project code**: nothing in `experiments/`, `demo/`, `scripts/`, `tests/`. Do not import
   `robokey.pipeline`, `robokey.wm`, `robokey.keyring` or `robokey.control` (they load torch and grab 4 threads).
   You may import `robokey.env` and `robokey.key` (numpy only) for small checks and drawings.
4. **CPU**: prefix every Python command with `nice -n 19`; each command must finish in under 30 s of CPU.
   No background loops unless the user starts them. No `pip install`, no `brew`, no network.
5. **Files may be half-written.** The main session writes CSVs while you read them. Wrap every read in
   try/except and treat a failed or empty read as "pending". Never retry in a tight loop.
6. **Numbers.** Never type a result number by hand. Every number you show is read from a file at build time and
   carries its source path. Numbers from `analysis/<tag>/` are final. Numbers from `runs/<id>/csv/` are
   PRELIMINARY and must say so on the slide. External numbers (Plato's Key) only from `sources/SOURCES.md`.
   Do not compute new statistics (no new tests, intervals, p-values); show what the files contain.
7. **Honesty.** Toy, smoke-test or mocked content says so on screen. Negative results are shown too.
