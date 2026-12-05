# Task 03: independent code audit (read-only)

Rules: `codex_work/QUEUE.md` (non-interference) and `AGENTS.md`. **Do not fix anything.** Write only `codex_work/REVIEW.md`
(and small check scripts in `codex_work/audit/`).

You have not seen the reasoning behind this code; that is the point. Look for bugs that would make a reported number wrong.

## Scope
`robokey/env.py`, `robokey/wm.py`, `robokey/key.py`, `robokey/pipeline.py`, `robokey/control.py`, `robokey/keyring.py`,
`experiments/main.py`, `experiments/analyze.py`, `experiments/figures.py`, `experiments/stretch_unpaired.py`,
`demo/bring_up_new_robot.py`. Context: `README.md`, `report/method.md`, `PREREGISTRATION.md`.

## Checklist (check each; say "checked, fine" or report a finding)
1. **Leakage between calibration sets**: key fitting seed 333 (first 512 of the 1,024-pose set), held-out test seed 444,
   training whitening seed 777. Is any test pose used for fitting, whitening, the read-back probe, or ring membership?
2. **Key direction**: `fit_key(kind, Z_donor, Z_recipient)` maps donor → recipient. Check every call in `main.py`
   (swap test, `ring_key`, single-source heads, control, anchors curve, ring size, fine-tune) and in `KeyedHeads`.
3. **Procrustes / GPA math**: scale `s`, centring, semi-orthogonal case; GPA consensus scale vs heads' input standardisation.
4. **Read-back gate**: statistic = max over goal / hazard / EE of the median error; leave-one-out membership; the fallback
   to all candidates when none pass (known; say whether it matters for any target in `runs/*/csv/gate_seed*.csv`).
5. **MPC bookkeeping** (`control.py`): success vs hazard hit on the same step, finished episodes taking actions,
   `steps`, `min_clearance`, the straight-line baseline's fairness.
6. **Labels**: `geodesic`, `labels`, inflated radius, success tolerance; heads trained and evaluated on the right split.
7. **Seeds / determinism**: same episodes across conditions within a target-seed (paired comparisons rely on it).
8. **Analysis** (`analyze.py`): deploy filter, bootstrap strata and pairing, sign test counts, `retention`, label-equivalent rule,
   ring-size Spearman subset. Does each summary key compute what its name says?
9. **Figures** (`figures.py`): does each plotted value come from the matching analysis column; any clipping that hides values?
10. **Demo**: does it use the same recipe and gate as the experiments; anything shown on screen that is not measured?

You may run tiny numpy checks (`nice -n 19`, < 30 s CPU) that import only `robokey.env` / `robokey.key`, and read CSVs.

## Output: `codex_work/REVIEW.md`
A table: `severity` (changes-a-result / cosmetic / question) · `file:line` · what is wrong · a concrete failing scenario
(input → wrong output) · suggested fix (not applied). Then the checklist with one line per item. Lead with the most severe.
Do not soften or inflate: if you could not confirm a suspicion, label it "question".
