# Lane main — the core result, integration and the report (lead + main Claude session)

Owner of `robokey/`, `experiments/`, `runs/`, `analysis/`, `figures/`, `report/`, `evidence/`, `demo/`,
`PREREGISTRATION.md`, `findings.md`, `ERRATA.md`, `README.md`. Commits to `main`; merges lane PRs. Seeds 1–9.

## Rungs
- **Floor:** v1 recipe confirmatory (seeds 1–2, `runs/20261205-114143`, `-114144`): swap test, read-back gate,
  zero-shot control, head transfer, anchors, keyring size, fine-tuning — tested against `PREREGISTRATION.md` H1–H4.
- **Target:** v2 recipe (+ per-stream encoders) on fresh seeds 3–4 (`runs/20261205-121047`, `-121050`):
  does it fix the heat-map robots? Labelled "post-hoc recipe, fresh seeds".
- **Stretch:** a key fitted without paired calibration (distribution matching / Wasserstein Procrustes).

## Integration duties
- 13:15 / 14:00: read every `lanes/*/STATUS.md`; call go/no-go per lane.
- 15:45: merge lane PRs (check each lane only wrote inside `lanes/<lane>/`); copy each lane's cited files into
  the evidence build; every number in the report must trace to a saved file.
- Report + evidence page, then demo + video (16:45–17:45), submit 18:00.
