# Running this repo on Antioch (GPU) — UNTESTED for our code

Antioch gives each login **one** cloud session (RTX PRO 6000, 96 GB) from a shared organisation pool that can
queue. The steps below come from the hackathon starter repo's docs; nobody has run *this* repo there yet.
**The first lane that tries it: write what actually happened in `infra/antioch/NOTES.md` and commit it.**

## One-time setup (your own machine, your own login)
```bash
git clone https://github.com/antioch-robotics/alloy-hackathon.git
cd alloy-hackathon
uv sync --locked
uv run antioch auth login
```
Never commit `antioch.yaml` with a project id, tokens or `.env` files to this repo.

## Put our code where the sync sees it
`service exec` syncs the starter's **project folder** to the cloud session **one way** (laptop → cloud) and
skips `.gitignore` entries, `outputs/` and `data/`. So clone our repo *inside* that project folder:
```bash
git clone https://github.com/namknnguyen/platos-key-robotics.git <starter project folder>/platos-key-robotics
```
Write results under `lanes/<lane>/runs/` (not `outputs/`, not `data/`, not ignored paths), then copy them back.

## Each work block
```bash
S=$(uv run antioch session new --idle-timeout 1h)      # or note the printed session id
uv run antioch service exec --session $S -- python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
uv run antioch service exec --session $S -- bash -lc "cd platos-key-robotics && pip install -r requirements.txt && python3 scripts/smoke_test.py"
uv run antioch service exec --session $S -- bash -lc "cd platos-key-robotics && python3 lanes/<lane>/<your_script>.py --seeds 11 12"
uv run antioch service cp sim:/workspace/project/platos-key-robotics/lanes/<lane>/runs ./lanes/<lane>/runs   # copy results back
uv run antioch session release $S                      # free the GPU for teammates
```
- Check the first command's output: if torch is missing or has no CUDA, record it in NOTES.md.
- Extra Python packages that `pip install` in the session can't provide need a change to the starter's
  Dockerfile / requirements and a **new** session.
- Our code defaults to CPU in places (`torch.set_num_threads`); move tensors to `cuda` in your lane's copy if you need speed.
- Release the session when idle: the pool is shared with every hackathon team.
- Log `compute: antioch` in your runlog config.
