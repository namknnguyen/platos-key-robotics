"""Minimal run logging so every number a report may cite is saved with its run id.

    from runlog import new_run, log_event, save_table, save_json
    RUN = new_run("runs", config={"model": "x", "seed": 0})   # runs/<YYYYMMDD-HHMMSS>/ with config.json
    log_event(RUN, "fit", "minutes", 116.9)                    # appended to runs/<id>/events.csv
    save_table(RUN, "steering_trials", df)                      # runs/<id>/csv/steering_trials.csv (+ run column)
"""
import os, csv, json, time, platform, subprocess, datetime

def new_run(base="runs", config=None):
    rid = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    d = os.path.join(base, rid); os.makedirs(os.path.join(d, "csv"), exist_ok=True)
    env = {"run": rid, "timezone": time.strftime("%Z %z"), "python": platform.python_version(), "host": platform.node()}
    try: env["git_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception: pass
    json.dump({"env": env, "config": config or {}}, open(os.path.join(d, "config.json"), "w"), indent=1, default=str)
    return d

def log_event(run_dir, stage, key, value):
    p = os.path.join(run_dir, "events.csv"); new = not os.path.exists(p)
    with open(p, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["run", "time", "stage", "key", "value"])
        w.writerow([os.path.basename(run_dir), datetime.datetime.now().isoformat(timespec="seconds"), stage, key, value])

def save_table(run_dir, name, df):
    df = df.copy(); df.insert(0, "run", os.path.basename(run_dir))
    p = os.path.join(run_dir, "csv", name + ".csv"); df.to_csv(p, index=False); return p

def save_json(run_dir, name, obj):
    p = os.path.join(run_dir, name + ".json"); json.dump(obj, open(p, "w"), indent=1, default=str); return p
