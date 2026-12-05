"""Numbers that are names, not claims: (unit, token, reason)."""
SKIPS = [
    ("~Alloy Robotics × OpenAI", "5", "event date"), ("~Alloy Robotics × OpenAI", "2026", "event date"),
    ("~Alloy Robotics × OpenAI", "2", "'2-D' names the simulator type (see section 5)"),
    ("~Hazy Research, 25 Nov 2026", "25", "publication date"), ("~Hazy Research, 25 Nov 2026", "2026", "publication date"),
    ("~Policy Stitching and Perception", "2309.13753", "arXiv id"), ("~Policy Stitching and Perception", "2406.19971", "arXiv id"),
    ("~Policy Stitching and Perception", "2406.01968", "arXiv id"), ("~Policy Stitching and Perception", "2611.10061", "arXiv id"),
    ("~literature search on 5 December", "5", "date"), ("~literature search on 5 December", "2026", "date"),
    ("~1. Plain world model", "1", "row label"), ("~1. Plain world model", "32", "latent size of the plain model (pilot file name z32)"),
    ("~2. + split world", "2", "row label"), ("~3. + sensor-group-balanced", "3", "row label"), ("~3b. Same, 6-d", "6", "latent size in row label (file name zw6)"),
    ("~4. + calibration whitening", "4", "row label"), ("~5. + per-stream encoders", "5", "row label"),
    ("~Everything runs in a simple simulator", "2", "'2-D' simulator type"),
    ("~sensors are a 6×6 radial-basis", "6", "'6×6' sensor size, traced in section 3"),
    ("~Claude Code (Claude Opus 5.5)", "5.5", "model name"),
    ("~Source: analysis/stretch/unpaired_summary.csv", "20261205", "run id"),
    ("~Source: analysis/stretch/unpaired_summary.csv", "7", "ERRATA item number"),
    ("~Runs 20261205-114143 (seed 1)", "20261205", "run id"), ("~Runs 20261205-114143 (seed 1)", "1", "seed label"),
    ("~Runs 20261205-114143 (seed 1)", "2", "seed label"),
]
