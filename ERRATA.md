# Errata and pipeline problems

1. **2026-12-05, non-deterministic data seeds.** `pipeline.build_robot` first used Python's `hash(name)`, which is salted per process. Fix: `zlib.crc32`. Found before any saved result; no results affected.
2. **2026-12-05, gate statistic.** The read-back gate first pooled the median over goal, hazard and EE errors, which would hide a bad EE channel. Fixed to the worst per-entity median before the confirmatory runs started. No results affected.
