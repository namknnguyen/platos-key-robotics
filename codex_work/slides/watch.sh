#!/bin/sh
cd "$(dirname "$0")/../.." || exit 1
while true; do
    nice -n 19 python3 codex_work/slides/build_slides.py
    sleep 300
done
