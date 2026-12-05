#!/bin/bash
# Lane t5_body: train the 5 world models of one (dim, seed) in parallel, then run all tests for it.
cd "$(dirname "$0")/.."
dim=$1; seed=$2; shift 2
for r in "$@"; do python3 body.py --dim $dim --seed $seed --train $r --threads 1 > runs/_logs/train_${dim}_${seed}_${r}.txt 2>&1 & done
wait
python3 body.py --dim $dim --seed $seed --threads 2 > runs/_logs/eval_${dim}_${seed}.txt 2>&1
echo "exit $?" >> runs/_logs/eval_${dim}_${seed}.txt
