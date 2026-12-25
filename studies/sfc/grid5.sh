#!/bin/bash
# grid 5: long training (150 ep) band pair vs phi at window 32, after grid4b
cd "$(dirname "$0")"
while ! grep -q "GRID4 DONE" logs/grid4.log; do sleep 30; done
run(){ NT=2 python3 train.py --task deta "$@" >> logs/grid5.log 2>&1; }
( run --mixer attn --epochs 150 --order band0.5,band0.5_sh --block 32 ) &
( run --mixer attn --epochs 150 --order phi --block 32 ) &
wait
( run --mixer attn --epochs 150 --order band0.5,band0.5_sh --block 32 --seed 1 ) &
( run --mixer attn --epochs 150 --order phi --block 512 ) &
wait
echo GRID5 DONE >> logs/grid5.log
