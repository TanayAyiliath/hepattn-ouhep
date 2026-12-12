#!/bin/bash
cd "$(dirname "$0")"
run(){ NT=2 python3 train.py --task deta "$@" >> logs/grid4.log 2>&1; }
(
run --mixer attn --epochs 40 --order band0.5,band0.5_sh --block 32
run --mixer attn --epochs 40 --order phi --block 128
run --mixer attn --epochs 40 --order phi --block 512
) &
(
run --mixer attn --epochs 40 --order phi --block 32
run --mixer attn --epochs 40 --order oracle --block 32
run --mixer ssm --epochs 25 --order band0.5,band0.5_sh
) &
wait
echo GRID4 DONE >> logs/grid4.log
