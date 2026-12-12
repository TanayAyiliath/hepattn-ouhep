#!/bin/bash
# grid 4: track-eta regression probe (learnable with oracle order: MAE 0.06 vs 0.41 predict-0)
cd "$(dirname "$0")"
run(){ NT=2 python3 train.py --task deta "$@" >> logs/grid4.log 2>&1; }
(
run --mixer conv --epochs 25 --order oracle
run --mixer conv --epochs 25 --order phi
run --mixer conv --epochs 25 --order band0.5,band0.5_sh
run --mixer conv --epochs 25 --order band0.5
run --mixer conv --epochs 25 --order hilbert
run --mixer conv --epochs 25 --order eta
run --mixer conv --epochs 25 --order random
run --mixer attn --epochs 40 --order band0.5,band0.5_sh --block 32
run --mixer attn --epochs 40 --order phi --block 512
) &
(
run --mixer ssm --epochs 25 --order phi
run --mixer ssm --epochs 25 --order band0.5,band0.5_sh
run --mixer ssm --epochs 25 --order hilbert
run --mixer ssm --epochs 25 --order random
run --mixer attn --epochs 40 --order phi --block 32
run --mixer attn --epochs 40 --order phi --block 128
run --mixer attn --epochs 40 --order oracle --block 32
) &
wait
echo GRID4 DONE >> logs/grid4.log
