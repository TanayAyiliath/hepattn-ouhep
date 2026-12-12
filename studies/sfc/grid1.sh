#!/bin/bash
# grid 1: ordering x window (attn) and ordering (ssm), seed 0
cd "$(dirname "$0")"
run(){ NT=2 python3 train.py --epochs 25 "$@" >> logs/grid1.log 2>&1; }
mkdir -p logs
(
run --order phi --block 32
run --order phi --block 512
run --order band0.5,band0.5_sh --block 32
run --order band0.5,band0.5_sh --block 128
run --order band0.5,band0.5_sh --block 512
run --order hilbert --block 32
run --order hilbert --block 128
run --order random --block 128
) &
(
run --order band1.0,band1.0_sh --block 32
run --order band1.0,band1.0_sh --block 128
run --order phi --mixer none --block 128
run --order phi --mixer ssm
run --order band0.5,band0.5_sh --mixer ssm
run --order hilbert --mixer ssm
run --order eta --mixer ssm
run --order random --mixer ssm
) &
wait
echo GRID1 DONE >> logs/grid1.log
