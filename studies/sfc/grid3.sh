#!/bin/bash
# grid 3: track-eta (z0 de-smearing) regression probe
cd "$(dirname "$0")"
run(){ NT=2 python3 train.py --task deta --epochs 25 "$@" >> logs/grid3.log 2>&1; }
(
run --order phi --mixer none
run --order phi --block 32
run --order band0.5,band0.5_sh --block 32
run --order phi --block 512
run --order hilbert --block 32
run --order band0.5,band0.5_sh --mixer ssm
) &
(
run --order random --block 128
run --order phi --block 128
run --order band0.5,band0.5_sh --block 128
run --order band0.5 --block 32
run --order phi --mixer ssm
run --order random --mixer ssm
) &
wait
echo GRID3 DONE >> logs/grid3.log
