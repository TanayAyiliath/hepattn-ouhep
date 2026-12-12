#!/bin/bash
# grid 2: q/pT regression probe + learned eta key. Starts after grid1.
cd "$(dirname "$0")"
while ! grep -q "GRID1 DONE" logs/grid1.log; do sleep 30; done
run(){ NT=2 python3 train.py --task qpt --epochs 20 "$@" >> logs/grid2.log 2>&1; }
(
NT=2 python3 learn_key.py > logs/learn_key.log 2>&1
run --order phi --block 32
run --order phi --block 512
run --order band0.5,band0.5_sh --block 32
run --order band0.5,band0.5_sh --block 128
run --order hilbert --block 32
run --order random --block 128
) &
(
run --order phi --block 128
run --order phi --mixer none
run --order band1.0,band1.0_sh --block 32
run --order hilbert --block 128
run --order phi --mixer ssm
run --order band0.5,band0.5_sh --mixer ssm
run --order hilbert --mixer ssm
run --order random --mixer ssm
) &
wait
echo GRID2 DONE >> logs/grid2.log
