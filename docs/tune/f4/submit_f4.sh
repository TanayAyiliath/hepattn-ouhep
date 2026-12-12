#!/bin/bash
# F4 chain (v2): pffit (pre-flight + fit, one allocation) -> r1 (afterany) -> r2 (afterany) -> eval (afterany); slots skip at job start when not needed. 1 GPU RTX6000, -p ouhep_gpu,gpu.
set -euo pipefail
set +euo pipefail; source ~/.bashrc >/dev/null 2>&1; set -euo pipefail
unset CC CXX
CMPD=$HOME/research-log/tune J=$CMPD/tune_job.sbatch
X=(); [ -s "$CMPD/EXCLUDE_NODES" ] && X=(--exclude="$(paste -sd, "$CMPD/EXCLUDE_NODES")")
S=(sbatch --parsable --comment=chain:F4 --kill-on-invalid-dep=yes --gres=gpu:RTX6000:1 --ntasks=1 --ntasks-per-node=1 --cpus-per-task=8 --mem=120G "${X[@]}")
D=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/F4
F=$("${S[@]}" -J F4_pffit -t 2-00:00:00 "$J" bash "$CMPD/f4/f4_run.sh" pffit)
SK="TUNE_SKIP_IF=$D/FIT_DONE:$D/PF_FAILED"
R1=$("${S[@]}" -J F4_r1 -t 2-00:00:00 --dependency=afterany:$F --export=ALL,$SK "$J" bash "$CMPD/f4/f4_run.sh" resume)
R2=$("${S[@]}" -J F4_r2 -t 2-00:00:00 --dependency=afterany:$R1 --export=ALL,$SK "$J" bash "$CMPD/f4/f4_run.sh" resume)
V=$("${S[@]}" -J F4_eval -t 06:00:00 --dependency=afterany:$R2 --export=ALL,TUNE_SKIP_UNLESS=$D/FIT_DONE "$J" bash "$CMPD/f4/f4_run.sh" eval)
P=pffit
echo "$P $F $R1 $R2 $V" > "$CMPD/chains/F4"
Q=$(squeue -h -j "$F,$R1,$R2,$V" | wc -l)
echo "F4 chain pffit=$F r1=$R1 r2=$R2 eval=$V (squeue sees $Q/4)"
echo "$(date '+%F %H:%M') | $P,$F,$R1,$R2,$V | F4 | chain submitted; squeue sees $Q/4 | - | next: pf" >> "$CMPD/STATUS.md"
