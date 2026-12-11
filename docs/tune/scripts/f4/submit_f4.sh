#!/bin/bash
# F4 chain: pf -> fit (afterok pf) -> r1/r2 (afternotok) -> eval (afterany fit:r1:r2). 1 GPU RTX6000, -p ouhep_gpu,gpu.
set -euo pipefail
set +euo pipefail; source ~/.bashrc >/dev/null 2>&1; set -euo pipefail
unset CC CXX
CMPD=$HOME/research-log/tune J=$CMPD/tune_job.sbatch
X=(); [ -s "$CMPD/EXCLUDE_NODES" ] && X=(--exclude="$(paste -sd, "$CMPD/EXCLUDE_NODES")")
S=(sbatch --parsable --comment=chain:F4 --kill-on-invalid-dep=yes --gres=gpu:RTX6000:1 --ntasks=1 --ntasks-per-node=1 --cpus-per-task=8 --mem=120G "${X[@]}")
P=$("${S[@]}" -J F4_pf -t 01:00:00 "$J" bash "$CMPD/f4/f4_run.sh" pf)
F=$("${S[@]}" -J F4_fit -t 2-00:00:00 --dependency=afterok:$P "$J" bash "$CMPD/f4/f4_run.sh" fit)
R1=$("${S[@]}" -J F4_r1 -t 2-00:00:00 --dependency=afterok:$P,afternotok:$F "$J" bash "$CMPD/f4/f4_run.sh" resume)
R2=$("${S[@]}" -J F4_r2 -t 2-00:00:00 --dependency=afterok:$P,afternotok:$F,afternotok:$R1 "$J" bash "$CMPD/f4/f4_run.sh" resume)
V=$("${S[@]}" -J F4_eval -t 06:00:00 --dependency=afterok:$P,afterany:$F:$R1:$R2 "$J" bash "$CMPD/f4/f4_run.sh" eval)
echo "$P $F $R1 $R2 $V" > "$CMPD/chains/F4"
Q=$(squeue -h -j "$P,$F,$R1,$R2,$V" | wc -l)
echo "F4 chain pf=$P fit=$F r1=$R1 r2=$R2 eval=$V (squeue sees $Q/5)"
echo "$(date '+%F %H:%M') | $P,$F,$R1,$R2,$V | F4 | chain submitted; squeue sees $Q/5 | - | next: pf" >> "$CMPD/STATUS.md"
