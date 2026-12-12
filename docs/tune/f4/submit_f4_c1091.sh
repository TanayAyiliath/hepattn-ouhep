#!/bin/bash
# F4 moved to c1091 (T approved 2026-12-10 ~21:00): fit 36837800 cancelled on c1092 after epoch 9 to free that node for lane 3.
# Continues from last.ckpt (resume slot r1, checked by restore_check), then r2 (hang slot), then eval. Pinned: -p gpu -w c1091, 1 GPU.
set +euo pipefail; source ~/.bashrc >/dev/null 2>&1; set -euo pipefail
unset CC CXX
CMPD=$HOME/research-log/tune J=$CMPD/tune_job.sbatch D=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/F4
S=(sbatch --parsable --comment=chain:F4 --kill-on-invalid-dep=yes -p gpu -w c1091 --gres=gpu:RTX6000:1 --ntasks=1 --ntasks-per-node=1 --cpus-per-task=8 --mem=120G)
SK="TUNE_SKIP_IF=$D/FIT_DONE"
R1=$("${S[@]}" -J F4_r1 -t 2-00:00:00 --export=ALL,$SK "$J" bash "$CMPD/f4/f4_run.sh" resume)
R2=$("${S[@]}" -J F4_r2 -t 2-00:00:00 --dependency=afterany:$R1 --export=ALL,$SK "$J" bash "$CMPD/f4/f4_run.sh" resume)
V=$("${S[@]}" -J F4_eval -t 06:00:00 --dependency=afterany:$R2 --export=ALL,TUNE_SKIP_UNLESS=$D/FIT_DONE "$J" bash "$CMPD/f4/f4_run.sh" eval)
echo "moved $R1 $R2 $V" > "$CMPD/chains/F4"
Q=$(squeue -h -j "$R1,$R2,$V" | wc -l)
echo "F4 chain on c1091: r1=$R1 r2=$R2 eval=$V (squeue sees $Q/3)"
