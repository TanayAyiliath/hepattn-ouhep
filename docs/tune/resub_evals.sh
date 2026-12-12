#!/bin/bash
# Re-run the 15 Track S evals after the HEPDIAG_OUT fix (2026-12-11). First one alone; the other 14 afterok on it,
# so a second bug costs one job, not 15.
set +euo pipefail; source ~/.bashrc >/dev/null 2>&1; set -uo pipefail
unset CC CXX
CMPD=$HOME/research-log/tune J=$CMPD/tune_job.sbatch
G1=(--gres=gpu:RTX6000:1 --ntasks=1 --ntasks-per-node=1)
sub() { local cell=$1 seed=$2 dep=${3:-}; local D=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/tune${cell}_s$seed
  sbatch --parsable --comment=chain:tune${cell}_s$seed --kill-on-invalid-dep=yes -J tune${cell}_s${seed}_eval -t 02:00:00 "${G1[@]}" \
    ${dep:+--dependency=afterok:$dep} --export=ALL,TUNE_SKIP_UNLESS=$D/FIT_DONE "$J" bash "$CMPD/run.sh" eval "$cell" "$seed"; }
FIRST=$(sub S3 42); echo "tuneS3_s42 eval $FIRST"; ALL=$FIRST
for c in S1 S2 S3 S4 S5; do for s in 42 2 3; do [ "$c$s" = S342 ] && continue
  j=$(sub $c $s $FIRST); echo "tune${c}_s$s eval $j"; ALL=$ALL,$j; done; done
echo "squeue sees $(squeue -h -j $ALL | wc -l)/15"
echo "$(date '+%F %H:%M') | $ALL | 15 evals | resubmitted after HEPDIAG_OUT fix (S3_s42 first, rest afterok) | - | then run_json + S_SUMMARY" >> "$CMPD/STATUS.md"
