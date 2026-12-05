#!/bin/bash
# M2 filter eval (as the benchmark's run00/run2/filt_test.sbatch): run_filtering.py test with the fit's saved config,
# best-by-val checkpoint copied to /ourdisk/hpc/ouhep/tanay/dont_archive/mamba_F3/, eval h5 lands next to it; metrics at thr 0.1.
#   sbatch -J m_m2_eval_<split> -t 02:00:00 --dependency=afterok:<fit> scripts/mamba/m_job.sbatch bash scripts/mamba/m2eval.sh <train|val>
#   PREFLIGHT=1 FITDIR=<dir with */ckpts> ...: 2 events, scratch output.
set -euo pipefail
S=$1
source "$WT/scripts/mamba/args.sh"; source "$WT/scripts/mamba/lib.sh"
export PYTHONPATH="$WT/scripts/mamba:$PYTHONPATH"     # saved config lists hepdiag.StepDiag (inactive in test)
export HEPDIAG_OUT=$TMPDIR/hepdiag_test_$SLURM_JOB_ID
FITDIR=${FITDIR:-/scratch/tanay/mamba/M2/fit}
SRC=$(best_ckpt "$FITDIR"); RD=$(dirname "$(dirname "$SRC")"); CFG=$RD/config.yaml
echo "best-by-val ckpt: $SRC"; ls "$RD"/ckpts/
EXTRA=()
if [ "${PREFLIGHT:-0}" = 1 ]; then D=/scratch/tanay/mamba/M2/evalpf_${S}_$SLURM_JOB_ID; EXTRA=(--trainer.limit_test_batches=2)
else D=/ourdisk/hpc/ouhep/tanay/dont_archive/mamba_F3; fi
mkdir -p "$D"; CK=$D/$(basename "$SRC")
# train and val jobs may run at once: copy atomically, once
[ -f "$CK" ] || { cp "$SRC" "$CK.tmp_$SLURM_JOB_ID" && mv -n "$CK.tmp_$SLURM_JOB_ID" "$CK"; rm -f "$CK.tmp_$SLURM_JOB_ID"; }
cmp "$SRC" "$CK" || { echo "FATAL: ckpt copy differs"; exit 1; }
OUTH5=${CK%.ckpt}_${S}_eval.h5; [ -e "$OUTH5" ] && { echo "FATAL: $OUTH5 exists"; exit 1; }
ARGS=(--config "$CFG" --ckpt_path "$CK" --trainer.devices=1 --data.test_dir=/ourdisk/hpc/ouhep/tanay/dont_archive/data_all/$S/ "${EXTRA[@]}")
python "$EXP/run_filtering.py" test "${ARGS[@]}" --print_config > "$TMPDIR/m2e_$SLURM_JOB_ID.yaml"
grep -E '^  (precision|devices|limit_test_batches|test_dir|num_test|input_dtype|particle_min_pt|particle_max_abs_eta):|^ckpt_path:' "$TMPDIR/m2e_$SLURM_JOB_ID.yaml"
grep -E '^ +threshold:' "$TMPDIR/m2e_$SLURM_JOB_ID.yaml" | sort | uniq -c
gpu_mem_log "$D/gpumem_${S}_$SLURM_JOB_ID.csv"
date; T0=$(date +%s); rc=0; (cd "$EXP" && python "$EXP/run_filtering.py" test "${ARGS[@]}") || rc=$?; date
echo "test exit=$rc wall_s=$(( $(date +%s) - T0 )) peak_gpu_mem_MiB=$(gpu_mem_peak "$D/gpumem_${S}_$SLURM_JOB_ID.csv")"; [ $rc -ne 0 ] && exit $rc
ls -la "$OUTH5" || { echo "FATAL: eval h5 not written"; exit 1; }
python "$WT/scripts/mamba/filter_metrics.py" "$OUTH5" --thr 0.1 --label "mamba_F3 $S" | tee "${OUTH5%.h5}_metrics.txt"
