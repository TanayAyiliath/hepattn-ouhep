#!/bin/bash
# Eval of one comparable run (SPEC.md "Eval"), 1 GPU, inside cmp_job.sbatch:
#   eval_run.sh <A|B|C> <seed>
# best val-loss checkpoint (top-3 files) -> test on the 354 val events with the run's saved config (input paths reset to the
# canonical /ourdisk copies, since the fit may have read a staged /lscratch copy) -> pinned metrics.py (F3 filter) and
# metrics_pt.py -> eval_extra.py -> ~/research-log/cmp/results/<run>.json
set -euo pipefail
M=$1 SEED=$2 RUN=cmp${1}_s${2}
# STATUS label = CMP_CC (never CC: CC/CXX are the C/C++ compiler variables used by torch inductor/triton; exporting
# CC=<label> broke cmpA_s42/cmpC_s42 pf). Default label by model. CC and CXX are always unset for cmp jobs.
unset CC CXX
case "${M:-}" in A) _CMPCC_DEF=cc-ouhep ;; C) _CMPCC_DEF="cc-eta (C)" ;; *) _CMPCC_DEF=cc-mamba ;; esac
CMP_CC=${CMP_CC:-$_CMPCC_DEF}
CMPD=${CMPD:-$HOME/research-log/cmp} CMP=${CMP:-/ourdisk/hpc/ouhep/tanay/dont_archive/cmp} WT=${WT:-$HOME/hepattn-cmp}
EXP=$WT/src/hepattn/experiments/trackml
D=$CMP/$RUN
F3=/ourdisk/hpc/ouhep/tanay/dont_archive/F3/epoch=050-val_loss=0.10989
DATA=/ourdisk/hpc/ouhep/tanay/dont_archive/data_all
source "$WT/scripts/mamba/lib.sh"
status() { echo "$(date '+%F %H:%M') | ${CMP_CC} | ${SLURM_JOB_ID:-} | $RUN | $* " >> "$CMPD/STATUS.md"; }
[ -e "$D/FIT_DONE" ] || { echo "FATAL: $RUN has no FIT_DONE (fit and resumes did not finish)"; status "eval skipped: no FIT_DONE"; exit 1; }
status "eval started on $(hostname -s)"
CK=$(best_ckpt "$D"); RD=$(dirname "$(dirname "$CK")"); CFG=$RD/config.yaml
echo "best-by-val ckpt (selected on val loss, scored on the same val events): $CK"; ls "$RD/ckpts/"
OUTH5=${CK%.ckpt}_val_eval.h5
[ -e "$OUTH5" ] && { echo "FATAL: $OUTH5 exists"; exit 1; }
CANON=(--data.train_dir="$DATA/train/" --data.val_dir="$DATA/val/" --data.test_dir="$DATA/val/"
       --data.hit_eval_train="${F3}_train_eval.h5" --data.hit_eval_val="${F3}_val_eval.h5" --data.hit_eval_test="${F3}_val_eval.h5")
export HEPDIAG_OUT=$TMPDIR/hd_$SLURM_JOB_ID MEMPROBE_OUT=$RD/mem_test
gpu_mem_log "$RD/gpumem_test.csv"
date; T0=$(date +%s); rc=0
(cd "$EXP" && python "$EXP/run_tracking.py" test --config "$CFG" --ckpt_path "$CK" --trainer.devices=1 "${CANON[@]}") || rc=$?; date
echo "test exit=$rc wall_s=$(( $(date +%s) - T0 ))"; [ $rc -ne 0 ] && { status "eval FAILED (test exit $rc)"; exit $rc; }
python -c "import h5py,sys; n=len(h5py.File(sys.argv[1]).keys()); print('eval h5 events:', n); sys.exit(n != 354)" "$OUTH5"
python "$CMPD/pinned/metrics.py" --filter "${F3}_val_eval.h5" --track "$OUTH5" | tee "$D/metrics.txt"
python "$CMPD/pinned/metrics_pt.py" --track "$OUTH5" | tee "$D/metrics_pt.txt"
python "$CMPD/eval_extra.py" --run "$RUN" --track "$OUTH5" --ckpt "$CK" --rundir "$D" --metrics-txt "$D/metrics.txt"
status "eval done: $(grep -o 'eff_dm=[0-9.]*' "$D/metrics.txt") -> results/$RUN.json"
echo "CMP eval $RUN PASS"
