#!/bin/bash
# M2: Mamba filter, F3 recipe. Run through m_job.sbatch:
#   sbatch -J m_m2_pf  -t 01:00:00 scripts/mamba/m_job.sbatch bash scripts/mamba/m2.sh pf
#   sbatch -J m_m2_fit -t <T> --dependency=afterok:<pf> scripts/mamba/m_job.sbatch bash scripts/mamba/m2.sh fit
#   RESUME=<last.ckpt> ... m2.sh fit      (resume chain; diag goes to diag_<jobid>)
# Pre-flight exits non-zero if any check fails.
set -euo pipefail
MODE=$1
source "$WT/scripts/mamba/args.sh"
source "$WT/scripts/mamba/lib.sh"
export PYTHONPATH="$WT/scripts/mamba:$PYTHONPATH"
unset HEPDIAG_STOP_EPOCHS HEPDIAG_STOP_STEPS
D=/scratch/tanay/mamba/M2
RUN=(python "$EXP/run_filtering.py" fit)
DIAG=(--trainer.callbacks+=hepdiag.StepDiag)

if [ "$MODE" = fit ]; then
  OUT=$D/fit
  if [ -n "${RESUME:-}" ]; then export HEPDIAG_OUT=$OUT/diag_$SLURM_JOB_ID; EXTRA=(--ckpt_path "$RESUME"); else
    [ -e "$OUT" ] && { echo "FATAL: $OUT exists (use RESUME=)"; exit 1; }; export HEPDIAG_OUT=$OUT/diag; EXTRA=(); fi
  mkdir -p "$OUT"; gpu_mem_log "$OUT/gpumem_$SLURM_JOB_ID.csv"
  date; rc=0; run_watched "${RUN[@]}" "${M2[@]}" --trainer.default_root_dir="$OUT" "${DIAG[@]}" "${EXTRA[@]}" || rc=$?; date
  echo "fit exit=$rc peak_gpu_mem_MiB=$(gpu_mem_peak "$OUT/gpumem_$SLURM_JOB_ID.csv")"; exit $rc
fi

[ "$MODE" = pf ] || { echo "usage: m2.sh pf|fit"; exit 2; }
PF=$D/preflight_$SLURM_JOB_ID; mkdir -p "$PF"; FAIL=0
echo "== unit tests (gate)"; pytest -q tests/models/test_mamba_encoder.py || { echo "UNIT TESTS FAIL"; exit 1; }
fail() { echo "CHECK FAIL: $*"; FAIL=1; }

echo "== (0) base yamls identical to the benchmark checkout"
for y in filtering.yaml tracking.yaml; do cmp "$EXP/configs/$y" "$HOME/hepattn-ouhep/src/hepattn/experiments/trackml/configs/$y" && echo "  $y identical" || fail "$y differs from ~/hepattn-ouhep"; done
cmp "$WT/scripts/mamba/ckpt_top3.yaml" /scratch/tanay/run00/filterfit/ckpt_top3.yaml && echo "  ckpt_top3.yaml identical" || fail "ckpt_top3 differs"

echo "== (1) merged config: Mamba vs F3 recipe (only encoder + name may differ)"
"${RUN[@]}" "${M2[@]}" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$PF/m2.yaml"
"${RUN[@]}" "${F3_REF[@]}" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$PF/f3.yaml"
python "$WT/scripts/mamba/cfgdiff.py" "$PF/f3.yaml" "$PF/m2.yaml" || fail "config diff"

echo "== (2) LR: 30 steps of the real 80-epoch OneCycle schedule"
export HEPDIAG_OUT=$PF/a/diag HEPDIAG_STOP_STEPS=30
gpu_mem_log "$PF/gpumem.csv"
"${RUN[@]}" "${M2[@]}" --trainer.default_root_dir="$PF/a" "${DIAG[@]}" || fail "LR run exit $?"
unset HEPDIAG_STOP_STEPS
python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --cfg "$PF/m2.yaml" --spe 1416 --min-steps 30 || fail "LR/finite check"

echo "== (3) short fit: limit_train_batches 20, limit_val_batches 5, max_epochs 1"
# OneCycleLR with total_steps=20 and pct_start 0.05 has 0.05*20-1 = 0 warm-up steps and raises ZeroDivisionError
# (36661139). This step is plumbing only (the real 80-epoch schedule is checked in (2)), so pct_start is 0.1 here.
SHORT_LRS='--model.lrs_config={initial: 1e-5, max: 5e-5, end: 1e-6, pct_start: 0.1, weight_decay: 1e-5}'
export HEPDIAG_OUT=$PF/b/diag
"${RUN[@]}" "${M2[@]}" --trainer.default_root_dir="$PF/b" "${DIAG[@]}" --trainer.max_epochs=1 --trainer.limit_train_batches=20 --trainer.limit_val_batches=5 "$SHORT_LRS" || fail "short fit exit $?"
python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --epochs "$HEPDIAG_OUT/epochs.csv" --min-steps 20 || fail "short fit finite check"
ls "$PF"/b/*/ckpts/ || fail "no checkpoint"
echo "peak_gpu_mem_MiB (nvidia-smi memory.used, includes the PyTorch cache)=$(gpu_mem_peak "$PF/gpumem.csv")"
[ $FAIL = 0 ] && echo "PREFLIGHT PASS" || { echo "PREFLIGHT FAIL"; exit 1; }
