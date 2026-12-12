#!/bin/bash
# Pix0.6 paper-imitation config: pre-flight only (T phase 2-D). 1 GPU (paper: 1 GPU), 20 train steps, 5 val batches.
# Checks: finite loss, memory (nvidia-smi + MemProbe), s/step, hits/event after the F4 filter at 0.07.
#   pix06_pf.sh save   (login node, before sbatch): resolve -> configs/pix06_pf.yaml + sha256 -> STATUS.md
#   pix06_pf.sh run    (in tune_job.sbatch): re-resolve, abort if != saved, run the pre-flight from the saved config.
set -euo pipefail
unset CC CXX
MODE=$1
CMPD=$HOME/research-log/tune WT=${WT:-$HOME/hepattn-tune}; EXP=$WT/src/hepattn/experiments/trackml
D=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/pix06; mkdir -p "$D"
BASE=$CMPD/pix06/tracking-mamba-pix06.yaml SAVED=$CMPD/configs/pix06_pf.yaml
export PYTHONPATH="$WT/src:$WT/scripts/mamba:${PYTHONPATH:-}"
sha() { sha256sum < "$1" | cut -c1-64; }
PFY=$CMPD/pix06/pf_overrides.yaml
cat > "$PFY" <<'Y'
# pre-flight overrides: 20 steps / 5 val batches, 1 epoch; LR schedule length of the real 30 x 1416 run
trainer:
  max_epochs: 1
  limit_train_batches: 20
  limit_val_batches: 5
model:
  lrs_config:
    initial: 1.0e-05
    max: 5.0e-05
    end: 1.0e-05
    pct_start: 0.02
    skip_scheduler: false
    weight_decay: 1.0e-05
    total_steps: 42480
Y
ARGS=(--config "$BASE" --config "$PFY" --name=pix06_pf --trainer.default_root_dir="$D/pf" --trainer.logger.init_args.offline_directory="$D/pf"
      --trainer.callbacks+=mdiag.TrackDiag --trainer.callbacks+=mdiag.MemProbe --trainer.callbacks+=cmpstage.StageLog --trainer.callbacks+=tunediag.LossCSV)
case $MODE in
save)
  (cd "$EXP" && python run_tracking.py fit "${ARGS[@]}" --print_config) > "$SAVED"
  echo "$(date '+%F %H:%M') | - | pix06_pf | config saved: configs/pix06_pf.yaml sha256 $(sha "$SAVED") | login | pre-flight next" >> "$CMPD/STATUS.md"
  echo "saved $SAVED $(sha "$SAVED")" ;;
run)
  (cd "$EXP" && python run_tracking.py fit "${ARGS[@]}" --print_config) > "$D/merged_pf.yaml"
  [ "$(sha "$D/merged_pf.yaml")" = "$(sha "$SAVED")" ] || { echo "FATAL: resolved config != $SAVED"; exit 1; }
  echo "config identical to saved $(sha "$SAVED")"
  source "$WT/scripts/mamba/lib.sh"; gpu_mem_log "$D/gpumem_pf.csv"
  export HEPDIAG_OUT=$D/pf_diag MEMPROBE_OUT=$D/pf_mem
  T0=$(date +%s)
  (cd "$EXP" && python run_tracking.py fit --config "$SAVED") || { echo "pf fit FAILED"; exit 1; }
  echo "pf wall $(( $(date +%s) - T0 )) s"
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --epochs "$HEPDIAG_OUT/epochs.csv" --min-steps 20 || { echo "finite check FAIL"; exit 1; }
  echo "peak_gpu_mem_MiB(nvidia-smi)=$(gpu_mem_peak "$D/gpumem_pf.csv")"
  awk -F, 'NR>1{print}' "$HEPDIAG_OUT/steps.csv" | tail -14 | awk -F, '{t[NR]=$NF} END{printf "s/step (last 13 steps, after compile) = %.2f\n", (t[NR]-t[1])/(NR-1)}'
  python - "$MEMPROBE_OUT/mem_rank0.csv" <<'PY'
import csv, sys
r = [x for x in csv.DictReader(open(sys.argv[1])) if x["phase"] == "train"]
nh = [int(x["n_hits"]) for x in r]
print(f"train batches {len(r)}: hits/event after F4@0.07 mean {sum(nh)/len(nh):.0f} min {min(nh)} max {max(nh)}; "
      f"peak alloc {max(float(x['peak_alloc_MiB']) for x in r):.0f} MiB, reserved {max(float(x['peak_reserved_MiB']) for x in r):.0f} MiB")
PY
  echo "PIX06 PF PASS" ;;
esac
