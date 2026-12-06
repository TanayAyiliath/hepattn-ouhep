#!/bin/bash
# M3: tracking smoke + overfit8 with the Mamba encoder. Run through m_job.sbatch:
#   sbatch -J m_m3_smoke    -t 01:30:00 scripts/mamba/m_job.sbatch bash scripts/mamba/m3.sh smoke
#   sbatch -J m_m3_overfit8 -t 06:00:00 --dependency=afterok:<smoke> scripts/mamba/m_job.sbatch bash scripts/mamba/m3.sh overfit8
# Filter inputs: F3 eval h5 if present, else F2 epoch-40 eval h5 ("plumbing only"). Exits non-zero on any failed check.
set -euo pipefail
MODE=$1
source "$WT/scripts/mamba/args.sh"
source "$WT/scripts/mamba/lib.sh"
export PYTHONPATH="$WT/scripts/mamba:$PYTHONPATH"
D=/scratch/tanay/mamba/M3
DATA=/ourdisk/hpc/ouhep/tanay/dont_archive/data_all
F3H=$(ls /ourdisk/hpc/ouhep/tanay/dont_archive/F3/*_val_eval.h5 2>/dev/null | head -1 || true)
if [ -n "$F3H" ]; then H=${F3H%_val_eval.h5}; FILTER=F3; else H=/ourdisk/hpc/ouhep/tanay/dont_archive/F2/epoch=040-val_loss=0.16836; FILTER="F2 ep40 (plumbing only)"; fi
echo "filter inputs: $FILTER ($H)"
HE=(--data.hit_eval_train="${H}_train_eval.h5" --data.hit_eval_val="${H}_val_eval.h5" --data.hit_eval_test="${H}_val_eval.h5")
RUN=(python "$EXP/run_tracking.py")
DIAG=(--trainer.callbacks+=mdiag.TrackDiag)
FAIL=0; fail() { echo "CHECK FAIL: $*"; FAIL=1; }

case $MODE in
smoke)
  echo "== unit tests (gate)"; pytest -q tests/models/test_mamba_encoder.py || { echo "UNIT TESTS FAIL"; exit 1; }
  OUT=$D/smoke_$SLURM_JOB_ID; mkdir -p "$OUT"; gpu_mem_log "$OUT/gpumem.csv"
  echo "== (0) merged config: Mamba vs Run 0 tracking recipe (only encoder + name may differ)"
  "${RUN[@]}" fit "${TRK[@]}" "${HE[@]}" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$OUT/m3.yaml"
  "${RUN[@]}" fit "${TRK_REF[@]}" "${HE[@]}" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$OUT/ref.yaml"
  python "$WT/scripts/mamba/cfgdiff.py" "$OUT/ref.yaml" "$OUT/m3.yaml" || fail "config diff"
  grep -E '^  (precision|devices|max_epochs|input_dtype|num_workers|particle_min_pt|particle_max_abs_eta|hit_eval_(train|val|test)|hit_filter_threshold):' "$OUT/m3.yaml"
  echo "== (1) fit: 1 epoch, limit_train_batches 50, limit_val_batches 10"
  export HEPDIAG_OUT=$OUT/diag
  # OneCycleLR: total 50 steps x pct_start 0.02 - 1 = 0 warm-up steps -> ZeroDivisionError (36661141). Plumbing only:
  # pct_start 0.1 here, other lrs values as tracking.yaml. overfit8 (2400 steps) uses the recipe schedule unchanged.
  SHORT_LRS='--model.lrs_config={initial: 1e-7, max: 5e-5, end: 1e-5, pct_start: 0.1, skip_scheduler: false, weight_decay: 1e-5}'
  "${RUN[@]}" fit "${TRK[@]}" "${HE[@]}" --trainer.default_root_dir="$OUT" "${DIAG[@]}" \
      --trainer.max_epochs=1 --trainer.limit_train_batches=50 --trainer.limit_val_batches=10 "$SHORT_LRS" || fail "fit exit $?"
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --epochs "$HEPDIAG_OUT/epochs.csv" --min-steps 50 || fail "finite check"
  CK=$(best_ckpt "$OUT") || { fail "no ckpt"; CK=; }
  echo "peak_gpu_mem_MiB(fit)=$(gpu_mem_peak "$OUT/gpumem.csv")"
  if [ -n "$CK" ]; then
    echo "== (2) test on 3 val events -> PredictionWriter h5, then hit-order check"
    RD=$(dirname "$(dirname "$CK")")
    "${RUN[@]}" test --config "$RD/config.yaml" --ckpt_path "$CK" --trainer.devices=1 --trainer.limit_test_batches=3 || fail "test exit $?"
    EH=${CK%.ckpt}_val_eval.h5; ls -la "$EH" || fail "no eval h5"
    python "$WT/scripts/mamba/order_check.py" "$EH" "$RD/config.yaml" --n 3 || fail "order check"
  fi
  ;;
overfit8)
  OUT=$D/overfit8_$SLURM_JOB_ID; mkdir -p "$OUT"; gpu_mem_log "$OUT/gpumem.csv"
  # benchmark overfit8 recipe (phaseB): 8 train events, val = the same 8 events, 300 epochs = 2400 steps, val every 25
  OV=(--data.num_train=8 --data.num_val=8 --data.val_dir="$DATA/train/" --data.hit_eval_val="${H}_train_eval.h5"
      --trainer.max_epochs=300 --trainer.check_val_every_n_epoch=25)
  export HEPDIAG_OUT=$OUT/diag
  run_watched "${RUN[@]}" fit "${TRK[@]}" "${HE[@]}" "${OV[@]}" --trainer.default_root_dir="$OUT" "${DIAG[@]}" || fail "fit exit $?"
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --epochs "$HEPDIAG_OUT/epochs.csv" --min-steps 2400 || fail "finite check"
  python - "$HEPDIAG_OUT/steps.csv" <<'PY' || fail "loss did not fall well below start"
import csv, statistics, sys
r = list(csv.DictReader(open(sys.argv[1])))
def near(s):  # mean over the 8 steps (one epoch) ending at step s
    w = [x for x in r if s - 8 < int(x["global_step"]) <= max(s, 8)]
    return statistics.mean(float(x["loss"]) for x in w), statistics.median(float(x["grad_norm"]) for x in w)
for s in (0, 600, 1200, 1800, 2400):
    l, g = near(s); print(f"  step {s:5d}: loss(1-epoch mean)={l:.4f} grad_norm(median)={g:.3f}")
t = [float(x["t_s"]) for x in r]; dt = [b - a for a, b in zip(t, t[1:])]
print(f"  s/step median={statistics.median(dt):.3f} (whole run incl. val every 25 epochs: {(t[-1]-t[0])/len(dt):.3f})")
l0, l1 = near(0)[0], near(2400)[0]
print(f"  loss end/start = {l1/l0:.3f}"); sys.exit(0 if l1 < 0.5 * l0 else 1)
PY
  CK=$(best_ckpt "$OUT") || { fail "no ckpt"; CK=; }
  echo "peak_gpu_mem_MiB=$(gpu_mem_peak "$OUT/gpumem.csv")"
  if [ -n "$CK" ]; then
    echo "== order check with the overfitted model on its own 8 train events (3 tested)"
    RD=$(dirname "$(dirname "$CK")")
    T=(--data.test_dir="$DATA/train/" --data.num_test=8 --data.hit_eval_test="${H}_train_eval.h5")
    "${RUN[@]}" test --config "$RD/config.yaml" --ckpt_path "$CK" --trainer.devices=1 --trainer.limit_test_batches=3 "${T[@]}" || fail "test exit $?"
    python "$WT/scripts/mamba/order_check.py" "${CK%.ckpt}_train_eval.h5" "$RD/config.yaml" --n 3 \
        --test_dir "$DATA/train/" --hit_eval_test "${H}_train_eval.h5" --require-purity-gap 0.2 || fail "order check"
  fi
  ;;
*) echo "usage: m3.sh smoke|overfit8"; exit 2;;
esac
[ $FAIL = 0 ] && echo "M3 $MODE PASS" || { echo "M3 $MODE FAIL"; exit 1; }
