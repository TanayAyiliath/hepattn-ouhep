#!/bin/bash
# cmp timing job (1 GPU, inside cmp_job.sbatch): best-by-val checkpoint of each s42 run (cmpA_s42, cmpB_s42, cmpC_s42), one
# after another on the same GPU. Per model: `test` on the first ENCDEC_WARM (10) + 50 val events with the run's saved config
# (input paths reset to the canonical /ourdisk copies, F3 h5), Compile as in the eval, batch 1, bf16-mixed;
#   mdiag.EncDecTimer -> encoder / decoder / whole-forward ms per event (CUDA events), median over the 50 timed events
#   cmptiming.CmpTiming -> peak GPU memory per event, and ms vs hits/event at 13k/20k/40k/60k (resampled real event)
# PredictionWriter, InferenceTimer and the diag callbacks are removed; no logger.
# Submit (cc-mamba): sbatch -J cmp_timing -t 02:00:00 --gres=gpu:RTX6000:1 --ntasks=1 --ntasks-per-node=1 \
#   ~/research-log/cmp/cmp_job.sbatch bash ~/research-log/cmp/timing.sh [A B C]
set -euo pipefail
CMPD=${CMPD:-$HOME/research-log/cmp} CMP=${CMP:-/ourdisk/hpc/ouhep/tanay/dont_archive/cmp} WT=${WT:-$HOME/hepattn-cmp}
EXP=$WT/src/hepattn/experiments/trackml
F3=/ourdisk/hpc/ouhep/tanay/dont_archive/F3/epoch=050-val_loss=0.10989
DATA=/ourdisk/hpc/ouhep/tanay/dont_archive/data_all
source "$WT/scripts/mamba/lib.sh"
export PYTHONPATH="$CMPD:$WT/scripts/mamba:${PYTHONPATH:-}"
OUT=$CMP/timing/${SLURM_JOB_ID:-local}; mkdir -p "$OUT"
export ENCDEC_WARM=${ENCDEC_WARM:-10}; N=$((ENCDEC_WARM + 50))
CANON=(--data.train_dir="$DATA/train/" --data.val_dir="$DATA/val/" --data.test_dir="$DATA/val/"
       --data.hit_eval_train="${F3}_train_eval.h5" --data.hit_eval_val="${F3}_val_eval.h5" --data.hit_eval_test="${F3}_val_eval.h5")
echo "job=${SLURM_JOB_ID:-} partition=${SLURM_JOB_PARTITION:-} node=$(hostname -s) out=$OUT"
nvidia-smi --query-gpu=name,clocks.max.sm,memory.total --format=csv,noheader
FAIL=0
for M in "${@:-A B C}"; do
  for M1 in $M; do
    RUN=cmp${M1}_s42
    CK=$(best_ckpt "$CMP/$RUN") || { echo "== $RUN: no checkpoint"; FAIL=1; continue; }
    RD=$(dirname "$(dirname "$CK")")
    echo "== $RUN: $CK"
    python - "$RD/config.yaml" "$OUT/$RUN.yaml" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
drop = ("PredictionWriter", "InferenceTimer", "TrackDiag", "MemProbe", "StepDiag", "StageLog")
cbs = [cb for cb in c["trainer"]["callbacks"] if cb["class_path"].rsplit(".", 1)[-1] not in drop]
cbs += [{"class_path": "mdiag.EncDecTimer"}, {"class_path": "cmptiming.CmpTiming"}]
c["trainer"]["callbacks"] = cbs; c["trainer"]["logger"] = False
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False)
e = c["model"]["model"]["init_args"]["encoder"]
print("  callbacks:", [cb["class_path"] for cb in cbs], "| encoder:", e["class_path"], e["init_args"].get("bidir_mode", ""),
      "| sort:", c["model"]["model"]["init_args"].get("input_sort_field"), "| precision:", c["trainer"].get("precision"))
PY
    export ENCDEC_OUT=$OUT/${RUN}_events.csv CMPT_OUT_MEM=$OUT/${RUN}_mem.csv CMPT_OUT_SWEEP=$OUT/${RUN}_sweep.csv
    (cd "$EXP" && python "$EXP/run_tracking.py" test --config "$OUT/$RUN.yaml" --ckpt_path "$CK" --trainer.devices=1 \
        --trainer.default_root_dir="$OUT/$RUN" --trainer.limit_test_batches=$N "${CANON[@]}") > "$OUT/$RUN.log" 2>&1 \
      || { echo "  test exit $? (log $OUT/$RUN.log)"; tail -5 "$OUT/$RUN.log"; FAIL=1; }
    grep -E "^\[(encdec|cmpt)\]" "$OUT/$RUN.log" || true
    [ -s "$ENCDEC_OUT" ] && [ -s "$CMPT_OUT_SWEEP" ] || { echo "  missing timing output for $RUN"; FAIL=1; }
    echo "$CK" > "$OUT/${RUN}_ckpt.txt"
  done
done
[ $FAIL = 0 ] && echo "CMP TIMING PASS" || { echo "CMP TIMING FAIL"; exit 1; }
