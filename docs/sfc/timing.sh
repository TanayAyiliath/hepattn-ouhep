#!/bin/bash
# sfc timing job (1 GPU, inside sfc_job.sbatch; all models one after another on the same node / GPU):
#   timing.sh [run ids, default "E0 E1 E2 E3 E4 M0 M1"]  (seed SFC_TIMING_SEED, default 42; epoch-9 checkpoint)
# Per model: `test` on the first ENCDEC_WARM (10) + 100 val events with the run's saved eval config, Compile as in the
# eval, batch 1, bf16-mixed; mdiag.EncDecTimer -> encoder / decoder / whole-forward ms per event (CUDA events), median
# over the 100 timed events. PredictionWriter, InferenceTimer, diag and logging callbacks removed; no logger.
# Then sortcost.py: the sort / unsort ops alone (single order vs per-layer multi-order).
set -euo pipefail
SFCD=${SFCD:-$HOME/research-log/sfc} SFC=${SFC:-/ourdisk/hpc/ouhep/tanay/dont_archive/sfc} WT=${WT:-$HOME/hepattn-sfc}
EXP=$WT/src/hepattn/experiments/trackml
SEED=${SFC_TIMING_SEED:-42}
OUT=$SFC/timing/${SLURM_JOB_ID:-local}; mkdir -p "$OUT"
export ENCDEC_WARM=${ENCDEC_WARM:-10}; N=$((ENCDEC_WARM + 100))
echo "job=${SLURM_JOB_ID:-} partition=${SLURM_JOB_PARTITION:-} node=$(hostname -s) gpu='${SFC_GPU_NAME:-}' out=$OUT"
nvidia-smi --query-gpu=name,clocks.max.sm,memory.total --format=csv,noheader
echo "$(date '+%F %H:%M') | cc-sfc | ${SLURM_JOB_ID:-} | timing | started | node $(hostname -s) gpu ${SFC_GPU_NAME:-}" >> "$SFCD/STATUS.md"
FAIL=0
for RID in ${@:-E0 E1 E2 E3 E4 M0 M1}; do
  RUN=sfc${RID}_s$SEED; D=$SFC/$RUN
  CK=$(ls "$D"/*/ckpts/epoch=009-*.ckpt 2>/dev/null | grep -v /pf_ | head -1)
  [ -n "$CK" ] || CK=$(ls "$D/keep/epoch=009.ckpt" 2>/dev/null || true)
  [ -n "$CK" ] || { echo "== $RUN: no epoch-9 checkpoint, skipped"; FAIL=1; continue; }
  echo "== $RUN: $CK"
  grep -q Sorter "$SFCD/configs/${RUN}_eval.yaml" && { echo "  Sorter in config -> skipped"; FAIL=1; continue; }
  python - "$SFCD/configs/${RUN}_eval.yaml" "$OUT/$RUN.yaml" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
drop = ("PredictionWriter", "InferenceTimer", "TrackDiag", "MemProbe", "StepDiag", "StageLog", "LossCSV")
cbs = [cb for cb in c["trainer"]["callbacks"] if cb["class_path"].rsplit(".", 1)[-1] not in drop]
cbs += [{"class_path": "mdiag.EncDecTimer"}]
c["trainer"]["callbacks"] = cbs; c["trainer"]["logger"] = False
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False)
e = c["model"]["model"]["init_args"]["encoder"]
print("  callbacks:", [cb["class_path"] for cb in cbs], "| encoder:", e["class_path"].rsplit(".", 1)[-1], {k: e["init_args"].get(k) for k in ("window_size", "window_wrap", "wrap")},
      "| sort:", c["model"]["model"]["init_args"].get("input_sort_field"), "| precision:", c["trainer"].get("precision"))
PY
  export ENCDEC_OUT=$OUT/${RUN}_events.csv
  (cd "$EXP" && python "$EXP/run_tracking.py" test --config "$OUT/$RUN.yaml" --ckpt_path "$CK" --trainer.devices=1 \
      --trainer.default_root_dir="$OUT/$RUN" --trainer.limit_test_batches=$N) > "$OUT/$RUN.log" 2>&1 \
    || { echo "  test exit $? (log $OUT/$RUN.log)"; tail -5 "$OUT/$RUN.log"; FAIL=1; }
  grep -E "^\[encdec\]" "$OUT/$RUN.log" || true
  [ -s "$ENCDEC_OUT" ] || { echo "  missing timing output for $RUN"; FAIL=1; }
  echo "$CK" > "$OUT/${RUN}_ckpt.txt"
done
python "$SFCD/sortcost.py" "$OUT/sortcost.csv" 8000 12000 17000 || FAIL=1
python "$SFCD/timing_table.py" "$OUT" > "$SFCD/results/timing.md" || FAIL=1
cat "$SFCD/results/timing.md"
echo "$(date '+%F %H:%M') | cc-sfc | ${SLURM_JOB_ID:-} | timing | done (FAIL=$FAIL) -> results/timing.md | node $(hostname -s) gpu ${SFC_GPU_NAME:-}" >> "$SFCD/STATUS.md"
[ $FAIL = 0 ] && echo "SFC TIMING PASS" || { echo "SFC TIMING FAIL"; exit 1; }
