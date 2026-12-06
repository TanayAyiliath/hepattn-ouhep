#!/bin/bash
# Encoder / decoder inference time per event (CUDA events, mdiag.EncDecTimer) for several tracking checkpoints, one
# after another in the same job on the same GPU. Each: the run's saved config.yaml, its best-by-val checkpoint,
# `test` on the val set with limit_test_batches = ENCDEC_WARM (10) + 50, Compile as in the eval, batch 1.
# PredictionWriter, InferenceTimer and the mdiag/hepdiag diagnostics (MemProbe syncs the GPU) are removed from the callback list (no eval h5 / times overwritten) and the
# Comet logger is off. Usage (1 GPU):
#   sbatch -J m_encdec -t 01:00:00 scripts/mamba/m_job.sbatch bash scripts/mamba/encdec_time.sh TAG=CKPT [TAG=CKPT ...]
# Config: <ckpt dir>/../config.yaml (a Lightning run dir), else <ckpt dir>/config.yaml (e.g. the a1000 copy on /ourdisk).
# ENCDEC_HE (optional, space-separated --data.hit_eval_* overrides) is applied to every model, so all are timed on the
# same filtered hits (M4 eval: the F3 filter h5).
set -euo pipefail
source "$WT/scripts/mamba/args.sh"
export PYTHONPATH="$WT/scripts/mamba:$PYTHONPATH"
OUT=/scratch/tanay/mamba/encdec/$SLURM_JOB_ID; mkdir -p "$OUT"
export ENCDEC_WARM=${ENCDEC_WARM:-10}; N=$((ENCDEC_WARM + 50))
nvidia-smi --query-gpu=name,clocks.max.sm --format=csv,noheader
FAIL=0
for pair in "$@"; do
  TAG=${pair%%=*}; CK=${pair#*=}; RD=$(dirname "$(dirname "$CK")")
  CFG=$RD/config.yaml; [ -f "$CFG" ] || CFG=$(dirname "$CK")/config.yaml
  echo "== $TAG: $CK (config $CFG) ${ENCDEC_HE:+hit_eval override: $ENCDEC_HE}"
  python - "$CFG" "$OUT/$TAG.yaml" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
cbs = [cb for cb in c["trainer"]["callbacks"] if cb["class_path"].rsplit(".", 1)[-1] not in ("PredictionWriter", "InferenceTimer", "TrackDiag", "MemProbe", "StepDiag")]
cbs.append({"class_path": "mdiag.EncDecTimer"})
c["trainer"]["callbacks"] = cbs; c["trainer"]["logger"] = False
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False)
print("  callbacks:", [cb["class_path"] for cb in cbs], "| encoder:", c["model"]["model"]["init_args"]["encoder"]["class_path"],
      c["model"]["model"]["init_args"]["encoder"]["init_args"].get("bidir_mode", ""), "| input_dtype:", c["data"].get("input_dtype"))
PY
  export ENCDEC_OUT=$OUT/$TAG.csv
  (cd "$EXP" && python "$EXP/run_tracking.py" test --config "$OUT/$TAG.yaml" --ckpt_path "$CK" --trainer.devices=1 \
      --trainer.default_root_dir="$OUT/$TAG" --trainer.limit_test_batches=$N ${ENCDEC_HE:-}) > "$OUT/$TAG.log" 2>&1 || { echo "  test exit $? (log $OUT/$TAG.log)"; tail -5 "$OUT/$TAG.log"; FAIL=1; }
  grep -E "^\[encdec\]" "$OUT/$TAG.log" || true
  [ -s "$ENCDEC_OUT" ] || { echo "  no timing output for $TAG"; FAIL=1; }
done
[ $FAIL = 0 ] && echo "ENCDEC PASS" || { echo "ENCDEC FAIL"; exit 1; }
