#!/bin/bash
# M4-pre: Mamba tracking with Run 2's exact recipe (only the encoder + name differ). Modes:
#   pf   (2 GPUs): sbatch -J m_m4pre_pf  -t 01:30:00 --gres=gpu:RTX6000:2 --ntasks=2 --ntasks-per-node=2 scripts/mamba/m_job.sbatch bash scripts/mamba/m4pre.sh pf
#   fit  (2 GPUs): sbatch -J m_m4pre_fit -t <T>      --gres=gpu:RTX6000:2 --ntasks=2 --ntasks-per-node=2 --dependency=afterok:<pf> ... m4pre.sh fit   (VARIANT=split: --export=ALL,VARIANT=split)
#   eval (1 GPU) : sbatch -J m_m4pre_eval -t 04:00:00 --dependency=afterok:<fit> scripts/mamba/m_job.sbatch bash scripts/mamba/m4pre.sh eval
# eval = trackR2_test.sbatch: test on 354 val events with the fit's saved config + best-by-val ckpt, then run00 metrics.py and metrics_pt.py.
set -euo pipefail
MODE=$1
source "$WT/scripts/mamba/args.sh"; source "$WT/scripts/mamba/lib.sh"
export PYTHONPATH="$WT/scripts/mamba:$PYTHONPATH"
D=/scratch/tanay/mamba/M4pre
# VARIANT=split (M4-pre-split): split encoder config, its own run dir and unit-test gate; everything else identical.
# Submit with: sbatch --export=ALL,VARIANT=split ...
if [ "${VARIANT:-full}" = split ]; then M4PRE=("${M4PRE_SPLIT[@]}"); D=/scratch/tanay/mamba/M4pre_split; : "${GATE_K:=split and not memeff1}"; fi
echo "VARIANT=${VARIANT:-full} D=$D"
RUN=(python "$EXP/run_tracking.py")
DIAG=(--trainer.callbacks+=mdiag.TrackDiag --trainer.callbacks+=mdiag.MemProbe)
FAIL=0; fail() { echo "CHECK FAIL: $*"; FAIL=1; }

cfg_checks() {  # $1 = output dir
  OUT=$1
  echo "== (0) merged config: Mamba vs Run 2 recipe (only encoder + name may differ)"
  "${RUN[@]}" fit "${M4PRE[@]}" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$OUT/m4pre.yaml"
  "${RUN[@]}" fit "${R2_REF[@]}" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$OUT/r2.yaml"
  python "$WT/scripts/mamba/cfgdiff.py" "$OUT/r2.yaml" "$OUT/m4pre.yaml" || fail "config diff"
  grep -E '^  (precision|devices|max_epochs|input_dtype|feature_clip|num_workers|particle_min_pt|particle_max_abs_eta|hit_eval_(train|val|test)|hit_filter_threshold):' "$OUT/m4pre.yaml"
  grep -qE '^  input_dtype: float16' "$OUT/m4pre.yaml" || fail "input_dtype is not float16 (Run 2 uses the dataset default)"
  echo "== (1) h5 coverage (as Run 2's pre-flight)"
  python - <<'PY' || fail "h5 coverage"
import h5py, glob, re, sys
H = "/ourdisk/hpc/ouhep/tanay/dont_archive/F2/epoch=040-val_loss=0.16836_{}_eval.h5"; bad = 0
for split in ("train", "val"):
    ids = {str(int(re.search(r"event(\d+)-parts", f).group(1))) for f in glob.glob(f"/ourdisk/hpc/ouhep/tanay/dont_archive/data_all/{split}/event*-parts.parquet")}
    with h5py.File(H.format(split), "r") as f:
        keys = set(f.keys()); has = "preds/final/hit_filter/hit_on_valid_particle_prob" in f[sorted(keys)[0]]
    ok = not (ids - keys) and has; bad += not ok
    print(f"  {split}: {len(ids)} events, {len(keys)} h5 keys, missing {len(ids - keys)}, prob present {has} -> {'PASS' if ok else 'FAIL'}")
sys.exit(bad)
PY
}

case $MODE in
cfg)  # CPU: config diff + h5 coverage only
  OUT=$D/cfg_$SLURM_JOB_ID; mkdir -p "$OUT"; cfg_checks "$OUT"
  ;;
pf)
  # gate on the variant in use (tracking-mamba.yaml: bidir_mode full, use_mem_eff_path false); all variants are tested in m_bench2
  echo "== unit tests (gate: ${GATE_K:=not memeff1 and not split})"; pytest -q tests/models/test_mamba_encoder.py -k "$GATE_K" || { echo "UNIT TESTS FAIL"; exit 1; }
  OUT=$D/preflight_$SLURM_JOB_ID; mkdir -p "$OUT"; gpu_mem_log "$OUT/gpumem.csv"
  cfg_checks "$OUT"
  echo "== (2) 2-GPU fit: 1 epoch, limit_train_batches 20, limit_val_batches 5 (recipe LR schedule)"
  export HEPDIAG_OUT=$OUT/diag MEMPROBE_OUT=$OUT/mem
  srun "${RUN[@]}" fit "${M4PRE[@]}" --trainer.default_root_dir="$OUT" "${DIAG[@]}" \
      --trainer.max_epochs=1 --trainer.limit_train_batches=20 --trainer.limit_val_batches=5 || fail "fit exit $?"
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --epochs "$HEPDIAG_OUT/epochs.csv" --min-steps 20 || fail "finite check"
  ls "$OUT"/*/ckpts/ || fail "no ckpt"
  grep -c . "$OUT/mem/mem_rank0.csv" || fail "no memprobe output"
  echo "peak_gpu_mem_MiB(nvidia-smi, both GPUs, max)=$(gpu_mem_peak "$OUT/gpumem.csv")"
  ;;
fit)
  OUT=$D/fit; [ -e "$OUT" ] && { echo "FATAL: $OUT exists"; exit 1; }; mkdir -p "$OUT"; gpu_mem_log "$OUT/gpumem.csv"
  export HEPDIAG_OUT=$OUT/diag MEMPROBE_OUT=$OUT/mem
  date; T0=$(date +%s); rc=0; run_watched srun "${RUN[@]}" fit "${M4PRE[@]}" --trainer.default_root_dir="$OUT" "${DIAG[@]}" || rc=$?; date
  echo "fit exit=$rc wall_s=$(( $(date +%s) - T0 ))"; exit $rc
  ;;
eval)
  FIT=$D/fit; CK=$(best_ckpt "$FIT"); RD=$(dirname "$(dirname "$CK")"); CFG=$RD/config.yaml
  echo "best-by-val ckpt (selected on val loss): $CK"; ls "$RD/ckpts/"
  OUTH5=${CK%.ckpt}_val_eval.h5; [ -e "$OUTH5" ] && { echo "FATAL: $OUTH5 exists"; exit 1; }
  export HEPDIAG_OUT=$TMPDIR/hd_$SLURM_JOB_ID MEMPROBE_OUT=$RD/mem_test
  gpu_mem_log "$RD/gpumem_test.csv"
  date; T0=$(date +%s); rc=0; (cd "$EXP" && python "$EXP/run_tracking.py" test --config "$CFG" --ckpt_path "$CK" --trainer.devices=1) || rc=$?; date
  echo "test exit=$rc wall_s=$(( $(date +%s) - T0 ))"; [ $rc -ne 0 ] && exit $rc
  ls -la "$OUTH5"; python -c "import h5py,sys; print('eval h5 events:', len(h5py.File(sys.argv[1]).keys()))" "$OUTH5"
  python /scratch/tanay/run00/metrics.py --filter "${F2H}_val_eval.h5" --track "$OUTH5" | tee "$RD/metrics_m4pre.txt"
  python /scratch/tanay/run00/metrics_pt.py --track "$OUTH5" | tee "$RD/metrics_pt_m4pre.txt"
  ;;
*) echo "usage: m4pre.sh pf|fit|eval"; exit 2;;
esac
[ $FAIL = 0 ] && echo "M4PRE $MODE PASS" || { echo "M4PRE $MODE FAIL"; exit 1; }
