#!/bin/bash
# M4: Mamba tracking (split encoder, 5.04 M; approved 2026-12-05 by the M4-pre-split rule eff_dm 0.846 >= 0.80) with the
# benchmark's Run 0 tracking recipe: F3 filter eval h5, 1 GPU x 30 epochs, fp32 inputs, stall watchdog.
# Required env: F3STEM = F3 filter eval h5 stem (…/epoch=XXX-val_loss=Y; _train_eval.h5 / _val_eval.h5 appended),
#               R0_CFG = the benchmark's Run 0 tracking fit saved config.yaml (the recipe reference for the config diff).
# eval also uses R0_CKPT (Run 0's best-by-val ckpt) for the encoder/decoder timing comparison, if set.
#   pf  : sbatch --export=ALL,F3STEM=..,R0_CFG=.. -J m_m4_pf   -t 01:30:00 scripts/mamba/m_job.sbatch bash scripts/mamba/m4.sh pf
#   fit : sbatch --export=ALL,F3STEM=..,R0_CFG=.. -J m_m4_fit  -t 2-00:00:00 --dependency=afterok:<pf> ... m4.sh fit
#   eval: sbatch --export=ALL,F3STEM=..,R0_CFG=..,R0_CKPT=.. -J m_m4_eval -t 04:00:00 --dependency=afterok:<fit> ... m4.sh eval
set -euo pipefail
MODE=$1
source "$WT/scripts/mamba/args.sh"; source "$WT/scripts/mamba/lib.sh"
export PYTHONPATH="$WT/scripts/mamba:$PYTHONPATH"
unset HEPDIAG_STOP_EPOCHS HEPDIAG_STOP_STEPS
: "${F3STEM:?F3STEM not set}"; : "${R0_CFG:?R0_CFG not set}"
D=/scratch/tanay/mamba/M4
HE=(--data.hit_eval_train=${F3STEM}_train_eval.h5 --data.hit_eval_val=${F3STEM}_val_eval.h5 --data.hit_eval_test=${F3STEM}_val_eval.h5)
M4=(--config $EXP/configs/tracking-mamba-split.yaml --trainer.devices=1 --trainer.max_epochs=30 --data.input_dtype=float32 "${HE[@]}")
RUN=(python "$EXP/run_tracking.py")
DIAG=(--trainer.callbacks+=mdiag.TrackDiag --trainer.callbacks+=mdiag.MemProbe)
FAIL=0; fail() { echo "CHECK FAIL: $*"; FAIL=1; }
echo "F3STEM=$F3STEM"; echo "R0_CFG=$R0_CFG"

cfg_checks() {  # $1 = output dir
  local OUT=$1
  echo "== (1) F3 h5 coverage"
  F3STEM=$F3STEM python - <<'PY' || fail "h5 coverage"
import glob, os, re, sys, h5py
H = os.environ["F3STEM"] + "_{}_eval.h5"; bad = 0
for split in ("train", "val"):
    ids = {str(int(re.search(r"event(\d+)-parts", f).group(1))) for f in glob.glob(f"/ourdisk/hpc/ouhep/tanay/dont_archive/data_all/{split}/event*-parts.parquet")}
    with h5py.File(H.format(split), "r") as f:
        keys = set(f.keys()); has = "preds/final/hit_filter/hit_on_valid_particle_prob" in f[sorted(keys)[0]]
    ok = not (ids - keys) and has; bad += not ok
    print(f"  {split}: {len(ids)} events, {len(keys)} h5 keys, missing {len(ids - keys)}, prob present {has} -> {'PASS' if ok else 'FAIL'}")
sys.exit(bad)
PY
  echo "== (2) merged config vs Run 0's real saved config (only encoder, name, run paths may differ)"
  "${RUN[@]}" fit "${M4[@]}" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$OUT/m4.yaml"
  python "$WT/scripts/mamba/cfgdiff.py" "$R0_CFG" "$OUT/m4.yaml" --allow trainer.default_root_dir,trainer.logger.init_args.offline_directory || fail "config diff vs Run 0"
  python - "$OUT/m4.yaml" <<'PY' || fail "M4 settings"
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); d = c["data"]; e = c["model"]["model"]["init_args"]["encoder"]["init_args"]
print("  devices", c["trainer"]["devices"], "| max_epochs", c["trainer"]["max_epochs"], "| precision", c["trainer"]["precision"],
      "| input_dtype", d.get("input_dtype"), "| feature_clip", d.get("feature_clip"), "| pT", d.get("particle_min_pt"), "| |eta|", d.get("particle_max_abs_eta"),
      "| hit_eval_train", d.get("hit_eval_train"), "| encoder", e.get("bidir_mode"), "mem_eff", e.get("use_mem_eff_path"))
ok = str(c["trainer"]["devices"]) == "1" and c["trainer"]["max_epochs"] == 30 and d.get("input_dtype") == "float32" and e.get("bidir_mode") == "split"
sys.exit(0 if ok else "  M4 settings mismatch")
PY
}

case $MODE in
pf)
  OUT=$D/preflight_$SLURM_JOB_ID; mkdir -p "$OUT"; gpu_mem_log "$OUT/gpumem.csv"
  echo "== (0) unit tests (gate: split, mem-eff off)"; pytest -q tests/models/test_mamba_encoder.py -k "split and not memeff1" || { echo "UNIT TESTS FAIL"; exit 1; }
  cfg_checks "$OUT"
  echo "== (3) real 30-epoch OneCycle, short epochs (20 train / 5 val batches), stop after 2 epochs, watchdog on"
  export HEPDIAG_OUT=$OUT/diag MEMPROBE_OUT=$OUT/mem HEPDIAG_STOP_EPOCHS=2
  run_watched "${RUN[@]}" fit "${M4[@]}" --config "$WT/scripts/mamba/m2b_stopcheck.yaml" --trainer.default_root_dir="$OUT" "${DIAG[@]}" || fail "short fit exit $?"
  unset HEPDIAG_STOP_EPOCHS
  "${RUN[@]}" fit "${M4[@]}" --config "$WT/scripts/mamba/m2b_stopcheck.yaml" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$OUT/m4_short.yaml"
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --cfg "$OUT/m4_short.yaml" --spe 20 --epochs "$HEPDIAG_OUT/epochs.csv" --min-steps 40 || fail "LR/finite check"
  n_ep=$(($(wc -l < "$HEPDIAG_OUT/epochs.csv") - 1)); echo "  epochs completed: $n_ep (want 2)"; [ "$n_ep" = 2 ] || fail "stop-after-epochs"
  ls "$OUT"/*/ckpts/ || fail "no ckpt"
  grep -c . "$OUT/mem/mem_rank0.csv" || fail "no memprobe output"
  echo "peak_gpu_mem_MiB (nvidia-smi)=$(gpu_mem_peak "$OUT/gpumem.csv")"
  ;;
fit)
  OUT=$D/fit; [ -e "$OUT" ] && { echo "FATAL: $OUT exists"; exit 1; }; mkdir -p "$OUT"; gpu_mem_log "$OUT/gpumem.csv"
  export HEPDIAG_OUT=$OUT/diag MEMPROBE_OUT=$OUT/mem
  date; T0=$(date +%s); rc=0; run_watched "${RUN[@]}" fit "${M4[@]}" --trainer.default_root_dir="$OUT" "${DIAG[@]}" || rc=$?; date
  echo "fit exit=$rc wall_s=$(( $(date +%s) - T0 ))"; exit $rc
  ;;
eval)
  FIT=$D/fit; CK=$(best_ckpt "$FIT"); RD=$(dirname "$(dirname "$CK")"); CFG=$RD/config.yaml
  echo "best-by-val ckpt (selected on val loss, the same 354 val events as the eval): $CK"; ls "$RD/ckpts/"
  OUTH5=${CK%.ckpt}_val_eval.h5; [ -e "$OUTH5" ] && { echo "FATAL: $OUTH5 exists"; exit 1; }
  export HEPDIAG_OUT=$TMPDIR/hd_$SLURM_JOB_ID MEMPROBE_OUT=$RD/mem_test
  date; T0=$(date +%s); rc=0; (cd "$EXP" && python "$EXP/run_tracking.py" test --config "$CFG" --ckpt_path "$CK" --trainer.devices=1) || rc=$?; date
  echo "test exit=$rc wall_s=$(( $(date +%s) - T0 ))"; [ $rc -ne 0 ] && exit $rc
  python -c "import h5py,sys; print('eval h5 events:', len(h5py.File(sys.argv[1]).keys()))" "$OUTH5"
  python /scratch/tanay/run00/metrics.py --filter "${F3STEM}_val_eval.h5" --track "$OUTH5" | tee "$RD/metrics_m4.txt"
  python /scratch/tanay/run00/metrics_pt.py --track "$OUTH5" | tee "$RD/metrics_pt_m4.txt"
  echo "== encoder/decoder timing (same job, same GPU)"
  bash "$WT/scripts/mamba/encdec_time.sh" m4="$CK" ${R0_CKPT:+r0="$R0_CKPT"} || fail "encdec timing"
  ;;
*) echo "usage: m4.sh pf|fit|eval"; exit 2;;
esac
[ $FAIL = 0 ] && echo "M4 $MODE PASS" || { echo "M4 $MODE FAIL"; exit 1; }
