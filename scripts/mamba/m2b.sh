#!/bin/bash
# M2b: Mamba filter with the split encoder (m_bench2 choice), F3 recipe, 80-epoch OneCycle unchanged, stopped after
# epoch 20 by hepdiag (HEPDIAG_STOP_EPOCHS=21, as Phase B). Checkpoints top-3 by val/loss + last (ckpt_top3.yaml).
# Clip / cuts / input dtype come from scripts/mamba/f3_data.yaml (no inline dicts). Run through m_job.sbatch:
#   sbatch -J m_m2b_pf  -t 01:00:00 scripts/mamba/m_job.sbatch bash scripts/mamba/m2b.sh pf
#   sbatch -J m_m2b_cfg -t 00:30:00 scripts/mamba/m_cpu.sbatch bash scripts/mamba/m2b.sh cfg   (CPU: config checks only)
#   sbatch -J m_m2b_fit -t 05:00:00 --dependency=afterok:<pf> scripts/mamba/m_job.sbatch bash scripts/mamba/m2b.sh fit
# Both fits run under the stall watchdog (lib.sh run_watched, 20 min). The pre-flight exits non-zero if any check fails.
set -euo pipefail
MODE=$1
source "$WT/scripts/mamba/args.sh"; source "$WT/scripts/mamba/lib.sh"
export PYTHONPATH="$WT/scripts/mamba:$PYTHONPATH"
unset HEPDIAG_STOP_EPOCHS HEPDIAG_STOP_STEPS
D=/scratch/tanay/mamba/M2b
STOP_EPOCHS=21   # epochs 0..20
RUN=(python "$EXP/run_filtering.py" fit)
DIAG=(--trainer.callbacks+=hepdiag.StepDiag)
FAIL=0; fail() { echo "CHECK FAIL: $*"; FAIL=1; }

case $MODE in
fit)
  OUT=$D/fit; [ -e "$OUT" ] && { echo "FATAL: $OUT exists"; exit 1; }; mkdir -p "$OUT"; gpu_mem_log "$OUT/gpumem_$SLURM_JOB_ID.csv"
  export HEPDIAG_OUT=$OUT/diag HEPDIAG_STOP_EPOCHS=$STOP_EPOCHS
  date; T0=$(date +%s); rc=0; run_watched "${RUN[@]}" "${M2B[@]}" --trainer.default_root_dir="$OUT" "${DIAG[@]}" || rc=$?; date
  echo "fit exit=$rc wall_s=$(( $(date +%s) - T0 )) peak_gpu_mem_MiB=$(gpu_mem_peak "$OUT/gpumem_$SLURM_JOB_ID.csv")"
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --epochs "$HEPDIAG_OUT/epochs.csv" --min-steps 1 || true
  exit $rc;;
pf|cfg) ;;
*) echo "usage: m2b.sh pf|cfg|fit"; exit 2;;
esac

PF=$D/preflight_$SLURM_JOB_ID; mkdir -p "$PF"
[ "$MODE" = pf ] && { echo "== unit tests (gate: split, mem-eff off)"; pytest -q tests/models/test_mamba_encoder.py -k "split and not memeff1" || { echo "UNIT TESTS FAIL"; exit 1; }; }

echo "== (0) shared files identical to the benchmark"
cmp "$EXP/configs/filtering.yaml" "$HOME/hepattn-ouhep/src/hepattn/experiments/trackml/configs/filtering.yaml" && echo "  filtering.yaml identical" || fail "filtering.yaml differs"
cmp "$WT/scripts/mamba/ckpt_top3.yaml" /scratch/tanay/run00/filterfit/ckpt_top3.yaml && echo "  ckpt_top3.yaml identical" || fail "ckpt_top3 differs"
diff <(sed -n '/^model:/,$p' "$EXP/configs/filtering-mamba.yaml" | grep -v -E 'bidir_mode|use_mem_eff_path') \
     <(sed -n '/^model:/,$p' "$EXP/configs/filtering-mamba-split.yaml" | grep -v -E 'bidir_mode|use_mem_eff_path') >/dev/null \
  && echo "  filtering-mamba-split.yaml = filtering-mamba.yaml + bidir_mode/use_mem_eff_path" || fail "split yaml differs from filtering-mamba.yaml beyond the encoder mode"

echo "== (1) merged config vs F3's real saved config ($F3_CFG); only encoder, name, default_root_dir may differ"
"${RUN[@]}" "${M2B[@]}" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$PF/m2b.yaml"
python "$WT/scripts/mamba/cfgdiff.py" "$F3_CFG" "$PF/m2b.yaml" --allow trainer.default_root_dir,trainer.logger.init_args.offline_directory || fail "config diff vs F3"
grep -E '^  (precision|devices|max_epochs|input_dtype|particle_min_pt|particle_max_abs_eta|particle_min_num_hits):' "$PF/m2b.yaml"
grep -E -A1 '^  feature_clip:' "$PF/m2b.yaml"
python - "$PF/m2b.yaml" <<'PY' || fail "data settings / encoder"
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); d = c["data"]; e = c["model"]["model"]["init_args"]["encoder"]["init_args"]
want = {"feature_clip": {"charge_frac": 1.0}, "particle_min_pt": 0.6, "particle_max_abs_eta": 2.5, "input_dtype": "float32"}
bad = {k: d.get(k) for k, v in want.items() if d.get(k) != v}
print("  data:", {k: d.get(k) for k in want}, "| encoder bidir_mode:", e.get("bidir_mode"), "use_mem_eff_path:", e.get("use_mem_eff_path"),
      "| max_epochs:", c["trainer"]["max_epochs"], "| lrs:", c["model"]["lrs_config"])
ok = not bad and e.get("bidir_mode") == "split" and e.get("use_mem_eff_path") is False and c["trainer"]["max_epochs"] == 80
sys.exit(0 if ok else f"  mismatch: {bad}")
PY
python - <<'PY' || fail "param count"
import yaml
from hepattn.models.mamba_encoder import MambaEncoder
ia = dict(yaml.safe_load(open("src/hepattn/experiments/trackml/configs/filtering-mamba-split.yaml"))["model"]["model"]["init_args"]["encoder"]["init_args"]); ia["dim"] = 256
print(f"  M2b encoder params: {sum(p.numel() for p in MambaEncoder(**ia).parameters()):,d} (F3 attention filter encoder 4,217,088; M2 full 10,072,448)")
PY

if [ "$MODE" = cfg ]; then [ $FAIL = 0 ] && { echo "CFG PASS"; exit 0; } || { echo "CFG FAIL"; exit 1; }; fi  # CPU: checks (0)-(1) only

echo "== (2) real 80-epoch OneCycle, short epochs (20 train / 5 val batches), stop after 2 epochs by hepdiag, watchdog on"
export HEPDIAG_OUT=$PF/a/diag HEPDIAG_STOP_EPOCHS=2
gpu_mem_log "$PF/gpumem.csv"
run_watched "${RUN[@]}" "${M2B[@]}" --config "$WT/scripts/mamba/m2b_stopcheck.yaml" --trainer.default_root_dir="$PF/a" "${DIAG[@]}" || fail "short fit exit $?"
unset HEPDIAG_STOP_EPOCHS
"${RUN[@]}" "${M2B[@]}" --config "$WT/scripts/mamba/m2b_stopcheck.yaml" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$PF/m2b_short.yaml"
python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --cfg "$PF/m2b_short.yaml" --spe 20 --epochs "$HEPDIAG_OUT/epochs.csv" --min-steps 40 || fail "LR/finite check"
n_ep=$(($(wc -l < "$HEPDIAG_OUT/epochs.csv") - 1)); echo "  epochs completed: $n_ep (want 2)"; [ "$n_ep" = 2 ] || fail "stop-after-epochs callback"
ls "$PF"/a/*/ckpts/; ls "$PF"/a/*/ckpts/last.ckpt >/dev/null || fail "no last.ckpt"
[ "$(ls "$PF"/a/*/ckpts/epoch=*.ckpt | wc -l)" = 2 ] || fail "want 2 epoch checkpoints (top-3 of 2 epochs)"
echo "peak_gpu_mem_MiB (nvidia-smi, incl. cache)=$(gpu_mem_peak "$PF/gpumem.csv")"
[ $FAIL = 0 ] && echo "PREFLIGHT PASS" || { echo "PREFLIGHT FAIL"; exit 1; }
