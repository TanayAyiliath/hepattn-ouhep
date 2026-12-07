#!/bin/bash
# M4: Mamba tracking (split encoder, 5.04 M; approved 2026-12-05 by the M4-pre-split rule eff_dm 0.846 >= 0.80) with the
# benchmark's Run 0 tracking recipe: F3 filter eval h5, 1 GPU x 30 epochs, fp32 inputs, stall watchdog.
# use_mem_eff_path follows Item 1 (/scratch/tanay/mamba/cc1d/DECISION memeff=...; false if there is no decision).
# Required env: F3STEM = F3 filter eval h5 stem (…/epoch=XXX-val_loss=Y; _train_eval.h5 / _val_eval.h5 appended),
#               R0_CFG = the Run 0 tracking config (a1000's saved config + F3 h5; ~/research-log/run0_handoff.md), here our own
#                        copy made with the benchmark's make_run0_config.py: /scratch/tanay/mamba/M4/r0_ref.yaml
#               M4_CFG = R0_CFG with only encoder (split Mamba), name and input_dtype float32 changed (make_m4_config.py)
# eval also uses R0_CKPT (Run 0's best-by-val ckpt) for the encoder/decoder timing, else a1000's epoch-29 ckpt.
# Modes: pf | fit | resume | eval | cfgdiff (CPU: diff vs R0_SAVED, Run 0's saved config.yaml, once it exists).
#   chain: scripts/mamba/submit/m4.sh (pf -> fit -> resume [afternotok fit] -> eval [afterany fit,resume])
set -euo pipefail
MODE=$1
source "$WT/scripts/mamba/args.sh"; source "$WT/scripts/mamba/lib.sh"
export PYTHONPATH="$WT/scripts/mamba:$PYTHONPATH"
unset HEPDIAG_STOP_EPOCHS HEPDIAG_STOP_STEPS
: "${F3STEM:?F3STEM not set}"; : "${R0_CFG:?R0_CFG not set}"; : "${M4_CFG:?M4_CFG not set}"
D=/scratch/tanay/mamba/M4
MEMEFF=$(grep -o 'memeff=[a-z]*' /scratch/tanay/mamba/cc1d/DECISION 2>/dev/null | cut -d= -f2 || true); MEMEFF=${MEMEFF:-false}
HE=(--data.hit_eval_train=${F3STEM}_train_eval.h5 --data.hit_eval_val=${F3STEM}_val_eval.h5 --data.hit_eval_test=${F3STEM}_val_eval.h5)
M4=(--config "$M4_CFG")
R0=(--config "$R0_CFG")
RUN=(python "$EXP/run_tracking.py")
DIAG=(--trainer.callbacks+=mdiag.TrackDiag --trainer.callbacks+=mdiag.MemProbe)
A1000_CK=/ourdisk/hpc/ouhep/tanay/dont_archive/a1000/epoch=029-val_loss=0.36061.ckpt
FAIL=0; fail() { echo "CHECK FAIL: $*"; FAIL=1; }
echo "F3STEM=$F3STEM"; echo "R0_CFG=$R0_CFG"; echo "M4_CFG=$M4_CFG"; echo "use_mem_eff_path=$MEMEFF ($(cat /scratch/tanay/mamba/cc1d/DECISION 2>/dev/null || echo 'no Item 1 decision'))"
python -c "import causal_conv1d; print('causal_conv1d', causal_conv1d.__version__)" 2>/dev/null || echo "causal_conv1d not installed"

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
  echo "== (2) merged config vs the Run 0 config (only encoder, name, input_dtype [user: fp32] may differ)"
  "${RUN[@]}" fit "${M4[@]}" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$OUT/m4.yaml"
  "${RUN[@]}" fit "${R0[@]}" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$OUT/r0.yaml"
  python "$WT/scripts/mamba/cfgdiff.py" "$OUT/r0.yaml" "$OUT/m4.yaml" --allow data.input_dtype || fail "config diff vs Run 0"
  grep -E "hit_eval_(train|val|test)|hit_filter_threshold" "$OUT/m4.yaml"
  MEMEFF=$MEMEFF F3STEM=$F3STEM python - "$OUT/m4.yaml" <<'PY' || fail "M4 settings"
import os, sys, yaml
c = yaml.safe_load(open(sys.argv[1])); d = c["data"]; e = c["model"]["model"]["init_args"]["encoder"]["init_args"]
print("  devices", c["trainer"]["devices"], "| max_epochs", c["trainer"]["max_epochs"], "| precision", c["trainer"]["precision"],
      "| input_dtype", d.get("input_dtype"), "| feature_clip", d.get("feature_clip"), "| pT", d.get("particle_min_pt"), "| |eta|", d.get("particle_max_abs_eta"),
      "| thr", d.get("hit_filter_threshold"), "| hit_eval_train", d.get("hit_eval_train"), "| encoder", e.get("bidir_mode"), "mem_eff", e.get("use_mem_eff_path"))
f3 = os.environ["F3STEM"]
ok = (str(c["trainer"]["devices"]) == "1" and c["trainer"]["max_epochs"] == 30 and d.get("input_dtype") == "float32" and e.get("bidir_mode") == "split"
      and e.get("use_mem_eff_path") == (os.environ["MEMEFF"] == "true")
      and (d["hit_eval_train"], d["hit_eval_val"], d["hit_eval_test"]) == (f3 + "_train_eval.h5", f3 + "_val_eval.h5", f3 + "_val_eval.h5"))
sys.exit(0 if ok else "  M4 settings mismatch")
PY
}

# verify a resumed fit restored epoch, step and LR: ckpt epoch/global_step vs the first steps logged after the resume,
# and every resumed step's LR vs the OneCycle schedule (check_steps --cfg; the schedule is a function of global_step)
check_resume() {  # $1 ckpt, $2 diag dir, $3 merged config
  python - "$1" "$2/steps.csv" <<'PY' || fail "resume restore"
import csv, sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
rows = list(csv.DictReader(open(sys.argv[2])))
first = int(rows[0]["global_step"])
print(f"  ckpt epoch={ck['epoch']} global_step={ck['global_step']} | first resumed step logged={first} (want {ck['global_step'] + 1})")
sys.exit(0 if first == ck["global_step"] + 1 else "  step not restored")
PY
  python "$WT/scripts/mamba/check_steps.py" "$2/steps.csv" --cfg "$3" --epochs "$2/epochs.csv" || fail "resumed LR/finite check"
}

case $MODE in
pf)
  OUT=$D/preflight_$SLURM_JOB_ID; mkdir -p "$OUT"; gpu_mem_log "$OUT/gpumem.csv"
  K="split and not memeff1"; [ "$MEMEFF" = true ] && K="split"
  echo "== (0) unit tests (gate: $K)"; pytest -q tests/models/test_mamba_encoder.py -k "$K" || { echo "UNIT TESTS FAIL"; exit 1; }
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
  echo "fit exit=$rc wall_s=$(( $(date +%s) - T0 ))"; [ $rc = 0 ] && touch "$OUT/FIT_DONE"; exit $rc
  ;;
resume)  # runs only if the fit failed (afternotok): hang (watchdog), crash or time limit. Once.
  OUT=$D/fit; [ -e "$OUT/FIT_DONE" ] && { echo "fit already done"; exit 0; }
  [ -e "$OUT/diag_r1" ] && { echo "FATAL: already resumed once (second failure -> stop this item)"; exit 1; }
  CK=$(ls "$OUT"/*/ckpts/last.ckpt 2>/dev/null | tail -1); [ -n "$CK" ] || { echo "FATAL: no last.ckpt to resume from"; exit 1; }
  echo "watchdog marker: $(ls "$OUT"/diag/WATCHDOG_KILLED 2>/dev/null || echo none) | resuming from $CK"
  gpu_mem_log "$OUT/gpumem_r1.csv"
  export HEPDIAG_OUT=$OUT/diag_r1 MEMPROBE_OUT=$OUT/mem_r1
  "${RUN[@]}" fit "${M4[@]}" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$OUT/m4_r1.yaml"
  date; T0=$(date +%s); rc=0; run_watched "${RUN[@]}" fit "${M4[@]}" --trainer.default_root_dir="$OUT" "${DIAG[@]}" --ckpt_path "$CK" || rc=$?; date
  echo "resume exit=$rc wall_s=$(( $(date +%s) - T0 ))"
  check_resume "$CK" "$HEPDIAG_OUT" "$OUT/m4_r1.yaml"
  [ $rc = 0 ] && touch "$OUT/FIT_DONE"; [ $rc = 0 ] || exit $rc
  ;;
eval)
  FIT=$D/fit; [ -e "$FIT/FIT_DONE" ] || { echo "FATAL: fit did not finish (no FIT_DONE)"; exit 1; }
  CK=$(best_ckpt "$FIT"); RD=$(dirname "$(dirname "$CK")"); CFG=$RD/config.yaml
  echo "best-by-val ckpt (selected on val loss, the same 354 val events as the eval): $CK"; ls "$FIT"/*/ckpts/
  OUTH5=${CK%.ckpt}_val_eval.h5; [ -e "$OUTH5" ] && { echo "FATAL: $OUTH5 exists"; exit 1; }
  export HEPDIAG_OUT=$TMPDIR/hd_$SLURM_JOB_ID MEMPROBE_OUT=$RD/mem_test
  gpu_mem_log "$RD/gpumem_test.csv"
  date; T0=$(date +%s); rc=0; (cd "$EXP" && python "$EXP/run_tracking.py" test --config "$CFG" --ckpt_path "$CK" --trainer.devices=1) || rc=$?; date
  echo "test exit=$rc wall_s=$(( $(date +%s) - T0 ))"; [ $rc -ne 0 ] && exit $rc
  python -c "import h5py,sys; print('eval h5 events:', len(h5py.File(sys.argv[1]).keys()))" "$OUTH5"
  python /scratch/tanay/run00/metrics.py --filter "${F3STEM}_val_eval.h5" --track "$OUTH5" | tee "$RD/metrics_m4.txt"
  python /scratch/tanay/run00/metrics_pt.py --track "$OUTH5" | tee "$RD/metrics_pt_m4.txt"
  echo "== max_memory_allocated (MemProbe): fit / test"; tail -n 2 "$FIT"/mem/mem_rank0.csv "$RD"/mem_test/mem_rank0.csv 2>/dev/null || true
  echo "== encoder/decoder timing (same job, same GPU, all on the F3 filter's hits)"
  REF=a1000="$A1000_CK"; [ -n "${R0_CKPT:-}" ] && [ -f "$R0_CKPT" ] && REF=r0="$R0_CKPT"
  export ENCDEC_HE="${HE[*]}"
  bash "$WT/scripts/mamba/encdec_time.sh" m4="$CK" "$REF" || fail "encdec timing"
  ;;
cfgdiff)  # CPU: diff against Run 0's real saved config.yaml (R0_SAVED) once it exists; log every difference
  : "${R0_SAVED:?}"; OUT=$D/cfgdiff_$SLURM_JOB_ID; mkdir -p "$OUT"
  "${RUN[@]}" fit "${M4[@]}" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$OUT/m4.yaml"
  python "$WT/scripts/mamba/cfgdiff.py" "$R0_SAVED" "$OUT/m4.yaml" --allow data.input_dtype,trainer.default_root_dir,trainer.logger.init_args.offline_directory || fail "config diff vs Run 0's saved config (see the BAD lines; the 2 diag callbacks are expected)"
  ;;
*) echo "usage: m4.sh pf|fit|resume|eval|cfgdiff"; exit 2;;
esac
[ $FAIL = 0 ] && echo "M4 $MODE PASS" || { echo "M4 $MODE FAIL"; exit 1; }
