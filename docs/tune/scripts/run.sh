#!/bin/bash
# Track S run (tune SPEC.md): run.sh pf|fit|resume|gate|eval <S1..S5> <seed>. Runs inside tune_job.sbatch
# (code = ~/hepattn-tune, branch mamba-tune). Base = tracking-cmp-B.yaml (cmpB_s<seed>), the cell's keys overridden,
# lrs_config.stop_after_epochs 10 (30-epoch OneCycle kept, fit stops after epoch index 9).
#   pf     : config gate vs cmpB_s<seed>/merged_fit.yaml; full-schedule LR check (CPU) vs cmpB's logged LR x mult;
#            2-GPU fit 1 epoch x 20 train / 5 val batches with lrs_config.total_steps 21240 (so steps 1..20 follow the
#            real schedule) and max_epochs 2 + stop_after_epochs 1 (proves the stop key ends the fit after 1 epoch);
#            finite loss, logged LR vs schedule, ckpt / steps.csv / losses.csv written.
#   fit    : the screening fit under the stall watchdog (45 min until the first epoch ends, then 20 min); FIT_DONE.
#   resume : from the newest last.ckpt (max 2: diag_r1, diag_r2); epoch / step / LR verified (restore_check.py).
#   eval   : 1 GPU, epoch-9 checkpoint (= after 10 epochs), 354 val events, cmp pinned metrics.py (old metric).
# Outputs /ourdisk/hpc/ouhep/tanay/dont_archive/tune/<run>/. Inputs read in place (no staging). No bare `wait`.
set -euo pipefail
MODE=$1 CELL=$2 SEED=$3
unset CC CXX  # compiler variables: never set them (labels use CMP_CC)
CMP_CC=${CMP_CC:-cc-mamba}
RUN=tune${CELL}_s${SEED}
CMPD=${CMPD:-$HOME/research-log/tune} CMP=${CMP:-/ourdisk/hpc/ouhep/tanay/dont_archive/tune}
WT=${WT:-$HOME/hepattn-tune}
EXP=$WT/src/hepattn/experiments/trackml
D=$CMP/$RUN
REFD=/ourdisk/hpc/ouhep/tanay/dont_archive/cmp/cmpB_s$SEED
REFCFG=$REFD/merged_fit.yaml REFSTEPS=$REFD/diag/steps.csv
mkdir -p "$D"
export PYTHONPATH="$WT/src:$WT/scripts/mamba:${PYTHONPATH:-}"
source "$WT/scripts/mamba/lib.sh"  # gpu_mem_log, gpu_mem_peak
export WD_STALL=1200 WD_STALL_FIRST=${WD_STALL_FIRST:-2700}
# run_watched (as ~/research-log/cmp/run.sh): stall limit WD_STALL_FIRST until the segment's first epoch has ended, then
# WD_STALL; kill (TERM, KILL after 60 s) when $HEPDIAG_OUT/steps.csv is not modified for the limit; returns 124.
# It waits on explicit pids only (a bare `wait` once hung on the nvidia-smi logger).
run_watched() {
  local f=$HEPDIAG_OUT/steps.csv ep=$HEPDIAG_OUT/epochs.csv mark=$HEPDIAG_OUT/WATCHDOG_KILLED t0 pid wp rc=0
  mkdir -p "$HEPDIAG_OUT"; rm -f "$mark"; t0=$(date +%s)
  echo "watchdog: stall ${WD_STALL_FIRST} s until the first epoch ends, then ${WD_STALL} s, on $f (start grace ${WD_START:-2400} s)"
  "$@" & pid=$!
  ( first=1
    while kill -0 $pid 2>/dev/null; do
      sleep 60; now=$(date +%s)
      if [ $first = 1 ] && [ -f "$ep" ] && [ "$(wc -l < "$ep")" -ge 2 ]; then first=0; echo "watchdog $(date '+%F %T'): first epoch done -> stall limit ${WD_STALL} s"; fi
      lim=$WD_STALL; [ $first = 1 ] && lim=$WD_STALL_FIRST
      if [ -f "$f" ]; then age=$((now - $(stat -c %Y "$f"))); [ $age -gt $lim ] || continue; msg="$f not modified for ${age} s (limit $lim)"
      elif [ $((now - t0)) -gt ${WD_START:-2400} ]; then msg="no $f after $((now - t0)) s"
      else continue; fi
      echo "WATCHDOG $(date): $msg -> killing the fit"; touch "$mark"; kill -TERM $pid; sleep 60; kill -KILL $pid 2>/dev/null; exit 0
    done ) & wp=$!
  wait $pid || rc=$?
  kill $wp 2>/dev/null || true; wait $wp 2>/dev/null || true
  [ -f "$mark" ] && { echo "fit killed by watchdog (stall)"; rc=124; }
  return $rc
}
PY=(python "$EXP/run_tracking.py")
DIAG=(--trainer.callbacks+=mdiag.TrackDiag --trainer.callbacks+=mdiag.MemProbe --trainer.callbacks+=cmpstage.StageLog
      --trainer.callbacks+=tunediag.LossCSV)
# the cell's lrs_config (full dict: jsonargparse replaces a dict value as a whole), from cmpB_s<seed>'s resolved config
lrs_json() {  # $1 extra JSON keys (e.g. '"total_steps": 21240')
  python - "$CELL" "$REFCFG" "$1" <<'PY'
import json, sys, yaml
cell, ref, extra = sys.argv[1], sys.argv[2], sys.argv[3]
mult, pfac = {"S1": (2, 1), "S2": (4, 1), "S3": (1, 1), "S4": (2, 1), "S5": (1, 0.5)}[cell]
l = dict(yaml.safe_load(open(ref))["model"]["lrs_config"])
for k in ("initial", "max", "end"):
    l[k] = float(l[k]) * mult
l["pct_start"] = float(l["pct_start"]) * pfac
l["stop_after_epochs"] = 10
if extra:
    l.update(json.loads("{" + extra + "}"))
print(json.dumps(l))
PY
}
UNMASK=false; [[ $CELL =~ ^S[34]$ ]] && UNMASK=true
# The cell's overrides go into a YAML file passed with --config: OSCER's srun wrapper re-splits arguments on whitespace,
# so an inline JSON dict (--model.lrs_config={"initial": ...}) reached the ranks as "{initial:" (tuneS1_s42 pf 36836385).
args_for() {  # $1 extra lrs JSON keys ('' for the fit; pf adds total_steps / stop_after_epochs)
  local tag=fit; [ -n "${1:-}" ] && tag=pf
  CELLCFG=$D/cell_${tag}_${SLURM_JOB_ID:-local}.yaml
  python - "$(lrs_json "${1:-}")" "$UNMASK" > "$CELLCFG" <<'PY'
import json, sys, yaml
lrs, unmask = json.loads(sys.argv[1]), sys.argv[2] == "true"
print("# Track S cell overrides (run.sh args_for), merged after tracking-cmp-B.yaml")
print(yaml.safe_dump({"model": {"lrs_config": lrs, "model": {"init_args": {"decoder": {"init_args": {"unmask_all_false": unmask}}}}}}, sort_keys=False))
PY
  ARGS=(--config "$EXP/configs/tracking-cmp-B.yaml" --config "$CELLCFG" --seed_everything="$SEED" --name="$RUN"
        --trainer.default_root_dir="$D" --trainer.logger.init_args.offline_directory="$D")
  for x in "${ARGS[@]}"; do [[ $x =~ [[:space:]] ]] && { echo "FATAL: argument with whitespace (srun re-splits): $x"; exit 1; }; done
  return 0
}
SPE=708
FAIL=0; fail() { echo "CHECK FAIL: $*"; FAIL=1; }
node() { hostname -s; }
status() { echo "$(date '+%F %H:%M') | ${SLURM_JOB_ID:-} | $RUN | $MODE | $* | node $(node)" >> "$CMPD/STATUS.md"; }
ts() { echo "[$(date '+%F %T')] STAGE $*"; }
[[ $CELL =~ ^S[1-5]$ ]] || { echo "cell must be S1..S5"; exit 2; }
[ -s "$REFCFG" ] && [ -s "$REFSTEPS" ] || { echo "FATAL: no cmpB_s$SEED reference ($REFCFG, $REFSTEPS)"; exit 1; }

gate() {  # $1 out dir: the fit's resolved config -> gate.py vs cmpB_s<seed> -> full-schedule LR check
  args_for ""
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" --print_config > "$1/merged_fit_gate.yaml"
  python "$CMPD/gate.py" "$CELL" "$1/merged_fit_gate.yaml" "$REFCFG" | tee "$1/gate.txt" || fail "config gate"
  python "$CMPD/sched_check.py" "$CELL" "$1/merged_fit_gate.yaml" "$REFSTEPS" | tee "$1/sched.txt" || fail "LR schedule check"
}

hang_log() {  # $1 diag dir, $2 segment
  local last; last=$(tail -1 "$1/steps.csv" 2>/dev/null | cut -d, -f1-3)
  echo "| $(date '+%F %H:%M') | $RUN | $2 | job ${SLURM_JOB_ID:-} | node $(node) | last logged global_step,epoch,batch = $last |" >> "$CMPD/HANGS.md"
  grep -o 'node c[0-9]*' "$CMPD/HANGS.md" | sort | uniq -c | awk '$1 >= 2 {print $3}' | sort -u > "$CMPD/EXCLUDE_NODES"
  [ -s "$CMPD/EXCLUDE_NODES" ] && status "EXCLUDE_NODES now: $(paste -sd, "$CMPD/EXCLUDE_NODES")"
  return 0
}

echo "$(date '+%F %T') $MODE job ${SLURM_JOB_ID:-} node $(node) gpus ${CUDA_VISIBLE_DEVICES:-none} commit $(git -C "$WT" rev-parse HEAD) dirty $(git -C "$WT" status --porcelain --untracked-files=no | wc -l)" >> "$D/JOBS"
case $MODE in
gate)
  O=$D/gate_${SLURM_JOB_ID:-local}; mkdir -p "$O"; gate "$O"
  ;;
pf)
  status "pf started"
  O=$D/pf_$SLURM_JOB_ID; mkdir -p "$O"; gpu_mem_log "$O/gpumem.csv"
  ts "pf start on $(node)"
  ts "unit tests"; pytest -q "$WT/tests/models/test_mamba_encoder.py" -k "split and not memeff1" || fail "unit tests"
  ts "config gate + full-schedule LR check"; gate "$O"
  args_for '"total_steps": 21240, "stop_after_epochs": 1'
  SHORT=(--trainer.max_epochs=2 --trainer.limit_train_batches=20 --trainer.limit_val_batches=5
         --trainer.default_root_dir="$O" --trainer.logger.init_args.offline_directory="$O")
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" "${SHORT[@]}" --print_config > "$O/pf_merged.yaml"
  export HEPDIAG_OUT=$O/diag MEMPROBE_OUT=$O/mem
  ts "launch 2-rank pf fit (srun)"
  run_watched srun "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" "${SHORT[@]}" || fail "fit exit $?"
  ts "pf fit ended"
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --epochs "$HEPDIAG_OUT/epochs.csv" --min-steps 20 || fail "finite check"
  python "$CMPD/sched_check.py" "$CELL" "$O/pf_merged.yaml" "$REFSTEPS" --steps "$HEPDIAG_OUT/steps.csv" --total 21240 || fail "pf logged LR"
  n_ep=$(($(wc -l < "$HEPDIAG_OUT/epochs.csv") - 1)); max_ep=$(awk -F, 'NR>1{print $2}' "$HEPDIAG_OUT/steps.csv" | sort -n | tail -1)
  echo "stop_after_epochs=1 with max_epochs=2: epochs validated=$n_ep, max train epoch=$max_ep"
  [ "$n_ep" = 1 ] && [ "$max_ep" = 0 ] || fail "stop_after_epochs did not stop after 1 epoch"
  ls "$O"/*/ckpts/*.ckpt || fail "no ckpt"
  LC=$(ls "$O"/*/losses.csv 2>/dev/null | head -1)
  [ -s "$LC" ] && echo "losses.csv: $LC ($(wc -l < "$LC") rows; keys: $(cut -d, -f4 "$LC" | sort -u | grep -c .))" || fail "no losses.csv next to the ckpt dir"
  echo "peak_gpu_mem_MiB(nvidia-smi, max over GPUs)=$(gpu_mem_peak "$O/gpumem.csv")"
  ;;
fit)
  [ -e "$D/diag" ] && { echo "FATAL: $D/diag exists (fit already started; use resume)"; exit 1; }
  status "fit started"
  O=$D/gate_fit_$SLURM_JOB_ID; mkdir -p "$O"; gate "$O"; [ $FAIL = 0 ] || { status "fit ABORTED: gate"; exit 1; }
  gpu_mem_log "$D/gpumem_fit.csv"
  args_for ""
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" --print_config > "$D/merged_fit.yaml"
  export HEPDIAG_OUT=$D/diag MEMPROBE_OUT=$D/mem
  ts "launch 2-rank fit (srun)"; T0=$(date +%s); rc=0; run_watched srun "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" || rc=$?; date
  echo "$(( $(date +%s) - T0 )) s fit job $SLURM_JOB_ID node $(node) exit $rc" > "$D/WALL_fit"
  [ $rc = 124 ] && hang_log "$HEPDIAG_OUT" fit
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --epochs "$HEPDIAG_OUT/epochs.csv" || fail "finite check"
  python "$CMPD/sched_check.py" "$CELL" "$D/merged_fit.yaml" "$REFSTEPS" --steps "$HEPDIAG_OUT/steps.csv" || fail "LR check"
  if [ $rc = 0 ] && [ $FAIL = 0 ]; then touch "$D/FIT_DONE"; status "fit done"; else status "fit FAILED rc=$rc (resume chain next)"; fi
  [ $rc = 0 ] || exit $rc
  ;;
resume)
  [ -e "$D/FIT_DONE" ] && { echo "fit already done"; exit 0; }
  if [ ! -e "$D/diag_r1" ]; then SEG=r1; elif [ ! -e "$D/diag_r2" ]; then SEG=r2; else echo "FATAL: 2 resumes used"; exit 1; fi
  CK=$(ls -t "$D"/*/ckpts/last.ckpt 2>/dev/null | head -1); [ -n "$CK" ] || { echo "FATAL: no last.ckpt"; exit 1; }
  status "resume $SEG started from $CK"
  gpu_mem_log "$D/gpumem_$SEG.csv"
  args_for ""
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" --print_config > "$D/merged_$SEG.yaml"
  export HEPDIAG_OUT=$D/diag_$SEG MEMPROBE_OUT=$D/mem_$SEG
  ts "launch 2-rank resume $SEG (srun)"; T0=$(date +%s); rc=0
  run_watched srun "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" --ckpt_path "$CK" || rc=$?; date
  echo "$(( $(date +%s) - T0 )) s resume $SEG job $SLURM_JOB_ID node $(node) exit $rc" > "$D/WALL_$SEG"
  [ $rc = 124 ] && hang_log "$HEPDIAG_OUT" "$SEG"
  python "$CMPD/restore_check.py" "$CK" "$HEPDIAG_OUT/steps.csv" "$D/merged_$SEG.yaml" || fail "restore check (epoch/step/LR)"
  python "$CMPD/sched_check.py" "$CELL" "$D/merged_$SEG.yaml" "$REFSTEPS" --steps "$HEPDIAG_OUT/steps.csv" || fail "LR check"
  if [ $rc = 0 ] && [ $FAIL = 0 ]; then touch "$D/FIT_DONE"; status "resume $SEG done, fit complete"; else status "resume $SEG FAILED rc=$rc"; fi
  [ $rc = 0 ] || exit $rc
  ;;
eval)
  [ -e "$D/FIT_DONE" ] || { status "eval skipped: no FIT_DONE"; exit 1; }
  status "eval started"
  CK=$(ls "$D"/*/ckpts/epoch=009-*.ckpt 2>/dev/null | head -1)
  [ -n "$CK" ] || CK=$(ls -t "$D"/*/ckpts/last.ckpt | head -1)
  python -c "import torch,sys; c=torch.load(sys.argv[1],map_location='cpu',weights_only=False); print('eval ckpt epoch',c['epoch'],'step',c['global_step']); sys.exit(c['epoch']!=9)" "$CK" || { status "eval FAILED: ckpt is not epoch 9"; exit 1; }
  RD=$(dirname "$(dirname "$CK")"); CFG=$RD/config.yaml
  OUTH5=$D/eval_ep10_val.h5; [ -e "$OUTH5" ] && { echo "FATAL: $OUTH5 exists"; exit 1; }
  F3=/ourdisk/hpc/ouhep/tanay/dont_archive/F3/epoch=050-val_loss=0.10989
  T0=$(date +%s)
  (cd "$EXP" && python "$EXP/run_tracking.py" test --config "$CFG" --ckpt_path "$CK" --trainer.devices=1) || { status "eval FAILED (test)"; exit 1; }
  H=${CK%.ckpt}_val_eval.h5; [ -e "$H" ] || H=$(ls -t "$RD"/ckpts/*_eval.h5 | head -1); mv "$H" "$OUTH5"
  python -c "import h5py,sys; n=len(h5py.File(sys.argv[1]).keys()); print('eval h5 events:', n); sys.exit(n != 354)" "$OUTH5"
  python ~/research-log/cmp/pinned/metrics.py --filter "${F3}_val_eval.h5" --track "$OUTH5" | tee "$D/metrics_ep10.txt"
  python ~/research-log/cmp/eval_extra.py --run "$RUN" --track "$OUTH5" --ckpt "$CK" --rundir "$D" --metrics-txt "$D/metrics_ep10.txt" --out "$D/eval_extra.json"
  echo "$(( $(date +%s) - T0 )) s eval job $SLURM_JOB_ID node $(node)" > "$D/WALL_eval"
  python "$CMPD/run_json.py" "$RUN" || fail "run json"
  status "eval done: $(grep -o 'eff_dm=[0-9.]*' "$D/metrics_ep10.txt" | head -1)"
  ;;
*) echo "usage: run.sh pf|fit|resume|gate|eval S1..S5 SEED"; exit 2 ;;
esac
[ $FAIL = 0 ] && { echo "TUNE $MODE $RUN PASS"; [ "$MODE" = pf ] && status "pf PASS"; exit 0; } || { echo "TUNE $MODE $RUN FAIL"; status "$MODE FAIL"; exit 1; }
