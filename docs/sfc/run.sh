#!/bin/bash
# sfc run (SPEC.md): run.sh gate|pffit|resume|eval <E0..E4|M0|M1> <seed>
#   gate  : login node, BEFORE sbatch (submit_run.sh): override YAML (make_cfg.py) -> resolved fit config -> gate.py vs the
#           matching cmp run (cmpA_s<seed> / cmpB_s<seed>) and vs the arch baseline (E0 / M0, same seed) -> full LR check.
#           Saves configs/<run>.yaml + configs/<run>_eval.yaml (sha256 in STATUS.md) and <run>/GATE_OK.
#   pffit : ONE 1-GPU allocation: unit-test pass for this code tree; resolved config == saved config; 20-step pre-flight
#           (5 val batches, real schedule via total_steps 42480, stop key exercised); only if it passes, the fit
#           (10 of 30 OneCycle epochs) under the stall watchdog (45 min until the first epoch ends, then 20 min).
#   resume: from the newest last.ckpt (max 2: diag_r1, diag_r2); epoch / step / LR verified (cmp restore_check.py).
#   eval  : 1 GPU, epoch-9 ckpt (= after 10 epochs), 354 val events, cmp pinned metrics.py / metrics_pt.py / eval_extra.py.
# Outputs /ourdisk/hpc/ouhep/tanay/dont_archive/sfc/<run>/. Inputs read in place (no staging). No bare `wait`.
set -euo pipefail
MODE=$1 RID=$2 SEED=$3
unset CC CXX  # compiler variables: never set them (labels use CMP_CC)
CMP_CC=${CMP_CC:-cc-sfc}
RUN=sfc${RID}_s${SEED}
SFCD=${SFCD:-$HOME/research-log/sfc} SFC=${SFC:-/ourdisk/hpc/ouhep/tanay/dont_archive/sfc}
WT=${WT:-$HOME/hepattn-sfc}
EXP=$WT/src/hepattn/experiments/trackml
D=$SFC/$RUN
case $RID in E[0-4]) ARCH=A; BASE_RID=E0 ;; M[01]) ARCH=B; BASE_RID=M0 ;; *) echo "run id must be E0..E4, M0, M1"; exit 2 ;; esac
BASECFG=$EXP/configs/tracking-cmp-$ARCH.yaml
REFCFG=/ourdisk/hpc/ouhep/tanay/dont_archive/cmp/cmp${ARCH}_s$SEED/merged_fit.yaml
SPE=1416 TOTAL=42480
mkdir -p "$D" "$SFCD/configs"
export PYTHONPATH="$WT/src:$WT/scripts/mamba:${PYTHONPATH:-}"
source "$WT/scripts/mamba/lib.sh"  # gpu_mem_log, gpu_mem_peak
export WD_STALL=1200 WD_STALL_FIRST=${WD_STALL_FIRST:-2700}
run_watched() {  # as ~/research-log/tune/run.sh: stall limit WD_STALL_FIRST until the first epoch ends, then WD_STALL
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
keep_epochs() {  # copy each completed epoch's last.ckpt to $D/keep/epoch=NNN.ckpt (T 2026-12-12: a ckpt every epoch; top_k stays 3)
  local m=$D/keep/.seen; mkdir -p "$D/keep"; touch -d @0 "$m" 2>/dev/null || touch "$m"
  while :; do
    for f in $(find "$D" -path "$D/pf_*" -prune -o -path "*/ckpts/last.ckpt" -newer "$m" -mmin +1 -print 2>/dev/null); do
      cp "$f" "$D/keep/.tmp.ckpt" && e=$(python -c "import torch,sys; print('%03d' % torch.load(sys.argv[1],map_location='cpu',weights_only=False)['epoch'])" "$D/keep/.tmp.ckpt") \
        && { [ -e "$D/keep/epoch=$e.ckpt" ] || { mv "$D/keep/.tmp.ckpt" "$D/keep/epoch=$e.ckpt"; echo "keep_epochs $(date '+%F %T'): epoch $e"; }; }
      rm -f "$D/keep/.tmp.ckpt"; touch -r "$f" "$m"
    done
    [ "${1:-}" = once ] && return 0; sleep 120
  done
}
PY=(python "$EXP/run_tracking.py")
DIAG=(--trainer.callbacks+=mdiag.TrackDiag --trainer.callbacks+=mdiag.MemProbe --trainer.callbacks+=cmpstage.StageLog
      --trainer.callbacks+=tunediag.LossCSV)
OVR=$D/override.yaml
args_for() {  # $1 = '' (fit) or 'pf' (adds a second override with total_steps / stop_after_epochs 1)
  python "$SFCD/make_cfg.py" "$RID" "$BASECFG" > "$OVR"
  ARGS=(--config "$BASECFG" --config "$OVR" --seed_everything="$SEED" --name="$RUN"
        --trainer.default_root_dir="$D" --trainer.logger.init_args.offline_directory="$D")
  if [ "${1:-}" = pf ]; then
    python - "$OVR" > "$D/override_pf.yaml" <<'PY'
import sys, yaml
o = yaml.safe_load(open(sys.argv[1])); l = o["model"]["lrs_config"]; l["total_steps"] = 42480; l["stop_after_epochs"] = 1
print("# pre-flight only: real schedule length, stop after 1 epoch"); print(yaml.safe_dump({"model": {"lrs_config": l}}, sort_keys=False))
PY
    ARGS+=(--config "$D/override_pf.yaml")
  fi
  for x in "${ARGS[@]}"; do [[ $x =~ [[:space:]] ]] && { echo "FATAL: argument with whitespace (srun re-splits): $x"; exit 1; }; done
  return 0
}
FAIL=0; fail() { echo "CHECK FAIL: $*"; FAIL=1; }
node() { hostname -s; }
tree_id() { git -C "$WT" rev-parse "${1:-HEAD}:src" "${1:-HEAD}:tests" "${1:-HEAD}:scripts" | sha256sum | cut -c1-16; }
status() { echo "$(date '+%F %H:%M') | $CMP_CC | ${SLURM_JOB_ID:--} | $RUN | $MODE: $* | node $(node) gpu ${SFC_GPU_NAME:--}" >> "$SFCD/STATUS.md"; }
ts() { echo "[$(date '+%F %T')] STAGE $*"; }
SAVED=$SFCD/configs/$RUN.yaml SAVED_EVAL=$SFCD/configs/${RUN}_eval.yaml
sha() { sha256sum < "$1" | cut -c1-64; }
[ -s "$REFCFG" ] || { echo "FATAL: no cmp reference $REFCFG"; exit 1; }

hang_log() {
  local last; last=$(tail -1 "$1/steps.csv" 2>/dev/null | cut -d, -f1-3)
  echo "| $(date '+%F %H:%M') | $RUN | $2 | job ${SLURM_JOB_ID:-} | node $(node) | gpu ${SFC_GPU_NAME:-} | last global_step,epoch,batch = $last |" >> "$SFCD/HANGS.md"
  grep -o 'node c[0-9]*' "$SFCD/HANGS.md" | sort | uniq -c | awk '$1 >= 2 {print $3}' | sort -u > "$SFCD/EXCLUDE_NODES"
  [ -s "$SFCD/EXCLUDE_NODES" ] && status "EXCLUDE_NODES now: $(paste -sd, "$SFCD/EXCLUDE_NODES")"
  return 0
}

echo "$(date '+%F %T') $MODE job ${SLURM_JOB_ID:-} node $(node) gpu '${SFC_GPU_NAME:-}' commit $(git -C "$WT" rev-parse HEAD)" >> "$D/JOBS"
case $MODE in
gate)
  O=$D/gate_login_$(date +%Y%m%d-%H%M%S); mkdir -p "$O"; T0=$(date +%s)
  args_for ""
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" --print_config > "$O/merged_fit_gate.yaml"
  BASEARG=()
  if [ "$RID" != "$BASE_RID" ]; then  # the arch baseline's resolved config at this seed (its own override, its own paths)
    ( RID=$BASE_RID; python "$SFCD/make_cfg.py" "$BASE_RID" "$BASECFG" > "$O/override_base.yaml"
      "${PY[@]}" fit --config "$BASECFG" --config "$O/override_base.yaml" --seed_everything="$SEED" --name="sfc${BASE_RID}_s$SEED" \
        --trainer.default_root_dir="$SFC/sfc${BASE_RID}_s$SEED" --trainer.logger.init_args.offline_directory="$SFC/sfc${BASE_RID}_s$SEED" \
        "${DIAG[@]}" --print_config > "$O/merged_base.yaml" )
    BASEARG=("$O/merged_base.yaml")
  fi
  python "$SFCD/gate.py" "$RID" "$O/merged_fit_gate.yaml" "$REFCFG" "${BASEARG[@]}" | tee "$O/gate.txt" || fail "config gate"
  # full LR schedule: rebuild the 42,480-step OneCycle on CPU and compare with the formula at every step (synthetic steps)
  python - "$O/merged_fit_gate.yaml" "$O/sched.csv" <<'PY' || fail "schedule rebuild"
import sys, yaml, torch
from lion_pytorch import Lion
c = yaml.safe_load(open(sys.argv[1])); l = c["model"]["lrs_config"]; T = c["trainer"]["max_epochs"] * 1416
p = torch.nn.Parameter(torch.zeros(1)); opt = Lion([p], lr=float(l["initial"]), weight_decay=float(l["weight_decay"]))
s = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(l["max"]), total_steps=T, div_factor=float(l["max"]) / float(l["initial"]),
                                        final_div_factor=float(l["initial"]) / float(l["end"]), pct_start=float(l["pct_start"]))
with open(sys.argv[2], "w") as f:
    f.write("global_step,epoch,batch_idx,lr,loss,grad_norm,grad_finite,t_s\n")
    for i in range(T):
        f.write(f"{i + 1},{i // 1416},{i % 1416},{opt.param_groups[0]['lr']!r},0,0,1,0\n"); opt.step(); s.step()
print(f"rebuilt torch OneCycleLR: {T} steps, stop_after_epochs {l.get('stop_after_epochs')}")
PY
  python "$SFCD/lrcheck.py" "$O/merged_fit_gate.yaml" "$O/sched.csv" --spe $SPE | tee "$O/lr.txt" || fail "LR schedule check"
  if [ $FAIL = 0 ]; then
    cp "$O/merged_fit_gate.yaml" "$SAVED"
    "${PY[@]}" test --config "$SAVED" --trainer.devices=1 --print_config > "$SAVED_EVAL"
    echo "$(sha "$SAVED") $(tree_id) $O $(date '+%F %T')" > "$D/GATE_OK"
    echo "$(date '+%F %H:%M') | $CMP_CC | - | $RUN | config saved: configs/$RUN.yaml sha256 $(sha "$SAVED"); configs/${RUN}_eval.yaml sha256 $(sha "$SAVED_EVAL") | login | gate + LR PASS" >> "$SFCD/STATUS.md"
    echo "gate + LR check PASS in $(( $(date +%s) - T0 )) s; saved $SAVED ($(sha "$SAVED")) and $SAVED_EVAL"
  else rm -f "$D/GATE_OK"; fi
  ;;
pffit)
  status "pffit started"
  [ -e "$D/diag" ] && { echo "FATAL: $D/diag exists (fit already started; use resume)"; exit 1; }
  ts "pffit start on $(node)"
  ok_tree=""; for f in "$SFCD"/UNITTEST/*.ok; do [ -e "$f" ] || continue; c=$(basename "$f" .ok); [ "$(tree_id "$c")" = "$(tree_id)" ] && ok_tree=$c; done
  [ -n "$ok_tree" ] || { touch "$D/PF_FAILED"; status "ABORT: no unit-test pass for this code tree"; exit 1; }
  echo "unit tests: PASS recorded for commit $ok_tree (same src/tests/scripts tree as HEAD)"
  [ -s "$D/GATE_OK" ] && [ -s "$SAVED" ] || { touch "$D/PF_FAILED"; status "ABORT: no GATE_OK / saved config"; exit 1; }
  args_for ""
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" --print_config > "$D/merged_fit.yaml"
  read -r gsha gtree _ < "$D/GATE_OK"
  [ "$(sha "$D/merged_fit.yaml")" = "$gsha" ] && [ "$(sha "$SAVED")" = "$gsha" ] && [ "$(tree_id)" = "$gtree" ] \
    || { touch "$D/PF_FAILED"; status "ABORT: resolved config / code tree != gated + saved"; echo "FATAL: config/tree mismatch"; diff "$D/merged_fit.yaml" "$SAVED" | head; exit 1; }
  echo "resolved config identical to the saved, gated one ($gsha)"
  # --- pre-flight
  O=$D/pf_$SLURM_JOB_ID; mkdir -p "$O"; gpu_mem_log "$O/gpumem.csv"
  args_for pf
  SHORT=(--trainer.max_epochs=2 --trainer.limit_train_batches=20 --trainer.limit_val_batches=5
         --trainer.default_root_dir="$O" --trainer.logger.init_args.offline_directory="$O")
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" "${SHORT[@]}" --print_config > "$O/pf_merged.yaml"
  export HEPDIAG_OUT=$O/diag MEMPROBE_OUT=$O/mem
  ts "launch pre-flight"
  run_watched srun "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" "${SHORT[@]}" || fail "pf fit exit"
  ts "pre-flight ended"
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --epochs "$HEPDIAG_OUT/epochs.csv" --min-steps 20 || fail "finite check"
  python "$SFCD/lrcheck.py" "$O/pf_merged.yaml" "$HEPDIAG_OUT/steps.csv" --total $TOTAL || fail "pf logged LR"
  n_ep=$(($(wc -l < "$HEPDIAG_OUT/epochs.csv") - 1)); max_ep=$(awk -F, 'NR>1{print $2}' "$HEPDIAG_OUT/steps.csv" | sort -n | tail -1)
  echo "stop_after_epochs=1 with max_epochs=2: epochs validated=$n_ep, max train epoch=$max_ep"
  [ "$n_ep" = 1 ] && [ "$max_ep" = 0 ] || fail "stop_after_epochs did not stop after 1 epoch"
  ls "$O"/*/ckpts/*.ckpt || fail "no ckpt"
  LC=$(ls "$O"/*/losses.csv 2>/dev/null | head -1); [ -s "$LC" ] && echo "losses.csv: $LC ($(wc -l < "$LC") rows)" || fail "no losses.csv"
  echo "pf peak_gpu_mem_MiB=$(gpu_mem_peak "$O/gpumem.csv")"
  if [ $FAIL != 0 ]; then touch "$D/PF_FAILED"; status "pre-flight FAIL -> no fit"; exit 1; fi
  status "pre-flight PASS -> fit in the same job"
  # --- fit
  args_for ""
  gpu_mem_log "$D/gpumem_fit.csv"
  export HEPDIAG_OUT=$D/diag MEMPROBE_OUT=$D/mem
  keep_epochs & KP=$!
  ts "launch fit"; T0=$(date +%s); rc=0; run_watched srun "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" || rc=$?; date
  kill $KP 2>/dev/null || true; sleep 70; keep_epochs once || true
  echo "$(( $(date +%s) - T0 )) s fit job $SLURM_JOB_ID node $(node) gpu '${SFC_GPU_NAME:-}' exit $rc" > "$D/WALL_fit"
  [ $rc = 124 ] && hang_log "$HEPDIAG_OUT" fit
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --epochs "$HEPDIAG_OUT/epochs.csv" || fail "finite check"
  python "$SFCD/lrcheck.py" "$D/merged_fit.yaml" "$HEPDIAG_OUT/steps.csv" || fail "LR check"
  if [ $rc = 0 ] && [ $FAIL = 0 ]; then touch "$D/FIT_DONE"; status "fit done"; else status "fit FAILED rc=$rc (resume slots next)"; fi
  [ $rc = 0 ] || exit $rc
  ;;
resume)
  [ -e "$D/FIT_DONE" ] && { echo "fit already done"; exit 0; }
  if [ ! -e "$D/diag_r1" ]; then SEG=r1; elif [ ! -e "$D/diag_r2" ]; then SEG=r2; else echo "FATAL: 2 resumes used"; exit 1; fi
  CK=$(ls -t "$D"/*/ckpts/last.ckpt 2>/dev/null | grep -v "/pf_" | head -1); [ -n "$CK" ] || { status "resume: no last.ckpt"; exit 1; }
  status "resume $SEG started from $CK"
  gpu_mem_log "$D/gpumem_$SEG.csv"
  args_for ""
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" --print_config > "$D/merged_$SEG.yaml"
  [ "$(sha "$D/merged_$SEG.yaml")" = "$(sha "$SAVED")" ] || { status "resume ABORT: config != saved"; exit 1; }
  export HEPDIAG_OUT=$D/diag_$SEG MEMPROBE_OUT=$D/mem_$SEG
  ts "launch resume $SEG"; T0=$(date +%s); rc=0
  keep_epochs & KP=$!
  run_watched srun "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" --ckpt_path "$CK" || rc=$?; date
  kill $KP 2>/dev/null || true; sleep 70; keep_epochs once || true
  echo "$(( $(date +%s) - T0 )) s resume $SEG job $SLURM_JOB_ID node $(node) gpu '${SFC_GPU_NAME:-}' exit $rc" > "$D/WALL_$SEG"
  [ $rc = 124 ] && hang_log "$HEPDIAG_OUT" "$SEG"
  python "$HOME/research-log/cmp/restore_check.py" "$CK" "$HEPDIAG_OUT/steps.csv" "$D/merged_$SEG.yaml" --spe $SPE || fail "restore check (epoch/step/LR)"
  python "$SFCD/lrcheck.py" "$D/merged_$SEG.yaml" "$HEPDIAG_OUT/steps.csv" || fail "LR check"
  if [ $rc = 0 ] && [ $FAIL = 0 ]; then touch "$D/FIT_DONE"; status "resume $SEG done, fit complete"; else status "resume $SEG FAILED rc=$rc"; fi
  [ $rc = 0 ] || exit $rc
  ;;
eval)
  # epoch-9 ckpt after a complete fit. T 2026-12-12: if the last resume (r2) ended before epoch 10, eval the best
  # (lowest val loss) epoch instead and record it. SFC_EVAL_EPOCH=N (0-based) evals a given epoch (matched-epoch evals).
  EP=${SFC_EVAL_EPOCH:-}
  if [ -z "$EP" ]; then
    if [ -e "$D/FIT_DONE" ]; then EP=9
    elif [ -e "$D/diag_r2" ]; then
      EP=$(python - "$D" <<'PY'
import csv, glob, sys
v = {}
for f in glob.glob(sys.argv[1] + "/diag*/epochs.csv"):
    if "/pf_" in f: continue
    for r in csv.DictReader(open(f)): v[int(r["epoch"])] = float(r["val/loss"])
print(min(v, key=v.get))
PY
) || { status "eval FAILED: no epochs.csv for best epoch"; exit 1; }
      status "eval FALLBACK: fit stopped before epoch 10 (last resume ended); evaluating best val-loss epoch $EP (0-based)"
    else status "eval skipped: no FIT_DONE and resumes left"; exit 1; fi
  fi
  E3=$(printf %03d "$EP")
  status "eval started (epoch $EP, 0-based)"
  CK=$(ls "$D"/*/ckpts/epoch=$E3-*.ckpt 2>/dev/null | grep -v "/pf_" | head -1)
  [ -n "$CK" ] || CK=$(ls "$D/keep/epoch=$E3.ckpt" 2>/dev/null)
  [ -n "$CK" ] || [ "$EP" != 9 ] || CK=$(ls -t "$D"/*/ckpts/last.ckpt | grep -v "/pf_" | head -1)
  [ -n "$CK" ] || { status "eval FAILED: no ckpt for epoch $EP"; exit 1; }
  python -c "import torch,sys; c=torch.load(sys.argv[1],map_location='cpu',weights_only=False); print('eval ckpt epoch',c['epoch'],'step',c['global_step']); sys.exit(c['epoch']!=int(sys.argv[2]))" "$CK" "$EP" || { status "eval FAILED: ckpt is not epoch $EP"; exit 1; }
  TAG=ep$((EP + 1)); [ "$EP" = 9 ] && TAG=ep10
  grep -q "Sorter" "$SAVED_EVAL" && { status "eval STOP: Sorter in eval config"; exit 1; }
  "${PY[@]}" test --config "$SAVED_EVAL" --print_config > "$D/merged_eval.yaml"
  [ "$(sha "$D/merged_eval.yaml")" = "$(sha "$SAVED_EVAL")" ] || { status "eval ABORT: resolved eval config != saved"; exit 1; }
  echo "eval config identical to $SAVED_EVAL ($(sha "$SAVED_EVAL"))"
  RD=$(dirname "$(dirname "$CK")")
  OUTH5=$D/eval_${TAG}_val.h5; [ -e "$OUTH5" ] && { echo "FATAL: $OUTH5 exists"; exit 1; }
  F3=/ourdisk/hpc/ouhep/tanay/dont_archive/F3/epoch=050-val_loss=0.10989
  export HEPDIAG_OUT=$D/diag_eval MEMPROBE_OUT=$D/mem_eval TUNE_LOSS_CSV=$D/losses_eval.csv
  T0=$(date +%s)
  (cd "$EXP" && python "$EXP/run_tracking.py" test --config "$SAVED_EVAL" --ckpt_path "$CK" --trainer.devices=1) || { status "eval FAILED (test)"; exit 1; }
  H=${CK%.ckpt}_val_eval.h5; [ -e "$H" ] || H=$(ls -t "$RD"/ckpts/*_eval.h5 | head -1); mv "$H" "$OUTH5"
  python -c "import h5py,sys; n=len(h5py.File(sys.argv[1]).keys()); print('eval h5 events:', n); sys.exit(n != 354)" "$OUTH5"
  python ~/research-log/cmp/pinned/metrics.py --filter "${F3}_val_eval.h5" --track "$OUTH5" | tee "$D/metrics_$TAG.txt"
  python ~/research-log/cmp/pinned/metrics_pt.py --track "$OUTH5" | tee "$D/metrics_pt_$TAG.txt"
  python ~/research-log/cmp/eval_extra.py --run "$RUN" --track "$OUTH5" --ckpt "$CK" --rundir "$D" --metrics-txt "$D/metrics_$TAG.txt" --out "$D/eval_extra_$TAG.json"
  if [ -z "${SFC_EVAL_EPOCH:-}" ]; then cp "$D/eval_extra_$TAG.json" "$D/eval_extra.json"; echo "$EP" > "$D/EVAL_EPOCH"; fi
  echo "$(( $(date +%s) - T0 )) s eval job $SLURM_JOB_ID node $(node) gpu '${SFC_GPU_NAME:-}'" > "$D/WALL_eval_$TAG"
  python "$SFCD/run_json.py" "$RUN" || fail "run json"
  python "$SFCD/obsidian.py" "$RUN" || fail "obsidian note"
  status "eval done ($TAG, epoch $EP): $(grep -o 'eff_dm=[0-9.]*' "$D/metrics_$TAG.txt" | head -1)"
  ;;
*) echo "usage: run.sh gate|pffit|resume|eval E0..E4|M0|M1 SEED"; exit 2 ;;
esac
[ $FAIL = 0 ] && { echo "SFC $MODE $RUN PASS"; exit 0; } || { echo "SFC $MODE $RUN FAIL"; status "FAIL"; exit 1; }
