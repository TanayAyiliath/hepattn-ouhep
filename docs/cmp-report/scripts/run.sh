#!/bin/bash
# One comparable run (SPEC.md): run.sh pf|fit|resume|gate <A|B|C> <seed>. Runs inside cmp_job.sbatch (code = ~/hepattn-cmp @ cmp-v1).
#   pf     : unit tests (B/C), config gate (this run vs the other two models, same seed), staged inputs,
#            2-GPU fit 1 epoch x 20 train / 5 val batches under the watchdog, finite + LR check.
#   fit    : the 30-epoch fit under the 20-min stall watchdog; FIT_DONE on success. A hang is logged to HANGS.md.
#   resume : from the newest last.ckpt (up to 2 per run: diag_r1, diag_r2); verifies epoch, step and LR after the first
#            logged steps (kills the fit on a mismatch) and over every resumed step at the end.
#   gate   : (CPU ok) the config gate only.
# Outputs: /ourdisk/hpc/ouhep/tanay/dont_archive/cmp/<run>/ ; inputs read in place from /ourdisk (staging OFF, user 2026-12-07;
#          CMP_STAGE=1 re-enables /lscratch staging).
set -euo pipefail
MODE=$1 M=$2 SEED=$3
# STATUS label = CMP_CC (never CC: CC/CXX are the C/C++ compiler variables used by torch inductor/triton; exporting
# CC=<label> broke cmpA_s42/cmpC_s42 pf). Default label by model. CC and CXX are always unset for cmp jobs.
unset CC CXX
case "${M:-}" in A) _CMPCC_DEF=cc-ouhep ;; C) _CMPCC_DEF="cc-eta (C)" ;; *) _CMPCC_DEF=cc-mamba ;; esac
CMP_CC=${CMP_CC:-$_CMPCC_DEF}
RUN=cmp${M}_s${SEED}
CMPD=${CMPD:-$HOME/research-log/cmp} CMP=${CMP:-/ourdisk/hpc/ouhep/tanay/dont_archive/cmp}
WT=${WT:-$HOME/hepattn-cmp}
EXP=$WT/src/hepattn/experiments/trackml
D=$CMP/$RUN
mkdir -p "$D"
export PYTHONPATH="$WT/src:$WT/scripts/mamba:${PYTHONPATH:-}"
source "$WT/scripts/mamba/lib.sh"  # run_watched (20-min stall watchdog), gpu_mem_log, best_ckpt
export WD_STALL=1200
export WD_STALL_FIRST=${WD_STALL_FIRST:-2700}
# run_watched (overrides lib.sh's; SPEC 2026-12-07 17:40): stall limit WD_STALL_FIRST (45 min) until the segment's first
# epoch has ended (epochs.csv has header + >= 1 row), then WD_STALL (20 min). The early steps of a fresh model run at
# ~15-20 s/step (B s42: 18 s/step for the first ~200 steps), which left 70 s of margin under a flat 20 min.
# Otherwise as lib.sh: kill (TERM, then KILL after 60 s) when $HEPDIAG_OUT/steps.csv is not modified for the limit,
# or does not exist after WD_START s; marker $HEPDIAG_OUT/WATCHDOG_KILLED; returns 124 when killed.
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
DIAG=(--trainer.callbacks+=mdiag.TrackDiag --trainer.callbacks+=mdiag.MemProbe --trainer.callbacks+=cmpstage.StageLog)
args_for() {  # $1 model (A|B|C|R0), $2 seed -> the run's CLI args (canonical /ourdisk input paths)
  # R0 (user 2026-12-08): 1-GPU reference row = the A config with trainer.devices 1 (42,480 steps), like M4 for B.
  local r=cmp$1_s$2 cfg=$1 extra=""
  [ "$1" = R0 ] && { cfg=A; extra=--trainer.devices=1; }
  echo --config "$EXP/configs/tracking-cmp-$cfg.yaml" --seed_everything="$2" --name="$r" \
       --trainer.default_root_dir="$CMP/$r" --trainer.logger.init_args.offline_directory="$CMP/$r" $extra
}
SPE=708; [ "$M" = R0 ] && SPE=1416  # optimizer steps per epoch: 1416 events / (GPUs x batch 1)
read -r -a ARGS <<< "$(args_for "$M" "$SEED")"
FAIL=0; fail() { echo "CHECK FAIL: $*"; FAIL=1; }
status() { echo "$(date '+%F %H:%M') | ${CMP_CC} | ${SLURM_JOB_ID:-} | $RUN | $* " >> "$CMPD/STATUS.md"; }
node() { hostname -s; }
ts() { echo "[$(date '+%F %T')] STAGE $*"; }

F3=/ourdisk/hpc/ouhep/tanay/dont_archive/F3/epoch=050-val_loss=0.10989
DATA=/ourdisk/hpc/ouhep/tanay/dont_archive/data_all
STAGE_ARGS=()
stage() {  # copy inputs to node-local disk if it has >= 2x the room they need (SPEC: hang policy)
  local L=/lscratch/${SLURM_JOB_ID:-none} need avail
  # user 2026-12-07: staging OFF for all cmp jobs (earlier hangs were /scratch, not /ourdisk; 29 GB/job costs more than it saves)
  [ "${CMP_STAGE:-0}" = 1 ] || { ts "staging OFF: reading inputs in place from /ourdisk"; return 0; }
  [ -d "$L" ] || { echo "stage: no $L, reading from /ourdisk"; return 0; }
  need=$(du -scb "$DATA"/train/event* "$DATA"/val/event* "${F3}_train_eval.h5" "${F3}_val_eval.h5" | tail -1 | cut -f1)
  avail=$(df -B1 --output=avail "$L" | tail -1)
  echo "stage: $L avail $((avail / 2**30)) GiB, inputs $((need / 2**30)) GiB"
  local h5; h5=$(du -scb "${F3}_train_eval.h5" "${F3}_val_eval.h5" | tail -1 | cut -f1)
  # SPEC: stage if >= 2x the F3 h5 size is free; also require room for all inputs + 10 %
  if [ "$avail" -lt $((2 * h5)) ] || [ "$avail" -lt $((need + need / 10)) ]; then echo "stage: not enough room (F3 h5 $((h5 / 2**30)) GiB), reading from /ourdisk"; return 0; fi
  local t0; t0=$(date +%s)
  mkdir -p "$L/data/train" "$L/data/val" "$L/F3"
  ts "staging start"
  # wait on these pids only: a bare `wait` also waits for gpu_mem_log's endless nvidia-smi (hung pf 36723410)
  local pids=()
  cp "$DATA"/train/event* "$L/data/train/" & pids+=($!); cp "$DATA"/val/event* "$L/data/val/" & pids+=($!)
  cp "${F3}_train_eval.h5" "${F3}_val_eval.h5" "$L/F3/" & pids+=($!)
  local p; for p in "${pids[@]}"; do wait "$p" || { echo "stage: cp failed"; exit 1; }; done
  ts "staging end"
  for s in train val; do
    [ "$(ls "$DATA/$s" | grep -c '^event')" = "$(ls "$L/data/$s" | wc -l)" ] || { echo "stage: file count mismatch $s"; exit 1; }
  done
  [ "$(du -scb "$L"/data/train/* "$L"/data/val/* "$L"/F3/* | tail -1 | cut -f1)" = "$need" ] || { echo "stage: byte count mismatch"; exit 1; }
  echo "stage: copied $((need / 2**30)) GiB in $(( $(date +%s) - t0 )) s (file and byte counts verified)"
  local F3L=$L/F3/$(basename "$F3")
  STAGE_ARGS=(--data.train_dir="$L/data/train/" --data.val_dir="$L/data/val/" --data.test_dir="$L/data/val/"
              --data.hit_eval_train="${F3L}_train_eval.h5" --data.hit_eval_val="${F3L}_val_eval.h5" --data.hit_eval_test="${F3L}_val_eval.h5")
}

gate() {  # $1 out dir: merged configs of A, B, C at this seed (+ diag callbacks, as run), then gate.py
  local o=$1 m a
  local ms="A B C"; [ "$M" = R0 ] && ms="A B C R0"
  for m in $ms; do
    read -r -a a <<< "$(args_for $m "$SEED")"
    "${PY[@]}" fit "${a[@]}" "${DIAG[@]}" --print_config > "$o/merged_$m.yaml"
  done
  python "$CMPD/gate.py" $(for m in $ms; do echo "$o/merged_$m.yaml"; done) | tee "$o/gate.txt" || fail "config gate"
}

hang_log() {  # $1 diag dir, $2 segment
  local last; last=$(tail -1 "$1/steps.csv" 2>/dev/null | cut -d, -f1-3)
  echo "| $(date '+%F %H:%M') | $RUN | $2 | job ${SLURM_JOB_ID:-} | node $(node) | last logged global_step,epoch,batch = $last |" >> "$CMPD/HANGS.md"
  # SPEC: same node hangs twice -> exclude it for all later jobs (submit_run.sh reads EXCLUDE_NODES)
  grep -o 'node c[0-9]*' "$CMPD/HANGS.md" | sort | uniq -c | awk '$1 >= 2 {print $3}' | sort -u > "$CMPD/EXCLUDE_NODES"
  [ -s "$CMPD/EXCLUDE_NODES" ] && status "EXCLUDE_NODES now: $(paste -sd, "$CMPD/EXCLUDE_NODES")"
}

# early restore check (background): first resumed step == ckpt global_step + 1, same epoch, LR == schedule; kill the fit if not
early_restore_check() {  # $1 ckpt, $2 steps.csv, $3 merged cfg, $4 pid
  ( for _ in $(seq 1 120); do [ -s "$2" ] && [ "$(wc -l < "$2")" -ge 3 ] && break; sleep 30; done
    { [ -s "$2" ] && [ "$(wc -l < "$2")" -ge 3 ]; } || { echo "early restore check: no steps logged yet, left to the end-of-job check"; exit 0; }
    if python "$CMPD/restore_check.py" "$1" "$2" "$3"; then echo "EARLY RESTORE CHECK PASS"
    else echo "EARLY RESTORE CHECK FAIL -> killing the resumed fit"; touch "$(dirname "$2")/RESTORE_FAIL"; pkill -TERM -u "$USER" -f "run_tracking.py fit" || true; fi ) &
}

case $MODE in
gate)
  O=$D/gate_${SLURM_JOB_ID:-local}; mkdir -p "$O"; gate "$O"
  ;;
pf)
  status "pf started on $(node)"
  O=$D/pf_$SLURM_JOB_ID; mkdir -p "$O"; gpu_mem_log "$O/gpumem.csv"
  ts "pf start on $(node)"
  if [[ $M =~ ^[BC]$ ]]; then ts "unit tests"; pytest -q "$WT/tests/models/test_mamba_encoder.py" -k "split and not memeff1" || fail "unit tests"; fi
  ts "config gate"; gate "$O"
  ts "h5 coverage"
  python - "$F3" <<'PY' || fail "h5 coverage"
import h5py, glob, re, sys
bad = 0
for s in ("train", "val"):
    ids = {str(int(re.search(r"event(\d+)-parts", f).group(1))) for f in glob.glob(f"/ourdisk/hpc/ouhep/tanay/dont_archive/data_all/{s}/event*-parts.parquet")}
    with h5py.File(f"{sys.argv[1]}_{s}_eval.h5", "r") as f:
        keys = set(f.keys()); has = "preds/final/hit_filter/hit_on_valid_particle_prob" in f[sorted(keys)[0]]
    ok = not (ids - keys) and has; bad += not ok
    print(f"  {s}: {len(ids)} events, {len(keys)} h5 keys, missing {len(ids - keys)}, prob present {has} -> {'PASS' if ok else 'FAIL'}")
sys.exit(bad)
PY
  stage
  SHORT=(--trainer.max_epochs=1 --trainer.limit_train_batches=20 --trainer.limit_val_batches=5
         --trainer.default_root_dir="$O" --trainer.logger.init_args.offline_directory="$O")
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" "${SHORT[@]}" --print_config > "$O/pf_merged.yaml"
  export HEPDIAG_OUT=$O/diag MEMPROBE_OUT=$O/mem
  ts "launch 2-rank pf fit (srun)"
  run_watched srun "${PY[@]}" fit "${ARGS[@]}" "${STAGE_ARGS[@]}" "${DIAG[@]}" "${SHORT[@]}" || fail "fit exit $?"
  ts "pf fit ended"
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --cfg "$O/pf_merged.yaml" --spe 20 \
      --epochs "$HEPDIAG_OUT/epochs.csv" --min-steps 20 || fail "finite/LR check"
  ls "$O"/*/ckpts/ || fail "no ckpt"
  echo "peak_gpu_mem_MiB(nvidia-smi, max over GPUs)=$(gpu_mem_peak "$O/gpumem.csv")"
  ;;
fit)
  [ -e "$D/diag" ] && { echo "FATAL: $D/diag exists (fit already started; use resume)"; exit 1; }
  status "fit started on $(node)"
  stage; gpu_mem_log "$D/gpumem_fit.csv"
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" --print_config > "$D/merged_fit.yaml"
  export HEPDIAG_OUT=$D/diag MEMPROBE_OUT=$D/mem
  ts "launch 2-rank fit (srun)"; T0=$(date +%s); rc=0; run_watched srun "${PY[@]}" fit "${ARGS[@]}" "${STAGE_ARGS[@]}" "${DIAG[@]}" || rc=$?; date
  echo "$(( $(date +%s) - T0 )) s fit job $SLURM_JOB_ID node $(node) exit $rc" > "$D/WALL_fit"
  echo "fit exit=$rc wall_s=$(( $(date +%s) - T0 ))"
  [ $rc = 124 ] && hang_log "$HEPDIAG_OUT" fit
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --cfg "$D/merged_fit.yaml" --spe $SPE --epochs "$HEPDIAG_OUT/epochs.csv" || fail "finite/LR check"
  if [ $rc = 0 ] && [ $FAIL = 0 ]; then touch "$D/FIT_DONE"; status "fit done"; else status "fit FAILED rc=$rc (resume chain next)"; fi
  [ $rc = 0 ] || exit $rc
  ;;
resume)
  [ -e "$D/FIT_DONE" ] && { echo "fit already done"; exit 0; }
  [ -e "$D/diag_r1/RESTORE_FAIL" ] && { echo "FATAL: r1 failed its restore check (code problem -> stop this run)"; exit 1; }
  if [ ! -e "$D/diag_r1" ]; then SEG=r1; elif [ ! -e "$D/diag_r2" ]; then SEG=r2; else echo "FATAL: 2 resumes used"; exit 1; fi
  CK=$(ls -t "$D"/*/ckpts/last.ckpt 2>/dev/null | head -1); [ -n "$CK" ] || { echo "FATAL: no last.ckpt"; exit 1; }
  status "resume $SEG started on $(node) from $CK"
  echo "resume $SEG from $CK (mtime $(stat -c %y "$CK"))"
  stage; gpu_mem_log "$D/gpumem_$SEG.csv"
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" --print_config > "$D/merged_$SEG.yaml"
  export HEPDIAG_OUT=$D/diag_$SEG MEMPROBE_OUT=$D/mem_$SEG
  ts "launch 2-rank resume $SEG (srun)"; T0=$(date +%s); rc=0
  run_watched srun "${PY[@]}" fit "${ARGS[@]}" "${STAGE_ARGS[@]}" "${DIAG[@]}" --ckpt_path "$CK" &
  RW=$!; early_restore_check "$CK" "$HEPDIAG_OUT/steps.csv" "$D/merged_$SEG.yaml" "$RW"
  wait $RW || rc=$?; date
  echo "$(( $(date +%s) - T0 )) s resume $SEG job $SLURM_JOB_ID node $(node) exit $rc" > "$D/WALL_$SEG"
  echo "resume exit=$rc wall_s=$(( $(date +%s) - T0 ))"
  [ -e "$HEPDIAG_OUT/RESTORE_FAIL" ] && fail "restore check (epoch/step/LR)"
  [ $rc = 124 ] && hang_log "$HEPDIAG_OUT" "$SEG"
  python "$CMPD/restore_check.py" "$CK" "$HEPDIAG_OUT/steps.csv" "$D/merged_$SEG.yaml" || fail "restore check"
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --cfg "$D/merged_$SEG.yaml" --spe $SPE --epochs "$HEPDIAG_OUT/epochs.csv" || fail "finite/LR check"
  if [ $rc = 0 ] && [ $FAIL = 0 ]; then touch "$D/FIT_DONE"; status "resume $SEG done, fit complete"; else status "resume $SEG FAILED rc=$rc"; fi
  [ $rc = 0 ] || exit $rc
  ;;
*) echo "usage: run.sh pf|fit|resume|gate A|B|C|R0 SEED"; exit 2 ;;
esac
[ $FAIL = 0 ] && { echo "CMP $MODE $RUN PASS"; [ "$MODE" = pf ] && status "pf PASS"; exit 0; } || { echo "CMP $MODE $RUN FAIL"; [ "$MODE" = pf ] && status "pf FAIL"; exit 1; }
