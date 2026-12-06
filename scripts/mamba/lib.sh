# Shared helpers for Mamba-arm job scripts (sourced).
# gpu_mem_log FILE: sample used GPU memory (MiB) every 10 s in the background for the life of the job.
gpu_mem_log() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 10 > "$1" 2>/dev/null & }
gpu_mem_peak() { sort -n "$1" 2>/dev/null | tail -1; }
# best_ckpt DIR: lowest finite val_loss checkpoint under DIR/*/ckpts (skips last.ckpt and nan/inf)
best_ckpt() { ls "$1"/*/ckpts/*.ckpt 2>/dev/null | python3 -c '
import sys, re, math
ok = []
for p in (l.strip() for l in sys.stdin):
    m = re.search(r"loss=([^/]+?)\.ckpt$", p)
    if not m: continue
    try: v = float(m.group(1))
    except ValueError: continue
    if math.isfinite(v): ok.append((v, p))
if not ok: sys.exit("best_ckpt: no finite checkpoint under " + sys.argv[1])
print(min(ok)[1])' "$1"; }
# run_watched CMD...: stall watchdog for fits (as the benchmark's fitF_resume.sbatch; its F3 fit deadlocked in a
# dataloader worker). Runs CMD in the background; kills it (TERM, then KILL after 60 s) if $HEPDIAG_OUT/steps.csv
# is not modified for WD_STALL s (default 1200 = 20 min), or does not exist after WD_START s (default 2400).
# The diag callbacks flush steps.csv every 50 steps and at each epoch end. Returns CMD's exit code, or 124 when
# the watchdog killed it (marker file $HEPDIAG_OUT/WATCHDOG_KILLED).
run_watched() {
  local f=$HEPDIAG_OUT/steps.csv mark=$HEPDIAG_OUT/WATCHDOG_KILLED t0 pid wp rc=0
  mkdir -p "$HEPDIAG_OUT"; rm -f "$mark"; t0=$(date +%s)
  echo "watchdog: stall ${WD_STALL:-1200} s on $f (start grace ${WD_START:-2400} s)"
  "$@" & pid=$!
  ( while kill -0 $pid 2>/dev/null; do
      sleep 60; now=$(date +%s)
      if [ -f "$f" ]; then age=$((now - $(stat -c %Y "$f"))); [ $age -gt ${WD_STALL:-1200} ] || continue; msg="$f not modified for ${age} s"
      elif [ $((now - t0)) -gt ${WD_START:-2400} ]; then msg="no $f after $((now - t0)) s"
      else continue; fi
      echo "WATCHDOG $(date): $msg -> killing the fit"; touch "$mark"; kill -TERM $pid; sleep 60; kill -KILL $pid 2>/dev/null; exit 0
    done ) & wp=$!
  wait $pid || rc=$?
  kill $wp 2>/dev/null || true; wait $wp 2>/dev/null || true
  [ -f "$mark" ] && { echo "fit killed by watchdog (stall)"; rc=124; }
  return $rc
}
