#!/bin/bash
# CPU job (partition normal): wait until the user's queue rules allow a new m_* GPU chain, then run SUBMIT_FILE (a bash
# file of sbatch calls), so chains get submitted even while the controlling session is offline. Polls squeue every 120 s.
#   sbatch -J m_gate_<chain> -t 2-00:00:00 scripts/mamba/m_cpu.sbatch bash scripts/mamba/gate_submit.sh <chain> <SUBMIT_FILE>
# Gate open when ALL hold (interpretation logged in STATUS.md 2026-12-06):
#  (a) no benchmark GPU job (user tanay, name not m_*, partition gpu) is pending for Resources/Priority
#      (benchmark jobs pending only on a Dependency do not block: they are chained to running work);
#  (b) no m_* GPU job is pending for Resources/Priority (at most 1 m_* pending at a time);
#  (c) fewer than 2 m_* GPU chains are active (R or PD). A chain = the jobs sharing one --comment=chain:<name>
#      (pf -> fit -> eval run one after another), so at most 2 m_* GPU jobs can ever run at once.
set -uo pipefail
CHAIN=$1; SUBMIT=$2
LOG=/scratch/tanay/mamba/logs/gate.log; LOCK=/scratch/tanay/mamba/logs/gate.lockdir
echo "$(date '+%F %T') gate[$CHAIN] waiting (job $SLURM_JOB_ID)" >> "$LOG"
while true; do
  Q=$(squeue -u tanay -h -o '%i|%j|%T|%P|%r|%k' 2>/dev/null) || { sleep 120; continue; }
  bench=$(echo "$Q" | awk -F'|' '$2 !~ /^m_/ && $4 ~ /gpu/ && $3=="PENDING" && $5!="Dependency"' | wc -l)
  mpend=$(echo "$Q" | awk -F'|' '$2 ~ /^m_/ && $4 ~ /gpu/ && $3=="PENDING" && $5!="Dependency"' | wc -l)
  chains=$(echo "$Q" | awk -F'|' '$2 ~ /^m_/ && $4 ~ /gpu/ && ($3=="PENDING" || $3=="RUNNING") {print ($6 ~ /^chain:/ ? $6 : "job:" $1)}' | sort -u | wc -l)
  if [ "$bench" = 0 ] && [ "$mpend" = 0 ] && [ "$chains" -lt 2 ]; then
    # cross-node lock (mkdir is atomic on the shared fs) so two gates cannot both submit on the same reading
    find "$LOCK" -maxdepth 0 -mmin +10 -exec rmdir {} \; 2>/dev/null
    if mkdir "$LOCK" 2>/dev/null; then
      Q2=$(squeue -u tanay -h -o '%i|%j|%T|%P|%r|%k')  # re-read under the lock
      m2=$(echo "$Q2" | awk -F'|' '$2 ~ /^m_/ && $4 ~ /gpu/ && $3=="PENDING" && $5!="Dependency"' | wc -l)
      c2=$(echo "$Q2" | awk -F'|' '$2 ~ /^m_/ && $4 ~ /gpu/ && ($3=="PENDING" || $3=="RUNNING") {print ($6 ~ /^chain:/ ? $6 : "job:" $1)}' | sort -u | wc -l)
      [ "$m2" = 0 ] && [ "$c2" -lt 2 ] && break
      rmdir "$LOCK"
    fi
  fi
  sleep 120
done
trap 'sleep 30; rmdir "$LOCK" 2>/dev/null' EXIT  # hold the lock until squeue shows the new jobs
echo "$(date '+%F %T') gate[$CHAIN] open (bench_pd=$bench m_pd=$mpend chains=$chains) -> $SUBMIT" | tee -a "$LOG"
# a clean submission environment: do not leak this CPU job's SLURM_* settings into the GPU jobs
for v in $(env | grep -o '^SLURM_[A-Za-z_]*'); do unset "$v"; done
set +u; source ~/.bashrc >/dev/null 2>&1 || true; set -u  # ~/.bashrc is not set -u safe
cd "$HOME/hepattn-mamba"
bash "$SUBMIT" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}; echo "$(date '+%F %T') gate[$CHAIN] submit exit=$rc" >> "$LOG"; exit $rc
