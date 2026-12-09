#!/bin/bash
# CPU gate (partition normal) for one CC's chains, SPEC limits: <= 2 running GPU jobs and <= 1 pending (not counting
# Dependency holds). Submits submit_run.sh <M> <seed> for each seed in order, one at a time, when
#   (a) none of this CC's GPU jobs is pending for a reason other than Dependency, and
#   (b) fewer than 2 of this CC's chains are active (a chain = cmp<M>_s<seed> jobs, plus the M4 m_m4_* chain).
#   sbatch -p normal -c 1 --mem=2G -t 2-00:00:00 -J cmpB_gate -o .../cmp/logs/%x_%j.out ~/research-log/cmp/gate_chains.sh B 42 2 3
set -uo pipefail
unset CC CXX  # STATUS label is CMP_CC (inherited by submit_run.sh); CC is the C compiler variable
M=$1; shift
CMPD=$HOME/research-log/cmp
log() { echo "$(date '+%F %H:%M:%S') gate[cmp$M] $*"; }
mine() { squeue -u "$USER" -h -o "%j|%T|%r|%P" | grep -E "^(cmp${M}_s[0-9]+_|m_m4_)" | grep -v -E "_gate\||_wait"; }
for SEED in "$@"; do
  RUN=cmp${M}_s$SEED
  [ -e "$CMPD/chains/$RUN" ] && { log "$RUN already submitted, skip"; continue; }
  while true; do
    # A failed/empty squeue read must never open the gate (21:53 an empty read gave "active chains=0" with 2 B fits
    # running and submitted cmpB_s3). Require squeue to succeed AND to list at least this gate's own job.
    ALL=$(squeue -u "$USER" -h -o "%i|%j|%T|%r|%P" 2>/dev/null) || { log "squeue failed, retry"; sleep 120; continue; }
    echo "$ALL" | grep -q "^${SLURM_JOB_ID:-x}|" || [ -z "${SLURM_JOB_ID:-}" ] || { log "squeue read without this gate's own job, retry"; sleep 120; continue; }
    J=$(mine)
    pd=$(echo "$J" | awk -F'|' 'NF && $2=="PENDING" && $3!="Dependency"' | wc -l)
    chains=$(echo "$J" | awk -F'|' 'NF {n=$1; sub(/_(pf|fit|r1|r2|eval|resume)$/, "", n); print n}' | sed 's/^m_m4$/M4/' | sort -u | grep -c .)
    if [ "$pd" = 0 ] && [ "$chains" -lt 2 ]; then
      log "open for $RUN (pending=$pd active chains=$chains)"
      bash "$CMPD/submit_run.sh" "$M" "$SEED"; log "submit exit=$?"
      sleep 60; break
    fi
    sleep 120
  done
done
log "all seeds submitted"
