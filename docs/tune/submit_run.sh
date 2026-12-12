#!/bin/bash
# Submit one Track S run (v2, T 2026-12-10): submit_run.sh <S1..S5> <seed> [afterany job ids, colon-separated]
#   0. on the login node (CPU): run.sh gate -> resolved config, config gate vs cmpB_s<seed>, full LR-schedule check,
#      <run>/GATE_OK. Nothing is submitted if it fails. Unit tests are not run here: UNITTEST/<commit>.ok must exist for
#      the current code tree (checked again in the job).
#   1. pffit (2 GPUs): 20-step pre-flight, then the fit in the same allocation.
#   2. r1 (afterany pffit), r2 (afterany r1): resume slots; exit at job start (before env set-up) when FIT_DONE or
#      PF_FAILED exists. 3. eval (1 GPU, afterany r2): exits at once without FIT_DONE.
# Prints "FITJOBS=<pffit>:<r1>:<r2>" for the next run in the lane.
set -euo pipefail
CELL=$1 SEED=$2 AFTER=${3:-} RUN=tune${1}_s${2}
CMPD=$HOME/research-log/tune D=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/$RUN
set +euo pipefail; source ~/.bashrc >/dev/null 2>&1; set -euo pipefail
unset CC CXX
for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset "$v"; done
WT=$HOME/hepattn-tune
[ "$(git -C "$WT" status --porcelain --untracked-files=no | wc -l)" = 0 ] || { echo "ABORT: uncommitted changes in $WT"; exit 1; }
tree() { git -C "$WT" rev-parse "${1:-HEAD}:src" "${1:-HEAD}:tests" "${1:-HEAD}:scripts" | sha256sum | cut -c1-16; }
ok=""; for f in "$CMPD"/UNITTEST/*.ok; do [ -e "$f" ] && [ "$(tree "$(basename "$f" .ok)")" = "$(tree)" ] && ok=$(basename "$f" .ok); done
UTDEP=""
if [ -z "$ok" ]; then  # no pass recorded yet: chain on the pending unit-test job (afterok); the job re-checks the .ok file
  UT=$(cat "$CMPD/chains/UNITTEST_JOB" 2>/dev/null || true)
  [ -n "$UT" ] && squeue -h -j "$UT" | grep -q . || { echo "ABORT: no unit-test pass for this code tree and no pending unittest job"; exit 1; }
  UTDEP="afterok:$UT"; echo "unit tests pending in job $UT -> pffit afterok:$UT"
fi
if [ "${SKIP_GATE:-0}" != 1 ] || [ ! -s "$D/GATE_OK" ]; then
  ENV=$(cat /scratch/tanay/mamba/MAMBA_ENV 2>/dev/null || ls -d /scratch/tanay/pixi-envs/hepattn-*/envs/mamba | head -1)
  echo "gate (login node) for $RUN ..."
  ( export PATH="$ENV/bin:$PATH" PYTHONPATH="$CMPD/pyboot:$WT/src:$WT/scripts/mamba" WT CMPD; cd "$WT"; bash "$CMPD/run.sh" gate "$CELL" "$SEED" ) > "$CMPD/logs/gate_$RUN.log" 2>&1 \
    || { echo "ABORT: gate failed, see $CMPD/logs/gate_$RUN.log"; tail -20 "$CMPD/logs/gate_$RUN.log"; exit 1; }
  grep -E "GATE|LR CHECK|PASS in" "$CMPD/logs/gate_$RUN.log"
fi
J=$CMPD/tune_job.sbatch
X=(); [ -s "$CMPD/EXCLUDE_NODES" ] && X=(--exclude="$(paste -sd, "$CMPD/EXCLUDE_NODES")")
S=(sbatch --parsable --comment=chain:$RUN --kill-on-invalid-dep=yes "${X[@]}")
G1=(--gres=gpu:RTX6000:1 --ntasks=1 --ntasks-per-node=1)
DL=(); [ -n "$AFTER" ] && DL+=("afterany:$AFTER"); [ -n "$UTDEP" ] && DL+=("$UTDEP")
DEP=(); [ ${#DL[@]} -gt 0 ] && DEP=(--dependency="$(IFS=,; echo "${DL[*]}")")
F=$("${S[@]}" -J ${RUN}_pffit -t 04:30:00 "${DEP[@]}" "$J" bash "$CMPD/run.sh" pffit "$CELL" "$SEED")
SK="TUNE_SKIP_IF=$D/FIT_DONE:$D/PF_FAILED"
R1=$("${S[@]}" -J ${RUN}_r1 -t 04:00:00 --dependency=afterany:$F --export=ALL,$SK "$J" bash "$CMPD/run.sh" resume "$CELL" "$SEED")
R2=$("${S[@]}" -J ${RUN}_r2 -t 04:00:00 --dependency=afterany:$R1 --export=ALL,$SK "$J" bash "$CMPD/run.sh" resume "$CELL" "$SEED")
V=$("${S[@]}" -J ${RUN}_eval -t 02:00:00 "${G1[@]}" --dependency=afterany:$R2 --export=ALL,TUNE_SKIP_UNLESS=$D/FIT_DONE "$J" bash "$CMPD/run.sh" eval "$CELL" "$SEED")
mkdir -p "$CMPD/chains"; echo "$F $R1 $R2 $V" > "$CMPD/chains/$RUN"
Q=$(squeue -h -j "$F,$R1,$R2,$V" | wc -l)
echo "$RUN chain: pffit=$F r1=$R1 r2=$R2 eval=$V after=${AFTER:-none} ${X[*]} (squeue sees $Q/4)"
echo "$(date '+%F %H:%M') | $F,$R1,$R2,$V | $RUN | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after ${AFTER:-none}); squeue sees $Q/4 | - | next: pffit" >> "$CMPD/STATUS.md"
[ "$Q" = 4 ] || { echo "WARNING: squeue shows only $Q of 4 jobs"; exit 1; }
echo "FITJOBS=$F:$R1:$R2"
