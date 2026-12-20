#!/bin/bash
# Submit one sfc run: submit_run.sh <E0..E4|M0|M1> <seed> [afterany job ids, colon-separated]
#   0. login node: run.sh gate (resolved config, gate vs cmp + arch baseline, full LR check, saved configs). Nothing is
#      submitted if it fails. Unit tests: UNITTEST/<commit>.ok must exist for this code tree (re-checked in the job).
#   1. pffit (1 GPU): 20-step pre-flight, then the fit in the same allocation.
#   2. r1 (afterany pffit), r2 (afterany r1): resume slots; exit at job start when FIT_DONE or PF_FAILED exists.
#   3. eval (afterany r2): exits at once without FIT_DONE.
# A lane runs one job at a time (max 2 lanes = 2 GPU jobs): pass the previous run's eval id as AFTER. Prints LAST=<eval id>.
set -euo pipefail
RID=$1 SEED=$2 AFTER=${3:-} RUN=sfc${1}_s${2}
SFCD=$HOME/research-log/sfc D=/ourdisk/hpc/ouhep/tanay/dont_archive/sfc/$RUN
set +euo pipefail; source ~/.bashrc >/dev/null 2>&1; set -euo pipefail
unset CC CXX
for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset "$v"; done
WT=$HOME/hepattn-sfc
[ "$(git -C "$WT" status --porcelain --untracked-files=no | wc -l)" = 0 ] || { echo "ABORT: uncommitted changes in $WT"; exit 1; }
tree() { git -C "$WT" rev-parse "${1:-HEAD}:src" "${1:-HEAD}:tests" "${1:-HEAD}:scripts" | sha256sum | cut -c1-16; }
ok=""; for f in "$SFCD"/UNITTEST/*.ok; do [ -e "$f" ] && [ "$(tree "$(basename "$f" .ok)")" = "$(tree)" ] && ok=$(basename "$f" .ok); done
[ -n "$ok" ] || { echo "ABORT: no unit-test pass recorded for this code tree"; exit 1; }
[ -e "$D/diag" ] && { echo "ABORT: $D/diag exists (run already started)"; exit 1; }
ENV=$(cat /scratch/tanay/mamba/MAMBA_ENV 2>/dev/null || ls -d /scratch/tanay/pixi-envs/hepattn-*/envs/mamba | head -1)
mkdir -p "$SFCD/logs"
SV=$SFCD/configs/$RUN.yaml
if [ -s "$D/GATE_OK" ] && [ -s "$SV" ] && read -r gsha gtree _ < "$D/GATE_OK" && [ "$gtree" = "$(tree)" ] && [ "$(sha256sum < "$SV" | cut -c1-64)" = "$gsha" ]; then
  echo "gate: reusing $D/GATE_OK (same code tree $gtree, saved config sha $gsha)"
else
echo "gate (login node) for $RUN ..."
( export PATH="$ENV/bin:$PATH" PYTHONPATH="$SFCD/pyboot:$WT/src:$WT/scripts/mamba" WT SFCD; cd "$WT"; bash "$SFCD/run.sh" gate "$RID" "$SEED" ) > "$SFCD/logs/gate_$RUN.log" 2>&1 \
  || { echo "ABORT: gate failed, see $SFCD/logs/gate_$RUN.log"; tail -25 "$SFCD/logs/gate_$RUN.log"; exit 1; }
grep -E "GATE|LR CHECK|PASS in|gate [12]" "$SFCD/logs/gate_$RUN.log"
fi
J=$SFCD/sfc_job.sbatch
X=(--exclude=c1089,c1090); [ -s "$SFCD/EXCLUDE_NODES" ] && X=(--exclude="c1089,c1090,$(paste -sd, "$SFCD/EXCLUDE_NODES")")
S=(sbatch --parsable --comment=chain:$RUN --kill-on-invalid-dep=yes "${X[@]}")
DEP=(); [ -n "$AFTER" ] && DEP=(--dependency="afterany:$AFTER")
F=$("${S[@]}" -J ${RUN}_pffit -t 06:00:00 "${DEP[@]}" "$J" bash "$SFCD/run.sh" pffit "$RID" "$SEED")
SK="SFC_SKIP_IF=$D/FIT_DONE:$D/PF_FAILED"
R1=$("${S[@]}" -J ${RUN}_r1 -t 05:00:00 --dependency=afterany:$F --export=ALL,$SK "$J" bash "$SFCD/run.sh" resume "$RID" "$SEED")
R2=$("${S[@]}" -J ${RUN}_r2 -t 05:00:00 --dependency=afterany:$R1 --export=ALL,$SK "$J" bash "$SFCD/run.sh" resume "$RID" "$SEED")
V=$("${S[@]}" -J ${RUN}_eval -t 02:00:00 --dependency=afterany:$R2 --export=ALL,SFC_SKIP_UNLESS=$D/FIT_DONE:$D/diag_r2 "$J" bash "$SFCD/run.sh" eval "$RID" "$SEED")
mkdir -p "$SFCD/chains"; echo "$F $R1 $R2 $V" > "$SFCD/chains/$RUN"
Q=$(squeue -h -j "$F,$R1,$R2,$V" | wc -l)
echo "$RUN chain: pffit=$F r1=$R1 r2=$R2 eval=$V after=${AFTER:-none} (squeue sees $Q/4)"
echo "$(date '+%F %H:%M') | cc-sfc | $F,$R1,$R2,$V | $RUN | chain submitted (gate PASS on login; pffit, r1, r2, eval; after ${AFTER:-none}); squeue sees $Q/4 | next: pffit" >> "$SFCD/STATUS.md"
python "$SFCD/obsidian.py" "$RUN" >/dev/null 2>&1 || echo "WARNING: obsidian note failed"
[ "$Q" = 4 ] || { echo "WARNING: squeue shows only $Q of 4 jobs"; exit 1; }
echo "LAST=$V"
