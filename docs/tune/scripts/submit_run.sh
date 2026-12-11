#!/bin/bash
# Submit one Track S run's chain: submit_run.sh <S1..S5> <seed> [afterany-dependency job ids, colon-separated]
#   pf -> fit (afterok pf) -> r1 (afterok pf, afternotok fit) -> r2 (afternotok fit, r1)
#      -> eval, 1 GPU (afterok pf, afterany fit:r1:r2; runs only with FIT_DONE)
# The optional 3rd arg makes the pf wait for an earlier chain's fit segments (lanes: one 2-GPU slot per lane).
# Prints "FITJOBS=<fit>:<r1>:<r2>" for the next run in the lane. Nodes in EXCLUDE_NODES are excluded.
set -euo pipefail
CELL=$1 SEED=$2 AFTER=${3:-} RUN=tune${1}_s${2}
CMPD=$HOME/research-log/tune
set +euo pipefail; source ~/.bashrc >/dev/null 2>&1; set -euo pipefail
unset CC CXX  # never export compiler variables (labels use CMP_CC)
for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset "$v"; done
J=$CMPD/tune_job.sbatch
X=(); [ -s "$CMPD/EXCLUDE_NODES" ] && X=(--exclude="$(paste -sd, "$CMPD/EXCLUDE_NODES")")
S=(sbatch --parsable --comment=chain:$RUN --kill-on-invalid-dep=yes "${X[@]}")
G1=(--gres=gpu:RTX6000:1 --ntasks=1 --ntasks-per-node=1)
DEP=(); [ -n "$AFTER" ] && DEP=(--dependency=afterany:$AFTER)
P=$("${S[@]}" -J ${RUN}_pf -t 00:50:00 "${DEP[@]}" "$J" bash "$CMPD/run.sh" pf "$CELL" "$SEED")
F=$("${S[@]}" -J ${RUN}_fit -t 04:00:00 --dependency=afterok:$P "$J" bash "$CMPD/run.sh" fit "$CELL" "$SEED")
R1=$("${S[@]}" -J ${RUN}_r1 -t 04:00:00 --dependency=afterok:$P,afternotok:$F "$J" bash "$CMPD/run.sh" resume "$CELL" "$SEED")
R2=$("${S[@]}" -J ${RUN}_r2 -t 04:00:00 --dependency=afterok:$P,afternotok:$F,afternotok:$R1 "$J" bash "$CMPD/run.sh" resume "$CELL" "$SEED")
V=$("${S[@]}" -J ${RUN}_eval -t 02:00:00 "${G1[@]}" --dependency=afterok:$P,afterany:$F:$R1:$R2 "$J" bash "$CMPD/run.sh" eval "$CELL" "$SEED")
mkdir -p "$CMPD/chains"; echo "$P $F $R1 $R2 $V" > "$CMPD/chains/$RUN"
Q=$(squeue -h -j "$P,$F,$R1,$R2,$V" -o '%i %T %r' | wc -l)
echo "$RUN chain: pf=$P fit=$F r1=$R1 r2=$R2 eval=$V after=${AFTER:-none} ${X[*]} (squeue sees $Q/5)"
echo "$(date '+%F %H:%M') | $P,$F,$R1,$R2,$V | $RUN | chain submitted (pf, fit, r1, r2, eval; after ${AFTER:-none}); squeue sees $Q/5 | - | next: pf" >> "$CMPD/STATUS.md"
[ "$Q" = 5 ] || { echo "WARNING: squeue shows only $Q of 5 jobs"; exit 1; }
echo "FITJOBS=$F:$R1:$R2"
