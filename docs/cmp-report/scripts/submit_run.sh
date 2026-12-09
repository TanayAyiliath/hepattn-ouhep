#!/bin/bash
# Submit one comparable run's chain (SPEC.md): submit_run.sh <A|B|C> <seed>
#   pf -> fit (afterok pf) -> resume r1 (afterok pf, afternotok fit) -> resume r2 (afternotok fit and r1)
#      -> eval, 1 GPU (afterok pf, afterany fit:r1:r2; runs only if FIT_DONE exists, i.e. "after the fit chain succeeded")
# Job names cmp<M>_s<seed>_<stage>, comment chain:cmp<M>_s<seed>. Nodes in EXCLUDE_NODES (2 hangs on one node) are excluded.
# Queue limits (2 running / 1 pending per CC) are the caller's job (gate it).
set -euo pipefail
M=$1 SEED=$2 RUN=cmp${1}_s${2}
# STATUS label = CMP_CC (never CC: CC/CXX are the C/C++ compiler variables used by torch inductor/triton; exporting
# CC=<label> broke cmpA_s42/cmpC_s42 pf). Default label by model. CC and CXX are always unset for cmp jobs.
unset CC CXX
case "${M:-}" in A) _CMPCC_DEF=cc-ouhep ;; C) _CMPCC_DEF="cc-eta (C)" ;; *) _CMPCC_DEF=cc-mamba ;; esac
CMP_CC=${CMP_CC:-$_CMPCC_DEF}
[[ $M =~ ^(A|B|C|R0)$ ]] || { echo "model must be A, B, C or R0"; exit 2; }
CMPD=$HOME/research-log/cmp
[ -e "$CMPD/READY" ] || [ "${DRYRUN_PF:-0}" = 1 ] || { echo "no READY yet"; exit 1; }
set +euo pipefail; source ~/.bashrc >/dev/null 2>&1; set -euo pipefail
unset CC CXX  # in case ~/.bashrc sets them; cmp_job.sbatch unsets them again in the job
for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset "$v"; done  # when called from inside a gate job
J=$CMPD/cmp_job.sbatch
X=(); [ -s "$CMPD/EXCLUDE_NODES" ] && X=(--exclude="$(paste -sd, "$CMPD/EXCLUDE_NODES")")
S=(sbatch --parsable --comment=chain:$RUN --kill-on-invalid-dep=yes "${X[@]}")
G1=(--gres=gpu:RTX6000:1 --ntasks=1 --ntasks-per-node=1)
GT=(); [ "$M" = R0 ] && GT=("${G1[@]}")  # R0: 1-GPU reference row, so pf/fit/resumes on 1 GPU too
P=$("${S[@]}" -J ${RUN}_pf -t 00:40:00 "${GT[@]}" "$J" bash "$CMPD/run.sh" pf "$M" "$SEED")
if [ "${DRYRUN_PF:-0}" = 1 ]; then echo "$RUN pf only: $P"; echo "$P" > "$CMPD/chains/${RUN}_dryrun_pf"; exit 0; fi
F=$("${S[@]}" -J ${RUN}_fit -t 16:00:00 "${GT[@]}" --dependency=afterok:$P "$J" bash "$CMPD/run.sh" fit "$M" "$SEED")
R1=$("${S[@]}" -J ${RUN}_r1 -t 16:00:00 "${GT[@]}" --dependency=afterok:$P,afternotok:$F "$J" bash "$CMPD/run.sh" resume "$M" "$SEED")
R2=$("${S[@]}" -J ${RUN}_r2 -t 16:00:00 "${GT[@]}" --dependency=afterok:$P,afternotok:$F,afternotok:$R1 "$J" bash "$CMPD/run.sh" resume "$M" "$SEED")
V=$("${S[@]}" -J ${RUN}_eval -t 04:00:00 "${G1[@]}" --dependency=afterok:$P,afterany:$F:$R1:$R2 "$J" bash "$CMPD/eval_run.sh" "$M" "$SEED")
mkdir -p "$CMPD/chains"; echo "$P $F $R1 $R2 $V" > "$CMPD/chains/$RUN"
echo "$RUN chain: pf=$P fit=$F r1=$R1 r2=$R2 eval=$V ${X[*]}"
echo "$(date '+%F %H:%M') | ${CMP_CC} | $P,$F,$R1,$R2,$V | $RUN | chain submitted (pf, fit, r1, r2, eval) | next: pf" >> "$CMPD/STATUS.md"
