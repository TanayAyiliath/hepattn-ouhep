#!/bin/bash
# Items 3/4 chain (Run 2 recipe, 2 GPUs x 10 epochs): pf -> fit -> resume once (afternotok fit) -> eval (1 GPU).
# Env: VARIANT (attn|split|split_eta), TAG (job-name stem, e.g. r2_seed2), optional SEED.
set -euo pipefail
cd "$HOME/hepattn-mamba"
: "${VARIANT:?}" "${TAG:?}"
E=ALL,VARIANT=$VARIANT${SEED:+,SEED=$SEED}
S=(sbatch --parsable --comment=chain:$TAG --kill-on-invalid-dep=yes --export=$E)
G2=(--gres=gpu:RTX6000:2 --ntasks=2 --ntasks-per-node=2)
P=$("${S[@]}" -J m_${TAG}_pf -t 01:30:00 "${G2[@]}" scripts/mamba/m_job.sbatch bash scripts/mamba/m4pre.sh pf)
F=$("${S[@]}" -J m_${TAG}_fit -t 05:00:00 "${G2[@]}" --dependency=afterok:$P scripts/mamba/m_job.sbatch bash scripts/mamba/m4pre.sh fit)
R=$("${S[@]}" -J m_${TAG}_resume -t 05:00:00 "${G2[@]}" --dependency=afterok:$P,afternotok:$F scripts/mamba/m_job.sbatch bash scripts/mamba/m4pre.sh resume)
V=$("${S[@]}" -J m_${TAG}_eval -t 04:00:00 --dependency=afterok:$P,afterany:$F:$R scripts/mamba/m_job.sbatch bash scripts/mamba/m4pre.sh eval)
echo "$TAG chain: pf=$P fit=$F resume=$R eval=$V"
mkdir -p /scratch/tanay/mamba/chains; echo "$P $F $R $V" > /scratch/tanay/mamba/chains/$TAG
