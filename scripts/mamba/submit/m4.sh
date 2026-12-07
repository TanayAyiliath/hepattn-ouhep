#!/bin/bash
# Item 2 chain (one GPU at a time): pf -> fit (afterok pf) -> resume once (afternotok fit) -> eval (afterany fit+resume).
# Env: F3STEM, R0_CFG, M4_CFG, optional R0_CKPT (all from ~/research-log/run0_handoff.md).
set -euo pipefail
cd "$HOME/hepattn-mamba"
: "${F3STEM:?}" "${R0_CFG:?}" "${M4_CFG:?}"
E=ALL,F3STEM=$F3STEM,R0_CFG=$R0_CFG,M4_CFG=$M4_CFG${R0_CKPT:+,R0_CKPT=$R0_CKPT}
S=(sbatch --parsable --comment=chain:m4 --kill-on-invalid-dep=yes --export=$E)
P=$("${S[@]}" -J m_m4_pf -t 01:30:00 scripts/mamba/m_job.sbatch bash scripts/mamba/m4.sh pf)
F=$("${S[@]}" -J m_m4_fit -t 2-00:00:00 --dependency=afterok:$P scripts/mamba/m_job.sbatch bash scripts/mamba/m4.sh fit)
R=$("${S[@]}" -J m_m4_resume -t 2-00:00:00 --dependency=afterok:$P,afternotok:$F scripts/mamba/m_job.sbatch bash scripts/mamba/m4.sh resume)
V=$("${S[@]}" -J m_m4_eval -t 06:00:00 --dependency=afterok:$P,afterany:$F:$R scripts/mamba/m_job.sbatch bash scripts/mamba/m4.sh eval)
echo "m4 chain: pf=$P fit=$F resume=$R eval=$V"
mkdir -p /scratch/tanay/mamba/M4; echo "$P $F $R $V" > /scratch/tanay/mamba/M4/CHAIN_IDS
