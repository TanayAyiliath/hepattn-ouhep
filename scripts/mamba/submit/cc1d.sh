#!/bin/bash
# Item 1 chain: GPU check (afterok fetch) -> CPU install. FETCH=<fetch job id> in the environment.
set -euo pipefail
cd "$HOME/hepattn-mamba"
: "${FETCH:?}"
DEP=(--dependency=afterok:$FETCH); [ "$(sacct -j $FETCH -X -n -o State | tr -d ' ')" = COMPLETED ] && DEP=()  # fetch already done
G=$(sbatch --parsable -J m_cc1d_gpu -t 01:00:00 --comment=chain:cc1d "${DEP[@]}" --kill-on-invalid-dep=yes \
      scripts/mamba/m_job.sbatch bash scripts/mamba/cc1d_gpu.sh)
I=$(sbatch --parsable -J m_cc1d_inst -t 00:15:00 --dependency=afterok:$G --kill-on-invalid-dep=yes \
      scripts/mamba/m_cpu.sbatch bash scripts/mamba/cc1d_install.sh)
echo "cc1d chain: gpu=$G install=$I"
echo "$G $I" > /scratch/tanay/mamba/cc1d/CHAIN_IDS
