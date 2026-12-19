#!/bin/bash
# sfc CPU job (no GPU): sbatch -J sfc_<name> -t HH:MM:SS cpu_job.sbatch <command...>
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/ourdisk/hpc/ouhep/tanay/dont_archive/sfc/logs/%x_%j.out
#SBATCH --error=/ourdisk/hpc/ouhep/tanay/dont_archive/sfc/logs/%x_%j.err
set -euo pipefail
unset CC CXX
export PYTHONUNBUFFERED=1 WT=$HOME/hepattn-sfc TMPDIR=/scratch/tanay/sfc/tmp
ENV=$(cat /scratch/tanay/mamba/MAMBA_ENV 2>/dev/null || ls -d /scratch/tanay/pixi-envs/hepattn-*/envs/mamba | head -1)
export PATH="$ENV/bin:$PATH" PYTHONPATH="$HOME/research-log/sfc/pyboot:$WT/src:$WT/scripts/mamba"
echo "job=$SLURM_JOB_ID node=$(hostname -s) commit=$(git -C "$WT" rev-parse HEAD) date=$(date '+%F %T')"
python -c "import hepattn,os,sys; print('hepattn from',hepattn.__file__); sys.exit(0 if os.path.realpath(hepattn.__file__).startswith(os.path.realpath(os.environ['WT']+'/src')+'/') else 'ABORT: hepattn not from WT')"
"$@"
