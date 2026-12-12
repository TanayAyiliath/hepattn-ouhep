#!/bin/bash
# CPU job for Track N (no GPU): sbatch -J tuneN_<name> -t HH:MM:SS cpu_job.sbatch <command...>
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/logs/%x_%j.out
#SBATCH --error=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/logs/%x_%j.err
set -euo pipefail
unset CC CXX
export PYTHONUNBUFFERED=1 WT=$HOME/hepattn-tune TMPDIR=/scratch/tanay/tune/tmp
ENV=$(cat /scratch/tanay/mamba/MAMBA_ENV 2>/dev/null || ls -d /scratch/tanay/pixi-envs/hepattn-*/envs/mamba | head -1)
export PATH="$ENV/bin:$PATH" PYTHONPATH="$HOME/research-log/tune/pyboot:$WT/src:$WT/scripts/mamba"
echo "job=$SLURM_JOB_ID node=$(hostname -s) commit=$(git -C "$WT" rev-parse HEAD) date=$(date '+%F %T')"
"$@"
