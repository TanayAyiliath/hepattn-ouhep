#!/bin/bash
# Generic Mamba-arm job. Usage:
#   sbatch -J m_<name> -t <HH:MM:SS> scripts/mamba/m_job.sbatch <command...>
# The command runs from the worktree root with the worktree's code first on the import path.
#SBATCH --partition=gpu
#SBATCH --gres=gpu:RTX6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --output=/scratch/tanay/mamba/logs/%x_%j.out
#SBATCH --error=/scratch/tanay/mamba/logs/%x_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
export WT=${WT:-$HOME/hepattn-mamba}
export TRITON_CACHE_DIR=/scratch/tanay/mamba/triton
export TMPDIR=/scratch/tanay/mamba/tmp
mkdir -p "$TRITON_CACHE_DIR" "$TMPDIR" /scratch/tanay/mamba/logs
# Env: $MAMBA_ENV, else the one recorded by the setup job (m_env), else the only mamba env.
ENV=${MAMBA_ENV:-$(cat /scratch/tanay/mamba/MAMBA_ENV 2>/dev/null || ls -d /scratch/tanay/pixi-envs/hepattn-*/envs/mamba | head -1)}
echo "env=$ENV"
export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$WT/src:${PYTHONPATH:-}"

# warm the cold Ceph cache on the compute node (never on the login node)
find "$ENV"/lib/python3.12/site-packages/{torch,nvidia,triton,mamba_ssm,flash_attn} -type f -print0 2>/dev/null | xargs -0 -P 16 -n 50 cat > /dev/null || true

cd "$WT"
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) commit=$(git rev-parse --short HEAD)"
python - <<'PY'
import hepattn, os, sys
wt = os.environ["WT"]
print("hepattn from", hepattn.__file__)
if not os.path.realpath(hepattn.__file__).startswith(os.path.realpath(wt)):
    sys.exit(f"ABORT: hepattn imported from outside the worktree {wt}")
PY
"$@"
