#!/bin/bash
# Job wrapper for every sfc GPU job (~/research-log/sfc/SPEC.md). Code: ~/hepattn-sfc (branch sfc-gpu), mamba env.
#   sbatch -J sfcE0_s42_pffit ~/research-log/sfc/sfc_job.sbatch bash ~/research-log/sfc/run.sh pffit E0 42
# 1 GPU of any type in gpu / sooner_gpu_test (A100 / H100 / L40S / Ada); never ouhep_gpu (c1089/c1090).
#SBATCH --partition=gpu,sooner_gpu_test
#SBATCH --exclude=c1089,c1090
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --output=/ourdisk/hpc/ouhep/tanay/dont_archive/sfc/logs/%x_%j.out
#SBATCH --error=/ourdisk/hpc/ouhep/tanay/dont_archive/sfc/logs/%x_%j.err

set -euo pipefail
echo "[$(date '+%F %T')] STAGE job start $SLURM_JOB_ID on $(hostname -s)"
IFS=: read -r -a _skip <<< "${SFC_SKIP_IF:-}"; for f in "${_skip[@]}"; do [ -n "$f" ] && [ -e "$f" ] && { echo "skip: $f exists"; exit 0; }; done
# SFC_SKIP_UNLESS=a:b:...: skip unless at least one exists (eval: FIT_DONE, or diag_r2 = last resume used -> run.sh evals
# the best val-loss epoch). Fixed 2026-12-19: was a single file (FIT_DONE), so the best-epoch fallback never ran (sfcE2_s2).
if [ -n "${SFC_SKIP_UNLESS:-}" ]; then
  IFS=: read -r -a _need <<< "$SFC_SKIP_UNLESS"; _ok=0; for f in "${_need[@]}"; do [ -n "$f" ] && [ -e "$f" ] && _ok=1; done
  [ $_ok = 1 ] || { echo "skip: none of $SFC_SKIP_UNLESS exists"; exit 0; }
fi
# CC/CXX are the C/C++ compiler variables (torch inductor/triton): never set them; labels use CMP_CC.
unset CC CXX
export PYTHONUNBUFFERED=1
export WT=$HOME/hepattn-sfc
export SFCD=$HOME/research-log/sfc
export SFC=/ourdisk/hpc/ouhep/tanay/dont_archive/sfc
export TRITON_CACHE_DIR=/scratch/tanay/sfc/triton_$SLURM_JOB_ID
export TMPDIR=/scratch/tanay/sfc/tmp
mkdir -p "$TRITON_CACHE_DIR" "$TMPDIR" "$SFC/logs"
ENV=$(cat /scratch/tanay/mamba/MAMBA_ENV 2>/dev/null || ls -d /scratch/tanay/pixi-envs/hepattn-*/envs/mamba | head -1)
# warm the cold Ceph cache on the compute node (as tune_job.sbatch, incl. the big CUDA extensions in site-packages)
find "$ENV"/lib/python3.12/site-packages/{torch,nvidia,triton,mamba_ssm,flash_attn} "$ENV"/lib/python3.12/site-packages/*.so \
     "$ENV"/lib/*.so* -type f -print0 2>/dev/null | xargs -0 -P 16 -n 50 cat > /dev/null || true
export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$SFCD/pyboot:$WT/src:$WT/scripts/mamba"  # pyboot/sitecustomize.py: hepattn from $WT, not the env's editable install
echo "[$(date '+%F %T')] STAGE env ready ($ENV)"

cd "$WT"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>&1 | sed -n 1p) || { echo "nvidia-smi rc=$?: $GPU_NAME"; GPU_NAME=unknown; }
echo "job=$SLURM_JOB_ID name=$SLURM_JOB_NAME partition=$SLURM_JOB_PARTITION node=$(hostname -s) gpus=${CUDA_VISIBLE_DEVICES:-none} gpu_type=\"$GPU_NAME\" date=$(date '+%F %T')"
echo "env=$ENV"
echo "code=$WT commit=$(git -C "$WT" rev-parse HEAD) dirty=$(git -C "$WT" status --porcelain --untracked-files=no | wc -l)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python - <<'PY'
import os, sys
import hepattn, torch
wt = os.path.realpath(os.path.join(os.environ["WT"], "src"))
print("hepattn from", hepattn.__file__)
if not os.path.realpath(hepattn.__file__).startswith(wt + os.sep):
    sys.exit(f"ABORT: hepattn imported from outside {wt}")
v = {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
for m in ("flash_attn", "mamba_ssm", "causal_conv1d", "lightning"):
    try:
        v[m] = __import__(m).__version__
    except Exception as e:
        v[m] = f"absent ({type(e).__name__})"
print("versions:", v)
print("gpus:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY
[ "$(git -C "$WT" status --porcelain --untracked-files=no | wc -l)" = 0 ] || { echo "ABORT: $WT has uncommitted changes (commit first; every run records its commit)"; exit 1; }
export SFC_GPU_NAME="$GPU_NAME"
"$@"
