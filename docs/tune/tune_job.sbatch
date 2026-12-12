#!/bin/bash
# Job wrapper for every mamba-tune job (~/research-log/tune/SPEC.md). Code: ~/hepattn-tune (branch mamba-tune), mamba env.
#   sbatch -J tuneS1_s42_fit ~/research-log/tune/tune_job.sbatch bash ~/research-log/tune/run.sh fit S1 42
# Default: 2 GPUs (DDP, one task per GPU). For 1-GPU jobs (eval, timing): --gres=gpu:RTX6000:1 --ntasks=1 --ntasks-per-node=1
#SBATCH --partition=ouhep_gpu,gpu
#SBATCH --gres=gpu:RTX6000:2
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --output=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/logs/%x_%j.out
#SBATCH --error=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/logs/%x_%j.err

set -euo pipefail
echo "[$(date '+%F %T')] STAGE job start $SLURM_JOB_ID on $(hostname -s)"
# resume / eval slots (submit_run.sh v2): leave before any env set-up when they are not needed
IFS=: read -r -a _skip <<< "${TUNE_SKIP_IF:-}"; for f in "${_skip[@]}"; do [ -n "$f" ] && [ -e "$f" ] && { echo "skip: $f exists"; exit 0; }; done
[ -n "${TUNE_SKIP_UNLESS:-}" ] && [ ! -e "$TUNE_SKIP_UNLESS" ] && { echo "skip: no $TUNE_SKIP_UNLESS"; exit 0; }
# CC/CXX are the C/C++ compiler variables (torch inductor/triton). A label exported as CC broke cmpA_s42/cmpC_s42 pf;
# STATUS labels use CMP_CC. Never let a stray CC/CXX reach a job.
unset CC CXX
export PYTHONUNBUFFERED=1
export WT=$HOME/hepattn-tune
export CMPD=$HOME/research-log/tune
export CMP=/ourdisk/hpc/ouhep/tanay/dont_archive/tune
export TRITON_CACHE_DIR=/scratch/tanay/tune/triton_$SLURM_JOB_ID
export TMPDIR=/scratch/tanay/tune/tmp
mkdir -p "$TRITON_CACHE_DIR" "$TMPDIR" "$CMP/logs"
ENV=$(cat /scratch/tanay/mamba/MAMBA_ENV 2>/dev/null || ls -d /scratch/tanay/pixi-envs/hepattn-*/envs/mamba | head -1)
PACK=/scratch/tanay/tune/envpack/mamba_env.tar.zst
# TUNE_ENV_MODE=pack: extract the packed env (one sequential read from /scratch) to node-local /lscratch/$JOB and run
# from there (see SPEC.md for the timing that chose the default); ceph: run the env in place after a cache warm-up.
if [ "${TUNE_ENV_MODE:-ceph}" = pack ] && [ -d "/lscratch/$SLURM_JOB_ID" ] && [ -s "$PACK" ]; then
  mkdir -p "/lscratch/$SLURM_JOB_ID/env"
  # wait on the pipeline only (no bare `wait`)
  zstd -T8 -dc "$PACK" | tar -C "/lscratch/$SLURM_JOB_ID/env" -xf - && ENV=/lscratch/$SLURM_JOB_ID/env/mamba || echo "pack extract failed -> Ceph env"
  export TRITON_CACHE_DIR=/lscratch/$SLURM_JOB_ID/triton; mkdir -p "$TRITON_CACHE_DIR"
else
  # warm the cold Ceph cache on the compute node (never on the login node); includes the two big CUDA extensions that
  # live directly in site-packages (flash_attn_2_cuda 1.0 GB, selective_scan_cuda 0.4 GB), missed before 2026-12-10
  find "$ENV"/lib/python3.12/site-packages/{torch,nvidia,triton,mamba_ssm,flash_attn} "$ENV"/lib/python3.12/site-packages/*.so \
       "$ENV"/lib/*.so* -type f -print0 2>/dev/null | xargs -0 -P 16 -n 50 cat > /dev/null || true
fi
export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$CMPD/pyboot:$WT/src:$WT/scripts/mamba"  # pyboot/sitecustomize.py: see there
echo "[$(date '+%F %T')] STAGE env ready ($ENV, mode ${TUNE_ENV_MODE:-ceph})"

cd "$WT"
echo "job=$SLURM_JOB_ID name=$SLURM_JOB_NAME partition=$SLURM_JOB_PARTITION node=$(hostname -s) gpus=${CUDA_VISIBLE_DEVICES:-none} date=$(date '+%F %T')"
echo "env=$ENV"
echo "code=$WT commit=$(git -C "$WT" rev-parse HEAD) describe=$(git -C "$WT" describe --tags --always) dirty=$(git -C "$WT" status --porcelain --untracked-files=no | wc -l)"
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
    except Exception as e:  # causal_conv1d is expected to be absent (Item 1: not installed)
        v[m] = f"absent ({type(e).__name__})"
print("versions:", v)
print("gpus:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY
[ "$(git -C "$WT" status --porcelain --untracked-files=no | wc -l)" = 0 ] || [ "${TUNE_ALLOW_DIRTY:-0}" = 1 ] || { echo "ABORT: $WT has uncommitted changes (commit first; every run records its commit)"; exit 1; }
"$@"
