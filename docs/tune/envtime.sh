#!/bin/bash
# Env start-up timing + once-per-commit Mamba unit tests (1 GPU). Self-contained (does not use tune_job.sbatch).
#   sbatch -J tune_envtime -p ouhep_gpu,gpu --gres=gpu:RTX6000:1 -t 01:30:00 envtime.sh
# (order: A cold Ceph start first, then P pack, then B extract with O_DIRECT + import)
# A: env on Ceph (/scratch), as tune_job.sbatch: find|cat warm-up of torch/nvidia/triton/mamba_ssm/flash_attn, then
#    timed imports (fresh python). B: the packed env (tar.zst on /scratch) extracted to node-local /lscratch/$JOB, timed
#    imports from there; its tarball is read with O_DIRECT so the page cache filled by A and P does not help it.
# Then: Mamba unit tests with env B for the current commit -> ~/research-log/tune/UNITTEST/<commit>.{log,ok}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/logs/%x_%j.out
#SBATCH --error=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/logs/%x_%j.err
set -uo pipefail
unset CC CXX
export PYTHONUNBUFFERED=1
T0=$(date +%s); t() { echo "[t+$(( $(date +%s) - T0 ))s $(date '+%T')] $*"; }
ENVA=$(cat /scratch/tanay/mamba/MAMBA_ENV 2>/dev/null || ls -d /scratch/tanay/pixi-envs/hepattn-*/envs/mamba | head -1)
PACK=/scratch/tanay/tune/envpack/mamba_env.tar.zst
L=/lscratch/$SLURM_JOB_ID
WT=$HOME/hepattn-tune
export TRITON_CACHE_DIR=$L/triton TMPDIR=$L/tmp; mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"
t "node $(hostname -s) job $SLURM_JOB_ID partition $SLURM_JOB_PARTITION; lscratch: $(df -h --output=avail "$L" | tail -1)"
IMP='
import time, os, sys; t0 = time.time()
def s(m):
    t = time.time(); __import__(m); print(f"   import {m:45s} {time.time() - t:7.1f} s", flush=True)
for m in ("torch", "lightning", "flash_attn", "mamba_ssm", "hepattn.models.mamba_encoder", "hepattn.experiments.trackml.run_tracking"):
    s(m)
import torch; torch.cuda.init(); print("   cuda init + device", torch.cuda.get_device_name(0), flush=True)
print(f"   total {time.time() - t0:.1f} s; python {sys.executable}", flush=True)'
export PYTHONPATH="$HOME/research-log/tune/pyboot:$WT/src:$WT/scripts/mamba"

t "A: warm-up find|cat (as tune_job.sbatch v1: torch/nvidia/triton/mamba_ssm/flash_attn dirs only)"
find "$ENVA"/lib/python3.12/site-packages/{torch,nvidia,triton,mamba_ssm,flash_attn} -type f -print0 2>/dev/null | xargs -0 -P 16 -n 50 cat > /dev/null
t "A: warm-up done"
t "A: imports from Ceph env (cold node: the 2 big .so + everything outside the warmed dirs still cold)"; (cd "$WT" && "$ENVA/bin/python" -c "$IMP"); t "A: imports done"
t "A: 2nd run (warm)"; (cd "$WT" && "$ENVA/bin/python" -c "$IMP" | tail -1)
if [ ! -s "$PACK" ]; then
  t "P: pack $ENVA -> $PACK"; mkdir -p "$(dirname "$PACK")"
  tar -C "$(dirname "$ENVA")" -cf - "$(basename "$ENVA")" | zstd -T8 -3 -q -o "$PACK.tmp" && mv "$PACK.tmp" "$PACK"
  t "P: packed $(du -h "$PACK" | cut -f1)"
fi
t "B: extract $PACK ($(du -h "$PACK" | cut -f1)) to $L, read with O_DIRECT (bypasses the page cache filled by the pack step)"
mkdir -p "$L/env"; dd if="$PACK" iflag=direct bs=64M status=none | zstd -T8 -dc | tar -C "$L/env" -xf - || t "B: extract FAILED"
t "B: extracted ($(du -sh "$L/env/mamba" | cut -f1))"
ENVB=$L/env/mamba
t "B: imports from node-local env"; (cd "$WT" && "$ENVB/bin/python" -c "$IMP"); t "B: imports done"

C=$(git -C "$WT" rev-parse HEAD); U=$HOME/research-log/tune/UNITTEST; mkdir -p "$U"
t "unit tests (env B) at commit $C, tree dirty=$(git -C "$WT" status --porcelain --untracked-files=no | wc -l)"
(cd "$WT" && "$ENVB/bin/python" -m pytest -q tests/models/test_mamba_encoder.py -k "split and not memeff1" -p no:cacheprovider) > "$U/$C.log" 2>&1; rc=$?
tail -3 "$U/$C.log"
if [ $rc = 0 ] && [ "$(git -C "$WT" status --porcelain --untracked-files=no | wc -l)" = 0 ]; then
  echo "$C PASS $(date '+%F %T') job $SLURM_JOB_ID node $(hostname -s) env packed($PACK)" > "$U/$C.ok"; t "unit tests PASS -> $U/$C.ok"
else t "unit tests FAIL rc=$rc"; fi
rm -rf "$L/env"
t "done"
