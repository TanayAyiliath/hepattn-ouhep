#!/bin/bash
# Memory probe (throwaway, results discarded except memory): 1 epoch over all train events + full val with a run's saved
# config, 1 GPU, mdiag.MemProbe records torch.cuda.max_memory_allocated per batch. Weights/ckpts of the probe are not used.
#   sbatch -J m_memprobe_<tag> -t 01:00:00 scripts/mamba/m_job.sbatch bash scripts/mamba/memprobe.sh <tag> <run config.yaml> <run_script>
set -euo pipefail
TAG=$1; CFG=$2; SCRIPT=$3
source "$WT/scripts/mamba/args.sh"
export PYTHONPATH="$WT/scripts/mamba:$PYTHONPATH"
OUT=/scratch/tanay/mamba/memprobe/${TAG}_$SLURM_JOB_ID; mkdir -p "$OUT"
export MEMPROBE_OUT=$OUT HEPDIAG_OUT=$OUT/hepdiag
echo "config=$CFG"; grep -E '^  (precision|devices|input_dtype|max_epochs):' "$CFG"
python "$EXP/$SCRIPT" fit --config "$CFG" --trainer.default_root_dir="$OUT" --trainer.devices=1 --trainer.max_epochs=1 \
    --trainer.callbacks+=mdiag.MemProbe
