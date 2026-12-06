#!/bin/bash
# m_bench2: unit tests for all MambaEncoder variants + encoder bench (full/split x mem_eff False/True, attn_compiled as reference).
#   sbatch -J m_bench2 -t 00:45:00 scripts/mamba/m_job.sbatch bash scripts/mamba/bench2.sh
set -uo pipefail
mkdir -p /scratch/tanay/mamba/bench2
pytest -v -s tests/models/test_mamba_encoder.py; T=$?; echo "UNIT TESTS exit=$T"
python scripts/mamba/bench_encoder.py --sizes 20000 40000 60000 \
    --kinds mamba_full mamba_full_memeff mamba_split mamba_split_memeff attn_compiled \
    --out /scratch/tanay/mamba/bench2/bench_$SLURM_JOB_ID.json; B=$?; echo "BENCH exit=$B"
exit $(( T || B ))
