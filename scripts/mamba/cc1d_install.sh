#!/bin/bash
# Item 1 step 3 of 3, CPU job: if cc1d_gpu.sh decided install=yes, copy the unpacked wheel (package + dist-info) into
# the WORKTREE's mamba env site-packages (never the benchmark env), record it, and verify the import on CPU.
# install=no: leave the env as it is.
#   sbatch -J m_cc1d_inst -t 00:15:00 --dependency=afterok:<gpu> scripts/mamba/m_cpu.sbatch bash scripts/mamba/cc1d_install.sh
set -euo pipefail
D=/scratch/tanay/mamba/cc1d; cat "$D/DECISION"
ENV=$(cat /scratch/tanay/mamba/MAMBA_ENV); SP=$ENV/lib/python3.12/site-packages
case "$ENV" in /scratch/tanay/pixi-envs/hepattn-5198605959343780126/envs/mamba) ;; *) echo "ABORT: unexpected env $ENV"; exit 1;; esac
grep -q 'install=yes' "$D/DECISION" || { echo "install=no -> env unchanged"; exit 0; }
[ -e "$SP/causal_conv1d" ] && { echo "already installed"; ls -d "$SP"/causal_conv1d*; exit 0; }
( cd "$D/overlay" && ls -A ) | tee "$D/installed_files.txt"
cp -a "$D"/overlay/. "$SP"/
echo "installed into $SP from $(cat "$D/WHEEL") (sha256 $(cut -d' ' -f1 "$D/WHEEL.sha256"))" | tee "$D/INSTALLED"
python -c "import causal_conv1d; print('causal_conv1d', causal_conv1d.__version__, causal_conv1d.__file__)" || echo "WARN: CPU-node import failed (GPU jobs will show)"
echo "INSTALL DONE"
