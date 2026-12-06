#!/bin/bash
# Re-run only the order check of an M3 job on its saved eval h5 (CPU). Args: <eval.h5> <run config.yaml> [order_check args...]
set -euo pipefail
export PYTHONPATH="$WT/scripts/mamba:$PYTHONPATH"
python "$WT/scripts/mamba/order_check.py" "$@"
