#!/bin/bash
set -euo pipefail
cd "$WT"; python scripts/mamba/param_count.py
