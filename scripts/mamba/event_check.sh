#!/bin/bash
# CPU: event_check.py for each config given. sbatch -J m_evchk -t 00:30:00 scripts/mamba/m_cpu.sbatch bash scripts/mamba/event_check.sh <cfg>...
set -uo pipefail
rc=0; for c in "$@"; do echo "=================="; python "$WT/scripts/mamba/event_check.py" "$c" --event "${EVENT:-1266}" || rc=1; done; exit $rc
