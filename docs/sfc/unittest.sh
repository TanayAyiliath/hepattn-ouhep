#!/bin/bash
# GPU unit tests for the sfc-gpu code tree: tests/utils/test_sfc.py first (incl. GPU flash + Mamba multi-order tests),
# then the whole existing suite. Writes UNITTEST/<commit>.ok only if both pass. Runs inside sfc_job.sbatch.
set -uo pipefail
# tests/experiments/tide/test_roi_charge.py is ignored: it imports numba, which the mamba env does not have (collection
# error in job 36884304; unrelated to sfc, same file and env as cmp-v1).
WT=$HOME/hepattn-sfc SFCD=$HOME/research-log/sfc C=$(git -C "$HOME/hepattn-sfc" rev-parse HEAD)
mkdir -p "$SFCD/UNITTEST"; L=$SFCD/UNITTEST/$C.log
{ echo "commit $C node $(hostname -s) gpu ${SFC_GPU_NAME:-?} $(date '+%F %T')"
  cd "$WT"
  python -m pytest -v -rs tests/utils/test_sfc.py; r1=$?
  echo "test_sfc rc=$r1"
  python -m pytest -q -rfEs -p no:cacheprovider -m 'not requiresdata' --ignore=tests/experiments/tide/test_roi_charge.py tests --durations=15; r2=$?
  echo "full suite rc=$r2"
  [ $r1 = 0 ] && [ $r2 = 0 ] && { echo PASS; touch "$SFCD/UNITTEST/$C.ok"; } || echo FAIL
} 2>&1 | tee "$L"
grep -q '^PASS$' "$L"
