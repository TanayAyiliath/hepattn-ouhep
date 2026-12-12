#!/bin/bash
# Once-per-code-tree Mamba unit tests (inside tune_job.sbatch, 1 GPU) -> UNITTEST/<commit>.{log,ok}
set -uo pipefail
C=$(git -C "$WT" rev-parse HEAD); U=$CMPD/UNITTEST; mkdir -p "$U"
echo "[$(date '+%F %T')] unit tests at $C"
(cd "$WT" && python -m pytest -q tests/models/test_mamba_encoder.py tests/models/test_wrapper_param_groups.py -k "split and not memeff1 or param_groups or single_group" -p no:cacheprovider) > "$U/$C.log" 2>&1; rc=$?
tail -3 "$U/$C.log"
if [ $rc = 0 ]; then echo "$C PASS $(date '+%F %T') job $SLURM_JOB_ID node $(hostname -s)" > "$U/$C.ok"; echo "PASS -> $U/$C.ok"
else echo "FAIL rc=$rc"; exit 1; fi
