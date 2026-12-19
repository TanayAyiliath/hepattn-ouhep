#!/bin/bash
# Per-file pytest run (each file in its own process, so a crash only takes out that file), on a given tree:
#   unittest_files.sh <tree> <out.tsv>       (inside sfc_job.sbatch; PYTHONPATH switched to <tree>/src)
# Used to compare sfc-gpu with a pristine cmp-v1 worktree (~/hepattn-sfc-base) on the same GPU.
set -uo pipefail
T=$1 OUT=$2
export PYTHONPATH="$HOME/research-log/sfc/pyboot:$T/src:$T/scripts/mamba"
cd "$T"
python -c "import hepattn; print('hepattn from', hepattn.__file__)"
echo -e "file\trc\tsummary" > "$OUT"
for f in $(find tests -name 'test_*.py' | sort); do
  [ "$f" = tests/experiments/tide/test_roi_charge.py ] && { echo -e "$f\tskip\tnumba missing in env" >> "$OUT"; continue; }
  log=$(python -X faulthandler -m pytest -q -rfE -p no:cacheprovider -m 'not requiresdata' "$f" 2>&1); rc=$?
  s=$(echo "$log" | grep -E "passed|failed|error|no tests ran" | tail -1)
  echo -e "$f\t$rc\t$s" >> "$OUT"
  if [ $rc != 0 ] && [ $rc != 5 ]; then echo "=== $f rc=$rc"; echo "$log" | grep -E "^(FAILED|ERROR)|Fatal Python|File \"|Error" | head -25; fi
done
