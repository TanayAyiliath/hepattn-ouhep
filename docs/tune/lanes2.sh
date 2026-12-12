#!/bin/bash
# Round 2 (T 2026-12-12): T1, T2 x seeds 42/2/3 in 3 lanes, s42 first. T3/T4 skipped: clipping already on (0.1, norm).
set -uo pipefail
cd "$HOME/research-log/tune"
declare -A LAST=([1]= [2]= [3]=)
ORDER="1:T1:42 2:T2:42 3:T1:2 1:T2:2 2:T1:3 3:T2:3"
for x in $ORDER; do
  IFS=: read -r lane cell seed <<< "$x"
  out=$(bash submit_run.sh "$cell" "$seed" "${LAST[$lane]}" 2>&1); rc=$?
  echo "$(date '+%F %T') lane $lane tune${cell}_s$seed rc=$rc"; echo "$out" | tail -5
  fj=$(echo "$out" | sed -n 's/^FITJOBS=//p')
  [ $rc = 0 ] && [ -n "$fj" ] && LAST[$lane]=$fj || echo "  !! lane $lane: tune${cell}_s$seed not submitted"
done
echo LANES2_DONE
