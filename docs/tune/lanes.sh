#!/bin/bash
# Queue the rest of Track S in 3 lanes (each lane = one 2-GPU slot; a run's pffit waits afterany on the previous
# run's pffit:r1:r2 in its lane). Gates run one at a time on the login node (~18-20 min each, cold Ceph), in priority
# order (s42 first, then s2, then s3).
set -uo pipefail
cd "$HOME/research-log/tune"
declare -A LAST=([1]=$(cut -d' ' -f1-3 chains/tuneS1_s42 | tr ' ' :) [2]=$(cut -d' ' -f1-3 chains/tuneS2_s42 | tr ' ' :) [3]=36836396:36836397:36836398)
ORDER="1:S4:42 2:S5:42 3:S1:2 1:S2:2 2:S3:2 3:S4:2 1:S5:2 2:S1:3 3:S2:3 1:S3:3 2:S4:3 3:S5:3"
for x in $ORDER; do
  IFS=: read -r lane cell seed <<< "$x"
  [ "$cell$seed" = S442 ] && export SKIP_GATE=1 || unset SKIP_GATE
  out=$(bash submit_run.sh "$cell" "$seed" "${LAST[$lane]}" 2>&1); rc=$?
  echo "$(date '+%F %T') lane $lane tune${cell}_s$seed rc=$rc"; echo "$out" | tail -4
  fj=$(echo "$out" | sed -n 's/^FITJOBS=//p')
  [ $rc = 0 ] && [ -n "$fj" ] && LAST[$lane]=$fj || echo "  !! lane $lane: tune${cell}_s$seed not submitted; next run in this lane chains on the previous one"
done
echo LANES_DONE
