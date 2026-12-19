#!/bin/bash
# wait_steps.sh N RUN...: block until each run's diag/steps.csv has >= N steps (or its pffit job is gone), then print s/step.
N=$1; shift
for R in "$@"; do
  F=/ourdisk/hpc/ouhep/tanay/dont_archive/sfc/$R/diag/steps.csv J=$(cut -d' ' -f1 "$HOME/research-log/sfc/chains/$R")
  until [ -s "$F" ] && [ "$(($(wc -l < "$F") - 1))" -ge "$N" ] || ! squeue -h -j "$J" | grep -q .; do sleep 120; done
  python3 - "$F" "$R" <<'PY'
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
t = [float(x["t_s"]) for x in r]
k = min(100, len(t) - 1)
print(f"{sys.argv[2]}: {len(r)} steps, last loss {float(r[-1]['loss']):.3f}, s/step over last {k}: {(t[-1] - t[-1 - k]) / k:.2f}, first 50: {(t[min(50, len(t) - 1)] - t[0]) / max(1, min(50, len(t) - 1)):.2f}")
PY
done
