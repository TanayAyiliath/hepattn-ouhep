#!/bin/bash
# Pre-compute login-node gates (run.sh gate) for the given runs, in order: gate_all.sh "E0:42 E2:42 ..."
# submit_run.sh reuses a GATE_OK whose code tree and saved-config hash still match.
SFCD=$HOME/research-log/sfc WT=$HOME/hepattn-sfc
ENV=$(cat /scratch/tanay/mamba/MAMBA_ENV)
export PATH="$ENV/bin:$PATH" PYTHONPATH="$SFCD/pyboot:$WT/src:$WT/scripts/mamba" WT SFCD
unset CC CXX
cd "$WT"
for rs in $1; do
  RID=${rs%:*} SEED=${rs#*:}
  if bash "$SFCD/run.sh" gate "$RID" "$SEED" > "$SFCD/logs/gate_sfc${RID}_s$SEED.log" 2>&1; then r=PASS; else r=FAIL; fi
  echo "$(date '+%F %T') gate sfc${RID}_s$SEED $r"
done
