#!/bin/bash
# Round 2, s42 only (T 2026-12-12): re-gate held T2_s42 for the new code tree (cc5a988), submit T6/A1/A2/A3 s42 chains.
# T3/T4 skipped (clipping already on: 0.1 norm, T confirmed). s2/s3 wait for the epoch-4 check and SPEEDUP.md.
CMPD=$HOME/research-log/tune; WT=$HOME/hepattn-tune; cd "$CMPD"
ENV=$(cat /scratch/tanay/mamba/MAMBA_ENV 2>/dev/null || ls -d /scratch/tanay/pixi-envs/hepattn-*/envs/mamba | head -1)
( export PATH="$ENV/bin:$PATH" PYTHONPATH="$CMPD/pyboot:$WT/src:$WT/scripts/mamba" WT CMPD; cd "$WT"; bash "$CMPD/run.sh" gate T2 42 ) > logs/gate_tuneT2_s42_regate.log 2>&1 &
for c in T6 A1 A2 A3; do bash submit_run.sh $c 42 > logs/submit_tune${c}_s42.log 2>&1 & done
wait $(jobs -p)
grep -E "GATE|LR CHECK|PASS in|sha256" logs/gate_tuneT2_s42_regate.log | tail -4
for c in T6 A1 A2 A3; do echo "== $c"; tail -3 logs/submit_tune${c}_s42.log; done
