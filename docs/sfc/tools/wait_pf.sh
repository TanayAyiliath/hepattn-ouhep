#!/bin/bash
# wait_pf.sh RUN PFFIT_JOB: block until STATUS.md reports the run's pre-flight result or the job leaves the queue.
R=$1 J=$2 S=$HOME/research-log/sfc/STATUS.md
until grep -E "\| $R \| pffit: (pre-flight|ABORT)" "$S" | grep -q . || ! squeue -h -j "$J" 2>/dev/null | grep -q .; do sleep 120; done
grep -E "\| $R \| pffit:" "$S" | tail -3; squeue -h -j "$J" -o "%i %T %N"
