#!/bin/bash
# keep_watch.sh RUN JOBID: run.sh's keep_epochs for RUN (copy each epoch's last.ckpt to <run>/keep/) until JOBID ends.
# For fits already running with the pre-2026-12-12 run.sh (no built-in keeper), e.g. sfcE0_s42 r1.
set -uo pipefail
D=/ourdisk/hpc/ouhep/tanay/dont_archive/sfc/$1; J=$2
eval "$(sed -n '/^keep_epochs() {/,/^}/p' ~/research-log/sfc/run.sh)"
while squeue -h -j "$J" -o %T 2>/dev/null | grep -q .; do keep_epochs once; sleep 120; done
sleep 70; keep_epochs once; ls -la "$D/keep"
