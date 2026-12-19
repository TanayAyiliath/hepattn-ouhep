#!/bin/bash
# Test run.sh's keep_epochs + best-epoch selection on COPIES of E2 s42 ckpts in a scratch dir (never touches run dirs).
set -euo pipefail
T=/ourdisk/hpc/ouhep/tanay/dont_archive/sfc/_test_keep_$SLURM_JOB_ID; S=/ourdisk/hpc/ouhep/tanay/dont_archive/sfc/sfcE2_s42
mkdir -p "$T/runA/ckpts" "$T/pf_x/runP/ckpts" "$T/diag" "$T/diag_r1"
cp "$S/sfcE2_s42_20261212-T133053/ckpts/epoch=007-val_loss=4.56585.ckpt" "$T/runA/ckpts/last.ckpt"
cp "$S/sfcE2_s42_20261212-T133053/ckpts/epoch=007-val_loss=4.56585.ckpt" "$T/pf_x/runP/ckpts/last.ckpt"
touch -d '-5 min' "$T/runA/ckpts/last.ckpt" "$T/pf_x/runP/ckpts/last.ckpt"
cp "$S/diag/epochs.csv" "$T/diag/"; [ -e "$S/diag_r1/epochs.csv" ] && cp "$S/diag_r1/epochs.csv" "$T/diag_r1/"
D=$T; eval "$(sed -n '/^keep_epochs() {/,/^}/p' ~/research-log/sfc/run.sh)"
keep_epochs once; ls -la "$T/keep"
[ -e "$T/keep/epoch=007.ckpt" ] && [ ! -e "$T/keep/.tmp.ckpt" ] || { echo "TEST FAIL: keep"; exit 1; }
n=$(ls "$T/keep" | wc -l); keep_epochs once; [ "$(ls "$T/keep" | wc -l)" = "$n" ] || { echo "TEST FAIL: recopy"; exit 1; }
EP=$(sed -n "/^      EP=\$(python - \"\$D\" <<'PY'/,/^PY/p" ~/research-log/sfc/run.sh | sed '1d;$d' | python - "$D")
echo "best epoch (0-based) = $EP"; [ "$EP" = 5 ] || { echo "TEST FAIL: best epoch expected 5"; exit 1; }
rm -rf "$T"; echo "TEST PASS"
