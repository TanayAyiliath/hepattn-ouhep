#!/bin/bash
# test_eval_gate.sh: dry-run test of the eval wiring on COPIES (never real run dirs), no GPU / torch needed.
#  1) the sbatch-level gate (SFC_SKIP_IF / SFC_SKIP_UNLESS lines extracted from sfc_job.sbatch) for the eval job as
#     submit_run.sh submits it (SFC_SKIP_UNLESS=$D/FIT_DONE:$D/diag_r2): runs for FIT_DONE, for diag_r2 without FIT_DONE
#     (fit never completed -> best-epoch fallback), skips when neither exists (e.g. PF_FAILED, resumes still left).
#  2) run.sh eval's mode decision + best-epoch selector (extracted from run.sh) on a copy of sfcE2_s2's epochs.csv:
#     expects fallback with best epoch 2 (0-based) = epoch 3.
set -uo pipefail
SFCD=${SFCD:-$HOME/research-log/sfc}; SRC=/ourdisk/hpc/ouhep/tanay/dont_archive/sfc/sfcE2_s2
T=$(mktemp -d "${TMPDIR:-/tmp}/sfc_evalgate.XXXX"); trap 'rm -rf "$T"' EXIT
GATE=$(sed -n '/^IFS=: read -r -a _skip/,/^fi$/p' "$SFCD/sfc_job.sbatch")
grep -q "SFC_SKIP_UNLESS" <<< "$GATE" || { echo "FAIL: gate lines not found in sfc_job.sbatch"; exit 1; }
grep -q 'SFC_SKIP_UNLESS=$D/FIT_DONE:$D/diag_r2' "$SFCD/submit_run.sh" || { echo "FAIL: submit_run.sh eval does not pass FIT_DONE:diag_r2"; exit 1; }
gate() {  # $1 = run dir copy; prints RUN or SKIP
  ( SFC_SKIP_IF=""; SFC_SKIP_UNLESS="$1/FIT_DONE:$1/diag_r2"; eval "$GATE"; echo RUN ) | tail -1 | sed 's/^skip:.*/SKIP/'
}
F=0; chk() { [ "$2" = "$3" ] && echo "ok   $1: $2" || { echo "FAIL $1: got $2, want $3"; F=1; }; }
mkdir -p "$T/done" "$T/r2only/diag_r2" "$T/none" "$T/pffail" "$T/r1only/diag_r1"
touch "$T/done/FIT_DONE" "$T/pffail/PF_FAILED"
chk "FIT_DONE" "$(gate "$T/done")" RUN
chk "diag_r2 only (fit never completed)" "$(gate "$T/r2only")" RUN
chk "nothing" "$(gate "$T/none")" SKIP
chk "PF_FAILED" "$(gate "$T/pffail")" SKIP
chk "diag_r1 only (resume left)" "$(gate "$T/r1only")" SKIP
# 2) run.sh eval mode + best epoch on a copy of sfcE2_s2
D=$T/e2s2; mkdir -p "$D"; for s in diag diag_r1 diag_r2; do mkdir -p "$D/$s"; cp "$SRC/$s/epochs.csv" "$D/$s/"; done
SEL=$(sed -n "/^      EP=\$(python - \"\$D\" <<'PY'/,/^PY/p" "$SFCD/run.sh" | sed '1d;$d')
[ -n "$SEL" ] || { echo "FAIL: selector not found in run.sh"; exit 1; }
if [ -e "$D/FIT_DONE" ]; then MODE=ep9; elif [ -e "$D/diag_r2" ]; then MODE=fallback; else MODE=skip; fi
chk "run.sh mode for sfcE2_s2 copy" "$MODE" fallback
chk "best epoch (0-based) for sfcE2_s2 copy" "$(python3 - "$D" <<< "$SEL")" 2
grep -q 'elif \[ -e "$D/diag_r2" \]' "$SFCD/run.sh" || { echo "FAIL: run.sh eval fallback condition changed"; F=1; }
[ $F = 0 ] && echo "TEST PASS" || { echo "TEST FAIL"; exit 1; }
