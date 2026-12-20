#!/bin/bash
# disk_cleanup.sh [--dry-run] [SFC_ROOT]   (T, 2026-12-19)
#  a) move <run>/eval_*_val.h5 of finished runs to SFC_ROOT/evals/<run>/: hardlink at the destination, verify size and
#     md5 of the first 100 MB on both names, then remove the source name (same filesystem: no data copied).
#  b) <run>/keep/epoch=NNN.ckpt of finished runs: delete all EXCEPT epochs 3, 5, 10 (1-based = files 002, 004, 009)
#     and the best-val epoch (lowest val/loss in diag*/epochs.csv). Never touches */ckpts/ (top-3 and last.ckpt).
# A run is finished when no squeue job named <run>_* exists. Only sfc*_s* dirs under SFC_ROOT are touched.
# Prints TSV lines: ACTION  path  size_bytes  note
set -euo pipefail
DRY=0; [ "${1:-}" = --dry-run ] && { DRY=1; shift; }
R=${1:-/ourdisk/hpc/ouhep/tanay/dont_archive/sfc}
md5_100m() { head -c 104857600 "$1" | md5sum | cut -d' ' -f1; }
live=$(squeue -u "$USER" -h -o %j 2>/dev/null || true)
for D in "$R"/sfc*_s*/; do
  D=${D%/}; run=$(basename "$D")
  if grep -q "^${run}_" <<< "$live"; then echo -e "SKIP\t$D\t0\tjob in queue"; continue; fi
  # a) eval h5
  for h in "$D"/eval_*_val.h5; do
    [ -e "$h" ] || continue
    dst=$R/evals/$run/$(basename "$h"); sz=$(stat -c %s "$h")
    if [ $DRY = 1 ]; then echo -e "MOVE(dry)\t$h -> $dst\t$sz\teval h5"; continue; fi
    mkdir -p "$(dirname "$dst")"; [ -e "$dst" ] && { echo -e "ERROR\t$dst\t0\texists"; exit 1; }
    m0=$(md5_100m "$h"); ln "$h" "$dst"
    [ "$(stat -c %s "$dst")" = "$sz" ] && [ "$(md5_100m "$dst")" = "$m0" ] || { echo -e "ERROR\t$dst\t0\tverify failed, source kept"; exit 1; }
    rm "$h"; echo -e "MOVED\t$h -> $dst\t$sz\teval h5, size ok, md5(100MB) $m0"
  done
  # b) keep/
  [ -d "$D/keep" ] || continue
  best=$(python3 - "$D" <<'PY'
import csv, glob, sys
v = {}
for f in glob.glob(sys.argv[1] + "/diag*/epochs.csv"):
    for r in csv.DictReader(open(f)): v[int(r["epoch"])] = float(r["val/loss"])
print("%03d" % min(v, key=v.get) if v else "none")
PY
)
  for k in "$D"/keep/epoch=*.ckpt; do
    [ -e "$k" ] || continue
    e=$(basename "$k" .ckpt); e=${e#epoch=}; sz=$(stat -c %s "$k")
    case $e in 002|004|009|"$best") echo -e "KEEP\t$k\t$sz\tepoch $((10#$e + 1)) (1-based)$([ "$e" = "$best" ] && echo ', best val')"; continue ;; esac
    if [ $DRY = 1 ]; then echo -e "DELETE(dry)\t$k\t$sz\tkept epoch $((10#$e + 1))"; else rm "$k"; echo -e "DELETED\t$k\t$sz\tkept epoch $((10#$e + 1))"; fi
  done
done
