#!/bin/bash
# Prep one TrackML zip (T approved 2026-12-11). Usage: prep_zip.sh N   (N = 2..5)
# jburzyns's directory is READ-ONLY for us: only unzip/read from it, never write there.
# 1. unzip train_N.zip -> /scratch/tanay/trackml_csv/train_N/   2. gzip CSVs (prep.py reads *.csv.gz, as for train_1)
# 3. unmodified src/hepattn/experiments/trackml/prep.py, 16 processes on disjoint event subsets -> /ourdisk/.../data_ext/train_N/
# 4. verify: 1770 events = zip's event ids, hits+parts per event, schema identical to train_1 parquet (data_all), and
#    (train_2 only) prep.py on train_1 event 1000 reproduces data_all's parquet exactly   5. delete the CSV dir.
set -euo pipefail
N=$1
SRC=/ourdisk/hpc/ouhep/jburzyns/dont_archive/TrackML/competitions/trackml-particle-identification
CSV=/scratch/tanay/trackml_csv; IN=$CSV/train_$N
OUT=/ourdisk/hpc/ouhep/tanay/dont_archive/data_ext/train_$N
REF=/ourdisk/hpc/ouhep/tanay/dont_archive/data_all/train
PREP=$WT/src/hepattn/experiments/trackml/prep.py
LOG=$HOME/research-log/tune/dataprep/train_$N.txt
NP=16
case "$OUT" in "$SRC"*) echo "FATAL: output inside jburzyns dir"; exit 1;; esac
t() { date +%s; }; T0=$(t)
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
: > "$LOG"; log "train_$N job $SLURM_JOB_ID node $(hostname -s) prep.py $(git -C "$WT" rev-parse --short HEAD):$(sha1sum "$PREP" | cut -c1-12)"
[ -e "$IN" ] && { log "FATAL: $IN exists (left by a previous job?)"; exit 1; }
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT")" ]; then log "FATAL: $OUT not empty"; exit 1; fi
mkdir -p "$CSV" "$OUT"
[ -s "$CSV/detectors.csv" ] || unzip -q -o "$SRC/detectors.zip" -d "$CSV"

T=$(t); unzip -q "$SRC/train_$N.zip" -d "$CSV"; log "unzip: $(( $(t)-T )) s, $(du -sh "$IN" | cut -f1)"
NEV=$(ls "$IN" | grep -c -- "-truth.csv$"); [ "$NEV" = 1770 ] || { log "FATAL: $NEV truth files"; exit 1; }
T=$(t); find "$IN" -name "*.csv" -print0 | xargs -0 pigz -1 -p "$SLURM_CPUS_PER_TASK"; log "gzip: $(( $(t)-T )) s, $(du -sh "$IN" | cut -f1)"

# disjoint event subsets in subdirs; prep.py takes detectors.csv from in_dir's parent
T=$(t); i=0
for ev in $(ls "$IN" | grep -- "-truth.csv.gz$" | sed 's/-truth.csv.gz//' | sort); do
  p=$IN/p$((i % NP)); mkdir -p "$p"; mv "$IN/$ev"-*.csv.gz "$p/"; i=$((i+1)); done
ln -sf "$CSV/detectors.csv" "$IN/detectors.csv"
PIDS=()
for k in $(seq 0 $((NP-1))); do python "$PREP" -i "$IN/p$k" -o "$OUT" > "$CSV/prep_${N}_p$k.log" 2>&1 & PIDS+=($!); done
RC=0; for p in "${PIDS[@]}"; do wait "$p" || RC=1; done   # explicit pids, no bare wait
log "prep.py x$NP: $(( $(t)-T )) s, rc=$RC, skipped lines: $(cat "$CSV"/prep_${N}_p*.log | grep -c Skipping || true)"
[ $RC = 0 ] || { log "FATAL: prep failed (CSV kept for inspection)"; exit 1; }

python - "$IN" "$OUT" "$REF" "$N" "$SRC" "$PREP" "$CSV" <<'PY' 2>&1 | tee -a "$LOG"
import sys, re, subprocess, tempfile, shutil, gzip, os
from pathlib import Path
import pandas as pd
IN, OUT, REF, N, SRC, PREP, CSV = sys.argv[1:]
want = sorted({re.sub(r"-truth.csv.gz$", "", f.name) for f in Path(IN).glob("p*/*-truth.csv.gz")})
hits = sorted(f.name[:-13] for f in Path(OUT).glob("*-hits.parquet")); parts = sorted(f.name[:-14] for f in Path(OUT).glob("*-parts.parquet"))
ok = (want == hits == parts) and len(want) == 1770
print(f"verify: events zip={len(want)} hits={len(hits)} parts={len(parts)} match={want == hits == parts} ids {want[0]}..{want[-1]}")
r_h = pd.read_parquet(f"{REF}/event000001000-hits.parquet"); r_p = pd.read_parquet(f"{REF}/event000001000-parts.parquet")
for ev in (want[0], want[len(want)//2], want[-1]):
    h = pd.read_parquet(f"{OUT}/{ev}-hits.parquet"); p = pd.read_parquet(f"{OUT}/{ev}-parts.parquet")
    same = list(h.dtypes.items()) == list(r_h.dtypes.items()) and list(p.dtypes.items()) == list(r_p.dtypes.items())
    print(f"  schema {ev}: hits {h.shape} parts {p.shape} same columns+dtypes as train_1: {same}; "
          f"volumes {sorted(h.volume_id.unique())[:3]}..; pid in parts: {h.particle_id[h.particle_id>0].isin(p.particle_id).mean():.4f}; nan {int(h.isna().sum().sum())}")
    ok &= same
if N == "2":  # reproduce train_1 event 1000 with the same prep.py and compare to data_all
    d = Path(tempfile.mkdtemp(dir=CSV)); (d / "ev").mkdir(); (d / "out").mkdir(); os.symlink(f"{CSV}/detectors.csv", d / "detectors.csv")
    for k in ("hits", "cells", "particles", "truth"):
        with open(f"{SRC}/train_1/event000001000-{k}.csv", "rb") as s, gzip.open(d / "ev" / f"event000001000-{k}.csv.gz", "wb", 1) as g: shutil.copyfileobj(s, g)
    subprocess.run([sys.executable, PREP, "-i", str(d / "ev"), "-o", str(d / "out")], check=True, capture_output=True)
    a = pd.read_parquet(d / "out/event000001000-hits.parquet"); b = pd.read_parquet(d / "out/event000001000-parts.parquet")
    # exact for ints/strings; floats to rtol 1e-12 (train_2 job 36863342: charge_sum/charge_frac differed by <= 5e-16 relative,
    # summation order in the cell-feature groupby; everything else bit-identical)
    import numpy as np
    def cmp(x, y):
        if list(x.columns) != list(y.columns) or not x.index.equals(y.index) or list(x.dtypes) != list(y.dtypes): return False, None
        worst = 0.0
        for c in x.columns:
            u, v = x[c].to_numpy(), y[c].to_numpy()
            if np.issubdtype(u.dtype, np.floating):
                d = np.abs(u - v) / np.maximum(np.abs(v), 1e-300); d = d[~(np.isnan(u) & np.isnan(v))]
                worst = max(worst, float(d.max()) if d.size else 0.0)
            elif not (u == v).all(): return False, c
        return worst <= 1e-12, worst
    eh, wh = cmp(a, r_h); ep, wp = cmp(b, r_p)
    print(f"  reproduce train_1 event000001000 with this prep.py: hits match={eh} (max rel float diff {wh}) parts match={ep} (max rel {wp})"); ok &= eh and ep
    shutil.rmtree(d)
print("VERIFY", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
PY
VRC=${PIPESTATUS[0]}
[ "$VRC" = 0 ] || { log "FATAL: verify failed (CSV kept)"; exit 1; }
rm -rf "$IN" "$CSV"/prep_${N}_p*.log; log "CSV deleted: $IN"
log "DONE train_$N: total $(( $(t)-T0 )) s; parquet $(du -sh "$OUT" | cut -f1) in $OUT; /ourdisk free $(df -h /ourdisk/hpc/ouhep | awk 'NR==2{print $4}')"
