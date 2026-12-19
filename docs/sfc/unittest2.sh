#!/bin/bash
# sfc-gpu vs cmp-v1, per test file, same GPU. Writes UNITTEST/<commit>.ok if every file that passes at cmp-v1 also
# passes at sfc-gpu and tests/utils/test_sfc.py passes (pre-existing cmp-v1 failures are reported, not blocking).
set -uo pipefail
SFCD=$HOME/research-log/sfc C=$(git -C "$HOME/hepattn-sfc" rev-parse HEAD); O=$SFCD/UNITTEST/cmp_$C
mkdir -p "$O"
{ echo "commit $C node $(hostname -s) gpu ${SFC_GPU_NAME:-?} $(date '+%F %T')"
  bash "$SFCD/unittest_files.sh" "$HOME/hepattn-sfc" "$O/sfc.tsv"
  bash "$SFCD/unittest_files.sh" "$HOME/hepattn-sfc-base" "$O/base.tsv"
  python3 - "$O" <<'PY'
import csv, sys
o = sys.argv[1]
r = lambda p: {x["file"]: x for x in csv.DictReader(open(p), delimiter="\t")}
s, b = r(f"{o}/sfc.tsv"), r(f"{o}/base.tsv")
ok = lambda x: x["rc"] in ("0", "5", "skip")
bad = []
print("| file | cmp-v1 | sfc-gpu |\n|---|---|---|")
for f in sorted(set(s) | set(b)):
    sv, bv = s.get(f, {"rc": "absent", "summary": ""}), b.get(f, {"rc": "absent", "summary": ""})
    if not (ok(sv) and ok(bv)):
        print(f"| {f} | rc {bv['rc']}: {bv['summary']} | rc {sv['rc']}: {sv['summary']} |")
    if not ok(sv) and (ok(bv) or bv["rc"] == "absent"):
        bad.append(f)
print("NEW FAILURES vs cmp-v1:", bad or "none")
sys.exit(1 if bad or not ok(s["tests/utils/test_sfc.py"]) else 0)
PY
  rc=$?; [ $rc = 0 ] && { echo PASS; touch "$SFCD/UNITTEST/$C.ok"; } || echo FAIL
} 2>&1 | tee "$SFCD/UNITTEST/$C.cmp.log"
grep -q '^PASS$' "$SFCD/UNITTEST/$C.cmp.log"
