#!/bin/bash
# Item 1 step 2 of 3, ONE GPU job: pre-install reference + bench (no overlay), then unit tests, output comparison and
# bench with the causal_conv1d overlay (cc1d_fetch.sh) on PYTHONPATH. Writes /scratch/tanay/mamba/cc1d/DECISION:
#   setting=<pre_memeff0|post_memeff0|post_memeff1>  install=<yes|no>  memeff=<true|false>
# = the fastest setting (split encoder, fwd+bwd ms at 13k hits, bf16) that passes tests + output comparison.
#   sbatch -J m_cc1d_gpu -t 01:00:00 --dependency=afterok:<fetch> scripts/mamba/m_job.sbatch bash scripts/mamba/cc1d_gpu.sh
set -uo pipefail
D=/scratch/tanay/mamba/cc1d; OV=$D/overlay; B=$D/bench_$SLURM_JOB_ID; mkdir -p "$B"; rm -f "$D/DECISION"
BASE_PP=$PYTHONPATH
SZ=(--sizes 13000 20000 40000 60000)
echo "== PRE-INSTALL (no overlay)"
python scripts/mamba/cc1d_compare.py --mode ref || { echo "REF FAIL"; exit 1; }
python scripts/mamba/bench_encoder.py "${SZ[@]}" --kinds mamba_split --out "$B/pre.json" || { echo "PRE BENCH FAIL"; exit 1; }
echo "== POST-INSTALL (overlay $OV)"
export PYTHONPATH=$OV:$BASE_PP
python -c "import causal_conv1d, mamba_ssm.ops.triton.ssd_combined as s; print('causal_conv1d', causal_conv1d.__version__, causal_conv1d.__file__); print('fused fn', s.causal_conv1d_fwd_function)"
pytest -q -rs tests/models/test_mamba_encoder.py; T=$?; echo "UNIT TESTS (all variants, incl. mem-eff) exit=$T"
python scripts/mamba/cc1d_compare.py --mode post; C=$?; echo "COMPARE exit=$C"
python scripts/mamba/bench_encoder.py "${SZ[@]}" --kinds mamba_split mamba_split_memeff --out "$B/post.json"; P=$?; echo "POST BENCH exit=$P"
export PYTHONPATH=$BASE_PP
python - "$D" "$B" "$T" "$C" "$P" <<'PY'
import json, sys
D, B, T, C, P = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:])
pre = json.load(open(f"{B}/pre.json"))["results"]
post = json.load(open(f"{B}/post.json"))["results"] if P == 0 else []
cmp = json.load(open(f"{D}/compare.json"))["pass"] if C == 0 else {"False": False, "True": False}
rows = {("pre_memeff0", r["n_hits"]): r for r in pre} | {(("post_memeff1" if r["kind"].endswith("memeff") else "post_memeff0"), r["n_hits"]): r for r in post}
ok = {"pre_memeff0": True, "post_memeff0": T == 0 and cmp.get("False", False), "post_memeff1": T == 0 and cmp.get("True", False)}
print(f"{'setting':14s} {'n_hits':>7s} {'fwd ms':>8s} {'fwd+bwd ms':>11s} {'train peak GB':>13s}  passes")
for (s, n), r in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    print(f"{s:14s} {n:7d} {r.get('fwd_ms', float('nan')):8.2f} {r.get('fwd_bwd_ms', float('nan')):11.2f} {r.get('fwd_bwd_peak_GB', float('nan')):13.2f}  {ok[s]} {r.get('error', '')}")
cand = [(rows[(s, 13000)]["fwd_bwd_ms"], s) for s in ok if ok[s] and (s, 13000) in rows and "fwd_bwd_ms" in rows[(s, 13000)]
        and all("error" not in rows.get((s, n), {"error": 1}) for n in (13000, 20000, 40000, 60000))]
best = min(cand)[1]
line = f"setting={best} install={'no' if best == 'pre_memeff0' else 'yes'} memeff={'true' if best == 'post_memeff1' else 'false'}"
open(f"{D}/DECISION", "w").write(line + "\n")
print("DECISION:", line)
PY
cat "$D/DECISION" && echo "CC1D GPU DONE"
