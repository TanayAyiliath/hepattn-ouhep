"""Run 2 vs M4-pre per-epoch val loss (+ train-loss / non-finite summary). CPU, light.
Run 2 val loss per epoch comes from its checkpoint names (save_top_k -1: one ckpt per epoch); M4-pre from TrackDiag.
Usage: python m4pre_table.py [R2_RUN_DIR] [M4PRE_DIAG_DIR]"""
import csv, glob, math, re, statistics, sys
from collections import defaultdict

r2 = sys.argv[1] if len(sys.argv) > 1 else glob.glob("/scratch/tanay/logs/run00/run2/run2_fit/TRK-*")[0]
md = sys.argv[2] if len(sys.argv) > 2 else "/scratch/tanay/mamba/M4pre/fit/diag"
r2v = {}
for p in glob.glob(f"{r2}/ckpts/epoch=*-val_loss=*.ckpt"):
    m = re.search(r"epoch=(\d+)-val_loss=([0-9.]+)\.ckpt$", p)
    if m: r2v[int(m.group(1))] = float(m.group(2))
mv = {int(r["epoch"]): float(r["val/loss"]) for r in csv.DictReader(open(f"{md}/epochs.csv"))}
steps = list(csv.DictReader(open(f"{md}/steps.csv")))
tr = defaultdict(list); nf = defaultdict(int)
for s in steps:
    e = int(s["epoch"]); l = float(s["loss"])
    bad = not math.isfinite(l) or s["grad_finite"] not in ("1", "True", "1.0")
    nf[e] += bad
    if math.isfinite(l): tr[e].append(l)
print("| epoch | Run 2 val loss | M4-pre val loss | M4-pre / Run 2 | M4-pre median train loss | M4-pre non-finite steps |")
print("|---|---|---|---|---|---|")
for e in sorted(set(r2v) | set(mv)):
    a, b = r2v.get(e), mv.get(e)
    ratio = f"{b / a:.2f}" if a and b else "–"
    print(f"| {e} | {a:.4f} | " if a else f"| {e} | – | ", end="")
    print(f"{b:.4f} | {ratio} | {statistics.median(tr[e]):.3f} | {nf[e]} |" if b is not None else "– | – | – | – |")
print(f"\nM4-pre: {len(steps)} optimizer steps logged (rank 0), non-finite (loss or grad) {sum(nf.values())}; "
      f"best val loss {min(mv.values()):.4f} at epoch {min(mv, key=mv.get)}. Run 2 best {min(r2v.values()):.4f} at epoch {min(r2v, key=r2v.get)}.")
