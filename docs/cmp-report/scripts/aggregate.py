"""Aggregate ~/research-log/cmp/results/*.json into markdown tables (printed; RESULTS.md is assembled from this output).
  python aggregate.py [--refs refs.json] [--timing timing.json]
Per-run table, per-model mean +- std over seeds (sample std, ddof=1; n shown), per-event bootstrap 95% CI on eff_dm per run,
reference rows (M4 1-GPU, a1000) from refs.json, timing table from timing.json."""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.expanduser("~/research-log/cmp/results"))
ap.add_argument("--refs", default=None)
ap.add_argument("--timing", default=None)
a = ap.parse_args()
R = {}
for f in sorted(glob.glob(f"{a.results}/cmp*_s*.json")):
    r = json.load(open(f))
    R[r["run"]] = r
NOTE = "_Checkpoint chosen on val loss and scored on the same 354 val events (no separate test split)._"
K = ["eff_dm", "eff_lhc", "eff_perfect", "fake_dm", "fake_lhc", "dup", "val_p0.5_eff"]


def fmt(v, d=4):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def hms(s):
    return "-" if not s else f"{int(s // 3600)}:{int(s % 3600 // 60):02d}"


print("## Per run\n")
print(NOTE + "\n")
print("| run | " + " | ".join(K) + " | eff_dm 95% CI (bootstrap over events) | best epoch | best val loss | s/epoch | fit wall | hangs/resumes |")
print("|---" * (len(K) + 7) + "|")
order = sorted(R, key=lambda r: (r[3], {"42": 0, "2": 1, "3": 2}.get(r.split("_s")[1], 9)))
for run in order:
    r = R[run]
    ci = r.get("eff_dm_boot95") or [None, None]
    print(f"| {run} | " + " | ".join(fmt(r.get(k)) for k in K)
          + f" | [{fmt(ci[0])}, {fmt(ci[1])}] | {r.get('best_epoch')} | {fmt(r.get('best_val_loss'))} | {fmt(r.get('s_per_epoch_train_median'), 0)}"
          + f" | {hms(r.get('wall_s_total_fit'))} | {r.get('hangs', 0)}/{r.get('resumes', 0)} |")
print("\n## Per model (mean +- std over seeds)\n")
print(NOTE + "\n")
print("| model | n seeds | " + " | ".join(K) + " | best val loss |")
print("|---" * (len(K) + 3) + "|")
for m in "ABC":
    runs = [R[r] for r in order if r.startswith(f"cmp{m}_")]
    if not runs:
        print(f"| {m} | 0 | " + " | ".join("pending" for _ in K) + " | pending |")
        continue
    cells = []
    for k in K + ["best_val_loss"]:
        v = np.array([x.get(k) for x in runs if x.get(k) is not None], dtype=float)
        cells.append("-" if not len(v) else (f"{v.mean():.4f} +- {v.std(ddof=1):.4f}" if len(v) > 1 else f"{v[0]:.4f} (n=1)"))
    print(f"| {m} | {len(runs)} ({', '.join(x['run'].split('_')[1] for x in runs)}) | " + " | ".join(cells) + " |")
if a.refs and os.path.exists(a.refs):
    print("\n## Reference rows (not part of the matrix)\n")
    print("| ref | setup | " + " | ".join(K) + " |")
    print("|---" * (len(K) + 2) + "|")
    for name, r in json.load(open(a.refs)).items():
        print(f"| {name} | {r.get('setup', '')} | " + " | ".join(fmt(r.get(k)) for k in K) + " |")
for tab, lab in (("pt_table", "pT [GeV]"), ("eta_table", "eta")):
    print(f"\n## eff_dm vs {lab} (per model mean +- std over seeds; conditional on the filter / end-to-end)\n")
    bins = None
    for m in "ABC":
        runs = [R[r] for r in order if r.startswith(f"cmp{m}_")]
        if runs:
            bins = list(runs[0][tab])
            break
    if not bins:
        continue
    print("| model | " + " | ".join(bins) + " |")
    print("|---" * (len(bins) + 1) + "|")
    for m in "ABC":
        runs = [R[r] for r in order if r.startswith(f"cmp{m}_")]
        if not runs:
            continue
        cells = []
        for b in bins:
            c = np.array([x[tab][b]["eff_dm"] for x in runs])
            e = np.array([x[tab][b]["eff_dm_e2e"] or np.nan for x in runs])
            sd = (lambda v: f" +- {v.std(ddof=1):.3f}" if len(v) > 1 else "")
            cells.append(f"{c.mean():.3f}{sd(c)} / {e.mean():.3f}{sd(e)}")
        print(f"| {m} | " + " | ".join(cells) + " |")
    r0 = next(iter(R.values()))
    print("\nfilter keep (same filter for all runs): " + ", ".join(f"{b}: {r0[tab][b]['filter_keep']:.4f}" for b in bins))
if a.timing and os.path.exists(a.timing):
    t = json.load(open(a.timing))
    print("\n## Timing (1 GPU, one node, median over 50 val events)\n")
    print(t.get("note", ""))
    print("\n| model | ckpt | encoder ms | decoder ms | whole forward ms | peak memory MiB |")
    print("|---|---|---|---|---|---|")
    for m, r in t["models"].items():
        print(f"| {m} | {os.path.basename(r['ckpt'])} | {fmt(r['enc_ms'], 1)} | {fmt(r['dec_ms'], 1)} | {fmt(r['fwd_ms'], 1)} | {fmt(r['peak_mib'], 0)} |")
    if "scan" in t:
        hs = sorted({int(h) for r in t["scan"].values() for h in r})
        print("\n| model | " + " | ".join(f"{h // 1000}k hits fwd ms" for h in hs) + " |")
        print("|---" * (len(hs) + 1) + "|")
        for m, r in t["scan"].items():
            print(f"| {m} | " + " | ".join(fmt(r.get(str(h), {}).get("fwd_ms"), 1) for h in hs) + " |")
