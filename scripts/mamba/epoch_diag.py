"""Per-epoch diagnosis from hepdiag steps.csv/epochs.csv: train loss (mean), val loss, LR (last step), median grad norm, non-finite steps.
Usage: epoch_diag.py <diag_dir> [<diag_dir2> ...] --labels A B   -> markdown table, side by side."""
import argparse, csv, math, statistics as st
from collections import defaultdict
p = argparse.ArgumentParser(); p.add_argument("dirs", nargs="+"); p.add_argument("--labels", nargs="+"); a = p.parse_args()
def load(d):
    S = list(csv.DictReader(open(f"{d}/steps.csv"))); E = {int(float(r["epoch"])): r for r in csv.DictReader(open(f"{d}/epochs.csv"))}
    by = defaultdict(list)
    for r in S: by[int(r["epoch"])].append(r)
    out = {}
    for e, rs in sorted(by.items()):
        L = [float(r["loss"]) for r in rs]; G = [float(r["grad_norm"]) for r in rs]
        nf = sum(1 for r, l, g in zip(rs, L, G) if not (math.isfinite(l) and math.isfinite(g)) or r["grad_finite"] not in ("1", "True", "true", "1.0"))
        fin = [l for l in L if math.isfinite(l)]
        out[e] = dict(n=len(rs), tl=st.mean(fin) if fin else float("nan"), lr=float(rs[-1]["lr"]), g=st.median([g for g in G if math.isfinite(g)]),
                      nf=nf, vl=float(E[e]["val/loss"]) if e in E else float("nan"))
    return out
D = [load(d) for d in a.dirs]; labs = a.labels or a.dirs
hdr = "| epoch | " + " | ".join(f"{l} train loss | {l} val loss | {l} LR | {l} grad med | {l} non-finite" for l in labs) + " |"
print(hdr); print("|---" * (1 + 5 * len(D)) + "|")
for e in range(max(max(d) for d in D) + 1):
    cells = []
    for d in D:
        x = d.get(e)
        cells += [f"{x['tl']:.4f}", f"{x['vl']:.4f}", f"{x['lr']:.3e}", f"{x['g']:.3f}", f"{x['nf']}/{x['n']}"] if x else ["", "", "", "", ""]
    print(f"| {e} | " + " | ".join(cells) + " |")
