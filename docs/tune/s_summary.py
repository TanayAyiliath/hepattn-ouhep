"""Build ~/research-log/tune/S_SUMMARY.md from results/tune*.json (+ cmpB_s* reference rows from the cmp results).

    python s_summary.py
"""
import json
import os
from glob import glob

R = os.path.expanduser("~/research-log/tune")
cells = {"S1": "LR x2, unmask false", "S2": "LR x4, unmask false", "S3": "LR x1, unmask true", "S4": "LR x2, unmask true",
         "S5": "LR x1, pct_start 0.01, unmask false", "S6": "LR x8, unmask false"}


def drop(v):
    for k in range(2, len(v)):
        for j in (k - 1, k - 2):
            if j >= 1 and v[j] - v[k] > 1.0 and v[k] < 3.5:
                return k, j
    return None


rows = []
for s in (42, 2, 3):
    b = json.load(open(os.path.expanduser(f"~/research-log/cmp/results/cmpB_s{s}.json")))
    v = b["val_loss_per_epoch"][:10]
    d = drop(v)
    rows.append(("cmpB (x1, false)", s, bool(d), f"ep {d[0]} (step {708 * (d[0] + 1)})" if d else "-", v[4], v[9], None, None, None))
res = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob(f"{R}/results/tune*.json"))}
for c in cells:
    for s in (42, 2, 3):
        r = res.get(f"tune{c}_s{s}")
        if r is None:
            rows.append((f"{c} ({cells[c]})", s, None, "not run yet", None, None, None, None, None))
            continue
        e = r.get("ep10_eval", {})
        ds = f"ep {r['drop_epoch']} (train step {r.get('drop_step_train')})" if r["drop"] else "-"
        rows.append((f"{c} ({cells[c]})", s, r["drop"], ds, r.get("val_loss_ep5"), r.get("val_loss_ep10"), e.get("eff_dm"), e.get("fake_dm"), e.get("dup")))
f = lambda x, n=3: "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))  # noqa: E731
L = ["# Track S summary: LR / bootstrap screen (10 of 30 OneCycle epochs, 2-GPU DDP, cmpB setup)", "",
     "Drop = val loss falls by > 1.0 within 2 epochs (windows starting at epoch >= 1, landing below 3.5). Epochs are 0-based "
     "(ep 4 = after 5 epochs, ep 9 = after 10). Step = optimizer step (708 per epoch). eff_dm / fake_dm / dup: epoch-9 checkpoint, "
     "354 val events, old metric (cmp pinned metrics.py); checkpoint scored on the events its run was validated on.", "",
     "| cell | seed | drop by ep 9 | drop epoch (step) | val loss ep 4 | val loss ep 9 | eff_dm | fake_dm | dup |", "|---|---|---|---|---|---|---|---|---|"]
for c, s, d, ds, v5, v10, ed, fd, du in rows:
    L.append(f"| {c} | {s} | {'yes' if d else ('no' if d is not None else '-')} | {ds} | {f(v5)} | {f(v10)} | {f(ed, 4)} | {f(fd, 4)} | {f(du, 4)} |")
L.append("")
for c in cells:
    rs = [res.get(f"tune{c}_s{s}") for s in (42, 2, 3)]
    done = [r for r in rs if r]
    if done:
        L.append(f"- {c}: drops {sum(r['drop'] for r in done)}/{len(done)}; mean val loss ep 9 {sum(r['val_loss_ep10'] for r in done) / len(done):.3f}")
L.append("- cmpB (reference, epochs 0-9 of the full 30-epoch runs): drops by ep 9: 1/3 (s3 at ep 9).")
open(f"{R}/S_SUMMARY.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
