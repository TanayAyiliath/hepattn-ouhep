"""Check a hepdiag steps.csv (and optionally epochs.csv): finite losses/grads, LR vs OneCycle warmup, s/step."""
import argparse
import csv
import math
import statistics
import sys

import yaml

p = argparse.ArgumentParser()
p.add_argument("steps")
p.add_argument("--cfg", help="merged config: check LR against OneCycle(max_epochs * spe) (same formula as fitF.sbatch)")
p.add_argument("--spe", type=int, default=1416, help="optimizer steps per epoch")
p.add_argument("--epochs", help="epochs.csv: require finite val/loss")
p.add_argument("--min-steps", type=int, default=1)
a = p.parse_args()
ok = True
rows = list(csv.DictReader(open(a.steps)))
nonfin = [r["global_step"] for r in rows if not math.isfinite(float(r["loss"])) or r["grad_finite"] != "1"]
print(f"  steps={len(rows)} non-finite loss/grad steps={len(nonfin)} {nonfin[:10]}")
ok &= len(rows) >= a.min_steps and not nonfin
if rows:
    print(f"  loss first/last={float(rows[0]['loss']):.4f}/{float(rows[-1]['loss']):.4f} grad_norm median={statistics.median(float(r['grad_norm']) for r in rows):.3f}")
    t = [float(r["t_s"]) for r in rows]
    dt = [y - x for x, y in zip(t, t[1:])][len(t) // 3 :]
    if dt:
        print(f"  s/step (median of last 2/3 of steps, includes nothing else) = {statistics.median(dt):.3f}")
if a.cfg:
    cfg = yaml.safe_load(open(a.cfg))
    lrs = cfg["model"]["lrs_config"]
    T = cfg["trainer"]["max_epochs"] * a.spe
    up = float(lrs["pct_start"]) * T - 1
    lo, hi, end = float(lrs["initial"]), float(lrs["max"]), float(lrs["end"])

    def exp(s):  # torch OneCycleLR (cos): warmup lo -> hi until step `up`, then anneal hi -> end until step T-1
        if s <= up:
            return lo + (hi - lo) * (1 - math.cos(math.pi * s / up)) / 2
        return end + (hi - end) * (1 + math.cos(math.pi * (s - up) / (T - 1 - up))) / 2

    bad = sum(abs(float(r["lr"]) - exp(int(r["global_step"]) - 1)) > 1e-3 * exp(int(r["global_step"]) - 1) for r in rows)
    print(f"  LR check: OneCycle total={T} warmup to step {up:.0f}, anneal to {end:g}; {len(rows)} steps, mismatches={bad} -> {'PASS' if bad == 0 else 'FAIL'}")
    ok &= bad == 0
if a.epochs:
    er = list(csv.DictReader(open(a.epochs)))
    vl = [float(r["val/loss"]) for r in er]
    print(f"  val/loss per epoch: {vl}")
    ok &= bool(vl) and all(math.isfinite(v) for v in vl)
print("  ->", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
