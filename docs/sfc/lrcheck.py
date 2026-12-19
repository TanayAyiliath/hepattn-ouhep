"""LR check for sfc runs: the logged LR (hepdiag steps.csv) must follow torch OneCycleLR (cos) with the run's
lrs_config at every logged step (rel. tol 1e-3). Schedule length = --total or lrs_config.total_steps or max_epochs * spe.

    python lrcheck.py MERGED.yaml STEPS.csv [--spe 1416] [--total N]
Prints LR at step 1, the peak (step, value) and LR at the epoch-10 boundary of the full schedule.
"""
import argparse
import csv
import math
import sys

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("cfg"); ap.add_argument("steps")
ap.add_argument("--spe", type=int, default=1416); ap.add_argument("--total", type=int)
a = ap.parse_args()
c = yaml.safe_load(open(a.cfg)); l = c["model"]["lrs_config"]
T = int(a.total or l.get("total_steps") or c["trainer"]["max_epochs"] * a.spe)
lo, hi, end, pct = (float(l[k]) for k in ("initial", "max", "end", "pct_start"))
up = pct * T - 1


def exp(s):  # LR used by optimizer step s+1 (torch OneCycleLR, anneal cos, three_phase False)
    if s <= up:
        return lo + (hi - lo) * (1 - math.cos(math.pi * s / up)) / 2
    return end + (hi - end) * (1 + math.cos(math.pi * (s - up) / (T - 1 - up))) / 2


rows = list(csv.DictReader(open(a.steps)))
bad = [r["global_step"] for r in rows if abs(float(r["lr"]) - exp(int(r["global_step"]) - 1)) > 1e-3 * exp(int(r["global_step"]) - 1)]
print(f"  LR check: T={T} initial={lo:g} max={hi:g} end={end:g} pct={pct}; step1 want {exp(0):.4g}; peak at step {int(up) + 1} = {hi:g}; "
      f"LR at epoch-10 boundary (step {10 * a.spe}) = {exp(10 * a.spe - 1):.4g}")
if rows:
    print(f"  logged: {len(rows)} steps, first lr {float(rows[0]['lr']):.4g} (step {rows[0]['global_step']}), last lr {float(rows[-1]['lr']):.4g} (step {rows[-1]['global_step']})")
print(f"  LR CHECK {'PASS' if rows and not bad else 'FAIL'} ({len(bad)} mismatched steps {bad[:5]})")
sys.exit(0 if rows and not bad else 1)
