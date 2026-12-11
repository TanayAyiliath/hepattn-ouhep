"""Verify a resumed fit restored epoch, step and LR: python restore_check.py LAST.ckpt STEPS.csv MERGED.yaml [--spe 708]
 - first logged step after the resume == ckpt global_step + 1
 - its epoch == the epoch the ckpt resumes into (ckpt['epoch'] if saved mid-epoch-end of training, see below)
 - LR of every logged resumed step == OneCycle(total = max_epochs * spe) at that step (same formula as check_steps.py)
Lightning's last.ckpt saved at a train-epoch end stores the finished epoch e with loops resuming at e+1; saved after
validation it stores e too. So the first resumed row must be in epoch ckpt['epoch'] or ckpt['epoch'] + 1, at batch 0."""
import argparse
import csv
import math
import sys

import torch
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("steps")
ap.add_argument("cfg")
ap.add_argument("--spe", type=int, default=708)
a = ap.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
rows = list(csv.DictReader(open(a.steps)))
if not rows:
    sys.exit("restore_check: no resumed steps logged")
r0 = rows[0]
gs, ep = int(ck["global_step"]), int(ck["epoch"])
lrs = yaml.safe_load(open(a.cfg))["model"]["lrs_config"]
T = yaml.safe_load(open(a.cfg))["trainer"]["max_epochs"] * a.spe
up = float(lrs["pct_start"]) * T - 1
lo, hi, end = float(lrs["initial"]), float(lrs["max"]), float(lrs["end"])


def exp(s):
    if s <= up:
        return lo + (hi - lo) * (1 - math.cos(math.pi * s / up)) / 2
    return end + (hi - end) * (1 + math.cos(math.pi * (s - up) / (T - 1 - up))) / 2


ok = True
s1 = int(r0["global_step"])
print(f"  ckpt epoch={ep} global_step={gs} | first resumed row: global_step={s1} epoch={r0['epoch']} batch={r0['batch_idx']} lr={float(r0['lr']):.6e}")
if s1 != gs + 1:
    print(f"  FAIL step: want {gs + 1}"); ok = False
if int(r0["epoch"]) not in (ep, ep + 1) or int(r0["batch_idx"]) != 0:
    print(f"  FAIL epoch/batch: want epoch {ep} or {ep + 1}, batch 0"); ok = False
bad = [r["global_step"] for r in rows if abs(float(r["lr"]) - exp(int(r["global_step"]) - 1)) > 1e-3 * exp(int(r["global_step"]) - 1)]
print(f"  LR vs OneCycle(T={T}) over {len(rows)} resumed steps: mismatches={len(bad)} {bad[:5]}")
ok &= not bad
print("  restore check ->", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
