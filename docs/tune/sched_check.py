"""Track S LR check (pre-flight and after the fit).

    python sched_check.py CELL MERGED_RUN.yaml CMPB_STEPS.csv [--steps RUN_STEPS.csv] [--spe 708]

1. Rebuilds the run's OneCycleLR exactly as ModelWrapper.configure_optimizers does (torch scheduler on a Lion optimizer,
   total = lrs_config.total_steps or max_epochs * spe; the fit config has no total_steps -> 30 x 708 = 21,240) and
   records the LR used by every optimizer step 1..T.
2. S1-S4: that LR must equal cmpB_s<seed>'s logged LR (steps.csv, all 21,240 steps) x the multiplier at every step
   (rel. tol 1e-4). S5: must equal OneCycle with cmpB's values and pct_start halved, and is reported vs cmpB.
   Prints LR at step 1 (= step 0 of the schedule), the peak (value, step), the end, and LR at the epoch-10 boundary.
3. --steps: the GPU-logged LR of the run itself (pf or fit) must equal the rebuilt schedule at every logged step.
"""
import argparse
import csv
import math
import sys

import torch
import yaml
from lion_pytorch import Lion

ap = argparse.ArgumentParser()
ap.add_argument("cell")
ap.add_argument("cfg")
ap.add_argument("ref_steps")
ap.add_argument("--steps")
ap.add_argument("--spe", type=int, default=708)
ap.add_argument("--total", type=int, help="schedule length override (pf: 21240, as lrs_config.total_steps)")
a = ap.parse_args()
MULT = {"S1": 2, "S2": 4, "S3": 1, "S4": 2, "S5": 1, "S6": 8}[a.cell]
cfg = yaml.safe_load(open(a.cfg))
lrs = cfg["model"]["lrs_config"]
T = int(a.total or lrs.get("total_steps") or cfg["trainer"]["max_epochs"] * a.spe)


def onecycle(lo, hi, end, pct, T):
    p = torch.nn.Parameter(torch.zeros(1))
    opt = Lion([p], lr=lo, weight_decay=float(lrs["weight_decay"]))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hi, total_steps=T, div_factor=hi / lo, final_div_factor=lo / end, pct_start=pct)
    out = []
    for _ in range(T):  # LR used by optimizer step s (1-based) = LR before the s-th scheduler.step()
        out.append(opt.param_groups[0]["lr"])
        opt.step(); sch.step()
    return out


lo, hi, end, pct = (float(lrs[k]) for k in ("initial", "max", "end", "pct_start"))
mine = onecycle(lo, hi, end, pct, T)
ref = {int(r["global_step"]): float(r["lr"]) for r in csv.DictReader(open(a.ref_steps))}
ok = True
pk = max(range(T), key=lambda i: mine[i])
print(f"[sched {a.cell}] T={T} initial={lo:g} max={hi:g} end={end:g} pct_start={pct:g}")
print(f"  step 1 LR={mine[0]:.6e} (cmpB {ref.get(1, float('nan')):.6e}, ratio {mine[0] / ref.get(1, float('nan')):.4f})")
print(f"  peak LR={mine[pk]:.6e} at step {pk + 1} (cmpB peak {max(ref.values()):.6e} at step {max(ref, key=ref.get)}, ratio {mine[pk] / max(ref.values()):.4f})")
print(f"  epoch-10 end (step {10 * a.spe}) LR={mine[min(10 * a.spe, T) - 1]:.6e}; last step LR={mine[-1]:.6e}")
if a.cell != "S5":
    if T == 30 * a.spe:
        bad = [s for s, v in ref.items() if s <= T and abs(mine[s - 1] - MULT * v) > 1e-4 * MULT * v]
        print(f"  vs cmpB x{MULT}: {len(ref)} steps compared, mismatches={len(bad)} {bad[:5]}")
        ok &= not bad and len(ref) == T
    else:
        print(f"  (T={T} != cmpB's {30 * a.spe}: whole-schedule comparison skipped)"); ok = False
else:
    want = onecycle(float(cfg["model"]["lrs_config"]["initial"]), hi, end, pct, T)  # same as mine by construction
    cm = [ref[s] for s in sorted(ref)]
    base = onecycle(lo, hi, end, 2 * pct, T)  # cmpB's schedule rebuilt -> sanity of the rebuild itself
    bad = [s for s, v in ref.items() if abs(base[s - 1] - v) > 1e-4 * v]
    print(f"  S5: rebuilt cmpB schedule (pct_start {2 * pct:g}) vs cmpB log: mismatches={len(bad)}; warmup ends at step "
          f"{pk + 1} (cmpB {max(ref, key=ref.get)}), peak equal: {abs(mine[pk] - max(cm)) <= 1e-6 * max(cm)}")
    ok &= not bad and abs(mine[pk] - max(cm)) <= 1e-6 * max(cm) and abs(pk + 1 - max(ref, key=ref.get) / 2) <= 2
if a.steps:
    rows = list(csv.DictReader(open(a.steps)))
    bad = [r["global_step"] for r in rows if abs(float(r["lr"]) - mine[int(r["global_step"]) - 1]) > 1e-4 * mine[int(r["global_step"]) - 1]]
    print(f"  logged LR ({a.steps}): {len(rows)} steps, mismatches vs rebuilt schedule={len(bad)} {bad[:5]}")
    if rows:
        s = int(rows[0]["global_step"])
        print(f"    first logged step {s}: LR {float(rows[0]['lr']):.6e} vs cmpB {ref.get(s, float('nan')):.6e} (ratio {float(rows[0]['lr']) / ref.get(s, float('nan')):.4f})")
    ok &= bool(rows) and not bad
print("  LR CHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
