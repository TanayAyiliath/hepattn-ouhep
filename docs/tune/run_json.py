"""Write ~/research-log/tune/results/<run>.json for one Track S run (tune SPEC.md, item 4 + practice 8).

    python run_json.py tuneS1_s42

Settings: cell, seed, LR (initial/max/end/pct_start), unmask_all_false, stop_after_epochs, commit(s), node(s), GPUs,
jobs (sacct), wall time, s/epoch (median train s/epoch from steps.csv), hangs / resumes.
Curves: val loss per epoch (all segments merged by epoch) next to cmpB_s<seed>'s epochs 0-9 and the difference.
Drop: val loss falls by > 1.0 within 2 epochs (v[k-1]-v[k] > 1 or v[k-2]-v[k] > 1), counted only for windows that start
at epoch >= 1 and end below 3.5, so the early descent (epoch 0 -> 2: cmpB 6.6 -> 5.4) is not counted. The drop epoch is
the first epoch k that satisfies it; the drop step is located on the train loss: the first 50-step row of losses.csv in
epochs [k-2, k] where train/loss_mean50 falls below the midpoint of the val loss before the window and at epoch k.
Epoch-10 metrics (epoch-9 ckpt, 354 val, cmp pinned metrics / eval_extra.py): eff_dm, fake_dm, dup (+ others).
"""
import csv
import glob
import json
import os
import statistics
import subprocess
import sys

import yaml

run = sys.argv[1]
cell, seed = run[len("tune"):].split("_s")
T = "/ourdisk/hpc/ouhep/tanay/dont_archive/tune"
D = f"{T}/{run}"
OUT = os.path.expanduser(f"~/research-log/tune/results/{run}.json")
ref = json.load(open(os.path.expanduser(f"~/research-log/cmp/results/cmpB_s{seed}.json")))


def drop(v):
    for k in range(2, len(v)):
        for j in (k - 1, k - 2):
            if j >= 1 and v[j] - v[k] > 1.0 and v[k] < 3.5:
                return k, j
    return None


segs = [d for d in ("diag", "diag_r1", "diag_r2") if os.path.exists(f"{D}/{d}/epochs.csv")]
val, gstep = {}, {}
for s in segs:
    for r in csv.DictReader(open(f"{D}/{s}/epochs.csv")):
        val[int(r["epoch"])] = float(r["val/loss"]); gstep[int(r["epoch"])] = int(r["global_step"])
vl = [val[e] for e in sorted(val)]
spe_t = []
for s in segs:
    rows = list(csv.DictReader(open(f"{D}/{s}/steps.csv")))
    by = {}
    for r in rows:
        by.setdefault(int(r["epoch"]), []).append(float(r["t_s"]))
    spe_t += [max(t) - min(t) for e, t in by.items() if len(t) >= 700]  # full train epochs only (708 steps)
cfg = yaml.safe_load(open(f"{D}/merged_fit.yaml"))
lrs = cfg["model"]["lrs_config"]
jobs = {}
for line in open(f"{D}/JOBS"):
    p = line.split()
    if len(p) < 13 or not p[4].isdigit():
        continue
    jobs.setdefault(p[2], []).append({"job": p[4], "node": p[6], "gpus": p[8], "commit": p[10], "dirty": int(p[12])})
for mode, js in jobs.items():
    for j in js:
        q = subprocess.run(["sacct", "-n", "-X", "-P", "-j", j["job"], "-o", "State,Elapsed,Partition"], capture_output=True, text=True).stdout.split("\n")[0].split("|")
        if len(q) == 3:
            j.update(state=q[0], elapsed=q[1], partition=q[2])
wall = {}
for f in glob.glob(f"{D}/WALL_*"):
    wall[os.path.basename(f)[5:]] = int(open(f).read().split()[0])
hangs = sum(os.path.exists(f"{D}/{s}/WATCHDOG_KILLED") for s in segs)
res = {
    "run": run, "cell": cell, "seed": int(seed), "reference": f"cmpB_s{seed}",
    "settings": {"lr_initial": lrs["initial"], "lr_max": lrs["max"], "lr_end": lrs["end"], "pct_start": lrs["pct_start"],
                 "weight_decay": lrs["weight_decay"], "optimizer": cfg["model"]["optimizer"],
                 "unmask_all_false": cfg["model"]["model"]["init_args"]["decoder"]["init_args"]["unmask_all_false"],
                 "stop_after_epochs": lrs.get("stop_after_epochs"), "max_epochs_schedule": cfg["trainer"]["max_epochs"],
                 "devices": cfg["trainer"]["devices"], "precision": cfg["trainer"]["precision"]},
    "commits": sorted({j["commit"] for js in jobs.values() for j in js}),
    "jobs": jobs, "wall_s": wall, "s_per_train_epoch_median": statistics.median(spe_t) if spe_t else None,
    "hangs": hangs, "resumes": len(segs) - 1,
    "val_loss_per_epoch": vl, "global_step_per_epoch": [gstep[e] for e in sorted(gstep)],
    "cmpB_val_loss_ep0_9": ref["val_loss_per_epoch"][:10],
    "val_loss_minus_cmpB": [round(a - b, 4) for a, b in zip(vl, ref["val_loss_per_epoch"])],
    "val_loss_ep5": val.get(4), "val_loss_ep10": val.get(9),  # "epoch 5/10" = after 5/10 epochs = index 4/9
}
d = drop(vl)
res["drop"] = bool(d)
if d:
    k, j = d
    res["drop_epoch"] = k; res["drop_window"] = [j, k]; res["drop_size"] = round(vl[j] - vl[k], 4)
    mid = (vl[j] + vl[k]) / 2
    step = None
    for s in segs:
        lc = glob.glob(f"{D}/*/losses.csv")
        for f in lc:
            for r in csv.DictReader(open(f)):
                if r["key"] == "train/loss_mean50" and j <= int(r["epoch"]) <= k and float(r["value"]) < mid:
                    step = int(r["global_step"]) if step is None else min(step, int(r["global_step"]))
    res["drop_step_train"] = step
    res["drop_step_epoch_end"] = gstep[k]
dr = drop(ref["val_loss_per_epoch"][:10])
res["cmpB_drop_by_ep10"] = bool(dr)
if os.path.exists(f"{D}/eval_extra.json"):
    e = json.load(open(f"{D}/eval_extra.json"))
    res["ep10_eval"] = {k: e.get(k) for k in ("eff_dm", "fake_dm", "dup", "eff_lhc", "fake_lhc", "eff_perfect", "fake_perfect",
                                              "eff_dm_boot95", "val_p0.5_eff", "ckpt", "events")}
    res["ep10_eval"]["note"] = "epoch-9 ckpt (after 10 epochs), 354 val events, old metric (cmp pinned metrics.py / eval_extra.py)"
json.dump(res, open(OUT, "w"), indent=1)
print(f"wrote {OUT}: drop={res['drop']} ep10 val={res['val_loss_ep10']} eff_dm={res.get('ep10_eval', {}).get('eff_dm')}")
