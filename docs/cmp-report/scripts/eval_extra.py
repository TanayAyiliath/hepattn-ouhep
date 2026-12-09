"""Write ~/research-log/cmp/results/<run>.json for one evaluated run (SPEC.md "Eval").
Same definitions as the pinned metrics.py / metrics_pt.py (same track_evaluate / hit_evaluate from ~/hepattn-cmp):
  eff_* = mean over reconstructable particles; fake_* = 1 - mean over reconstructable tracks; dup = mean over all tracks.
Adds: eff vs eta (5 bins), per-event bootstrap 95% CI of eff_dm (events resampled, ratio of sums), training summary
(best epoch / val loss, wall time, s/epoch, hangs/resumes) from the diag CSVs.
  python eval_extra.py --run cmpB_s42 --track EVAL.h5 --ckpt BEST.ckpt --rundir /ourdisk/.../cmp/cmpB_s42 --metrics-txt M.txt"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/tanay/hepattn-cmp/src/hepattn/experiments/trackml/eval")
import track_evaluate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--track", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--rundir", required=True)
ap.add_argument("--metrics-txt", required=True, help="pinned metrics.py output, cross-checked against this script")
ap.add_argument("--val_dir", default="/ourdisk/hpc/ouhep/tanay/dont_archive/data_all/val")
ap.add_argument("--out", default=None)
ap.add_argument("--nboot", type=int, default=2000)
a = ap.parse_args()
PT, ETA = 0.6, 2.5
PTB = [0.6, 0.9, 1.5, 3.0, 10.0, np.inf]
PTL = ["0.6-0.9", "0.9-1.5", "1.5-3", "3-10", ">10"]
ETB = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
ETL = ["-2.5--1.5", "-1.5--0.5", "-0.5-0.5", "0.5-1.5", "1.5-2.5"]

tracks, parts = track_evaluate.load_events(a.track, eta_cut=ETA, pt_cut=PT)
rp, rt = parts[parts["reconstructable"]].copy(), tracks[tracks["reconstructable"]]
evs = sorted(parts["event_id"].unique())
R = {"run": a.run, "ckpt": a.ckpt, "eval_h5": a.track, "events": len(evs),
     "note": "checkpoint chosen on val loss and scored on the same 354 val events (no separate test split)",
     "reconstructable_particles": len(rp), "reconstructable_tracks": len(rt)}
for s in ("dm", "lhc", "perfect"):
    R[f"eff_{s}"] = float(rp[f"eff_{s}"].mean())
    R[f"fake_{s}"] = float(1 - rt[f"eff_{s}"].mean())
R["dup"] = float(tracks["duplicate"].mean())

# cross-check against the pinned metrics.py output
txt = open(a.metrics_txt).read()
for s in ("dm", "lhc", "perfect"):
    m = re.search(rf"eff_{s}=([0-9.]+)\s+fake_{s}=([0-9.]+)", txt)
    assert m and abs(float(m.group(1)) - R[f"eff_{s}"]) < 1e-4 and abs(float(m.group(2)) - R[f"fake_{s}"]) < 1e-4, (s, m and m.groups())
m = re.search(r"recall=([0-9.]+)", txt)
R["filter_val_recall_thr0.1"] = float(m.group(1)) if m else None

# per-event bootstrap of eff_dm (ratio of sums over resampled events)
g = rp.groupby("event_id")["eff_dm"].agg(["sum", "count"]).reindex(evs).fillna(0)
num, den = g["sum"].to_numpy(), g["count"].to_numpy()
rng = np.random.default_rng(12345)
idx = rng.integers(0, len(evs), size=(a.nboot, len(evs)))
boot = num[idx].sum(1) / den[idx].sum(1)
R["eff_dm_boot95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
R["eff_dm_per_event"] = {"event_id": [str(e) for e in evs], "found": num.astype(int).tolist(), "reconstructable": den.astype(int).tolist()}

# pT table: conditional (post-filter reconstructable) and end-to-end (pre-filter denominator), as metrics_pt.py
files = {int(f.name[5:14]): f for f in Path(a.val_dir).glob("event*-hits.parquet")}
pre_pt, pre_eta = [], []
for e in evs:
    f = files[int(e)]
    h = pd.read_parquet(f, columns=["particle_id", "volume_id"])
    h = h[h.volume_id.isin([7, 8, 9])]
    p = pd.read_parquet(str(f).replace("-hits", "-parts"), columns=["particle_id", "px", "py", "pz"])
    p["pt"] = np.hypot(p.px, p.py)
    p["eta"] = np.arctanh(p.pz / np.sqrt(p.px**2 + p.py**2 + p.pz**2))
    c = h.particle_id.value_counts()
    p = p[(p.pt > PT) & (p.eta.abs() < ETA) & p.particle_id.isin(c[c >= 3].index)]
    pre_pt.append(p.pt.to_numpy())
    pre_eta.append(p.eta.to_numpy())
pre_pt, pre_eta = np.concatenate(pre_pt), np.concatenate(pre_eta)


def table(col, bins, labs, pre):
    rp["bin"] = pd.cut(rp[col], bins, labels=labs, right=False)
    npre = pd.Series(pd.cut(pre, bins, labels=labs, right=False)).value_counts().reindex(labs)
    out = {}
    for b in labs + ["all"]:
        s = rp if b == "all" else rp[rp["bin"] == b]
        n0 = int(npre.sum()) if b == "all" else int(npre[b])
        out[b] = {"n_pre_filter": n0, "n_post_filter": len(s), "filter_keep": len(s) / n0 if n0 else None,
                  "eff_dm": float(s.eff_dm.mean()), "eff_lhc": float(s.eff_lhc.mean()),
                  "eff_dm_e2e": float(s.eff_dm.sum() / n0) if n0 else None, "eff_lhc_e2e": float(s.eff_lhc.sum() / n0) if n0 else None}
    return out


R["pt_table"] = table("particle_pt", PTB, PTL, pre_pt)
R["eta_table"] = table("particle_eta", ETB, ETL, pre_eta)

# training summary from the diag CSVs (fit + resumes) of this run
m = re.search(r"epoch=(\d+)-val_loss=([0-9.]+)\.ckpt$", a.ckpt)
R["best_epoch"], R["best_val_loss"] = int(m.group(1)), float(m.group(2))
ep_rows, st_rows = [], []
for d in ["diag", "diag_r1", "diag_r2"]:
    p = os.path.join(a.rundir, d)
    if os.path.exists(f"{p}/epochs.csv"):
        ep_rows += [dict(r, _seg=d) for r in csv.DictReader(open(f"{p}/epochs.csv"))]
    if os.path.exists(f"{p}/steps.csv"):
        st_rows += [dict(r, _seg=d) for r in csv.DictReader(open(f"{p}/steps.csv"))]
byep = {}
for r in ep_rows:  # a resumed segment overrides a partial earlier one
    byep[int(r["epoch"])] = r
R["val_loss_per_epoch"] = [float(byep[e]["val/loss"]) for e in sorted(byep)]
R["val_p0.5_eff_per_epoch"] = [float(byep[e].get("val/p0.5_eff", "nan")) for e in sorted(byep)]
if R["best_epoch"] in byep:
    R["val_p0.5_eff"] = float(byep[R["best_epoch"]].get("val/p0.5_eff", "nan"))
    R["val_p0.5_pur"] = float(byep[R["best_epoch"]].get("val/p0.5_pur", "nan"))
# train loss per epoch: mean of logged step losses per epoch (last segment wins)
tl = {}
for r in st_rows:
    tl.setdefault((r["_seg"], int(r["epoch"])), []).append(float(r["loss"]))
tle = {}
for (seg, e), v in sorted(tl.items(), key=lambda x: ["diag", "diag_r1", "diag_r2"].index(x[0][0])):
    tle[e] = float(np.mean(v))
R["train_loss_per_epoch"] = [tle[e] for e in sorted(tle)]
# s/epoch: median over complete epochs of (t_last - t_first) * n_steps/(n_steps-1), per segment
spe = []
for (seg, e), _ in tl.items():
    t = [float(r["t_s"]) for r in st_rows if r["_seg"] == seg and int(r["epoch"]) == e]
    if len(t) > 600:
        spe.append((t[-1] - t[0]) * len(t) / (len(t) - 1))
R["s_per_epoch_train_median"] = float(np.median(spe)) if spe else None
R["resumes"] = sum(os.path.exists(os.path.join(a.rundir, d)) for d in ("diag_r1", "diag_r2"))
R["hangs"] = sum(os.path.exists(os.path.join(a.rundir, d, "WATCHDOG_KILLED")) for d in ("diag", "diag_r1", "diag_r2"))
wall = {}
for f in glob.glob(os.path.join(a.rundir, "WALL_*")):
    wall[os.path.basename(f)[5:]] = float(open(f).read().split()[0])
R["wall_s"] = wall
R["wall_s_total_fit"] = sum(wall.values()) if wall else None
# partition + node of every fit segment and of this eval job (SPEC: record node per job), from sacct by job id
import re, subprocess
def _jobinfo(jid):
    try:
        o = subprocess.run(["sacct", "-n", "-X", "-P", "-j", str(jid), "-o", "JobID,JobName,Partition,NodeList,State,Elapsed"],
                           capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
        k = ["job", "name", "partition", "node", "state", "elapsed"]
        return dict(zip(k, o[0].split("|"))) if o else {"job": str(jid)}
    except Exception as e:
        return {"job": str(jid), "error": repr(e)}
jobs = {}
for f in glob.glob(os.path.join(a.rundir, "WALL_*")):
    m = re.search(r"job (\d+)", open(f).read())
    if m:
        jobs[os.path.basename(f)[5:]] = _jobinfo(m.group(1))
if os.environ.get("SLURM_JOB_ID"):
    jobs["eval"] = dict(_jobinfo(os.environ["SLURM_JOB_ID"]), partition=os.environ.get("SLURM_JOB_PARTITION", ""),
                        node=os.uname().nodename.split(".")[0])
R["jobs"] = jobs
out = a.out or os.path.expanduser(f"~/research-log/cmp/results/{a.run}.json")
json.dump(R, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in R.items() if k not in ("eff_dm_per_event", "pt_table", "eta_table")}, indent=1))
print("pT table:", json.dumps(R["pt_table"], indent=0))
print("eta table:", json.dumps(R["eta_table"], indent=0))
print("wrote", out)
