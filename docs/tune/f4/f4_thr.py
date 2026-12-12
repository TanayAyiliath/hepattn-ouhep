"""F4 threshold choice and filter report (Track N item 10), from a filter eval h5 (run_filtering.py test output).

    python f4_thr.py VAL_EVAL.h5 [--target 0.99] [--out DIR]

Reco particle = target particle of the filter (pT > 0.6, |eta| < 4, >= 3 pixel hits before the filter; particle_valid).
Retained at threshold t = still >= 3 hits with prob >= t (i.e. still reconstructable for tracking).
Scans t, picks the highest t (fewest hits kept) whose retention on val is >= target (default 0.99), and reports at that
t and at 0.1 (F3's value): retention overall and vs pT, valid-hit recall, noise rejection, purity, hits/event before / after.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("h5")
ap.add_argument("--target", type=float, default=0.99)
ap.add_argument("--out", default=".")
a = ap.parse_args()
TH = np.round(np.r_[np.arange(0.01, 0.1, 0.01), np.arange(0.1, 0.95, 0.05)], 3)
PTB = [0.6, 0.9, 1.5, 3.0, 10.0, np.inf]
PTL = ["0.6-0.9", "0.9-1.5", "1.5-3", "3-10", ">10"]
nt = len(TH)
kept_p = np.zeros((nt, len(PTL))); tot_p = np.zeros(len(PTL))
TP = np.zeros(nt); FP = np.zeros(nt); FN = np.zeros(nt); TN = np.zeros(nt); post = np.zeros(nt); pre = 0; nev = 0
with h5py.File(a.h5, "r") as f:
    for k in f:
        g = f[k]
        hv = g["targets/hit_valid"][0].astype(bool)
        prob = g["preds/final/hit_filter/hit_on_valid_particle_prob"][0][hv].astype(np.float32)
        tgt = g["targets/hit_on_valid_particle"][0][hv].astype(bool)
        hpid = g["targets/hit_particle_id"][0][hv]
        pv = g["targets/particle_valid"][0].astype(bool)
        pid = g["targets/particle_id"][0][pv]; pt = g["targets/particle_pt"][0][pv]
        pb = np.digitize(pt, PTB) - 1
        tot_p += np.bincount(pb, minlength=len(PTL))[: len(PTL)]
        order = np.argsort(pid)
        on = np.isin(hpid, pid)
        pre += hv.sum(); nev += 1
        for i, t in enumerate(TH):
            keep = prob >= t
            TP[i] += (keep & tgt).sum(); FP[i] += (keep & ~tgt).sum(); FN[i] += (~keep & tgt).sum(); TN[i] += (~keep & ~tgt).sum()
            post[i] += keep.sum()
            u, c = np.unique(hpid[keep & on], return_counts=True)
            cnt = np.zeros(len(pid), int)
            idx = np.searchsorted(pid[order], u)
            cnt[order[idx]] = c
            kept_p[i] += np.bincount(pb[cnt >= 3], minlength=len(PTL))[: len(PTL)]
ret = kept_p.sum(1) / tot_p.sum()
ok = np.flatnonzero(ret >= a.target)
best = int(ok.max()) if len(ok) else 0
rows = []
for i, t in enumerate(TH):
    rows.append({"thr": float(t), "retention": float(ret[i]), "retention_vs_pt": dict(zip(PTL, (kept_p[i] / tot_p).tolist())),
                 "valid_hit_recall": float(TP[i] / (TP[i] + FN[i])), "noise_rejection": float(TN[i] / (TN[i] + FP[i])),
                 "purity": float(TP[i] / (TP[i] + FP[i])), "hits_per_event_after": float(post[i] / nev)})
res = {"h5": a.h5, "events": nev, "hits_per_event_before": float(pre / nev), "reco_particles": int(tot_p.sum()),
       "reco_per_pt_bin": dict(zip(PTL, tot_p.astype(int).tolist())), "target_retention": a.target,
       "chosen_thr": float(TH[best]), "chosen": rows[best], "at_0.1": rows[list(TH).index(0.1)], "scan": rows}
Path(a.out).mkdir(parents=True, exist_ok=True)
json.dump(res, open(Path(a.out) / "f4_threshold.json", "w"), indent=1)
L = [f"# F4 threshold scan ({nev} val events, reco particles {int(tot_p.sum())}; hits/event before filter {pre / nev:.0f})", "",
     f"Chosen threshold (highest with retention >= {a.target}): **{TH[best]:g}**", "",
     "| thr | reco retention | 0.6-0.9 | 0.9-1.5 | 1.5-3 | 3-10 | >10 | hit recall | noise rej. | purity | hits/event after |", "|---" * 11 + "|"]
for r in rows:
    v = r["retention_vs_pt"]
    L.append(f"| {r['thr']:g} | {r['retention']:.4f} | " + " | ".join(f"{v[p]:.4f}" for p in PTL)
             + f" | {r['valid_hit_recall']:.4f} | {r['noise_rejection']:.4f} | {r['purity']:.3f} | {r['hits_per_event_after']:.0f} |")
(Path(a.out) / "f4_threshold.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
