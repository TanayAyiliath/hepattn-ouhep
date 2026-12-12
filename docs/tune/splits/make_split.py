"""Track N item 7: 80/10/10 train/val/test split of all TrackML events on disk (data_all train+val = Kaggle train_1),
fixed seed, saved as event-ID lists; per-split distribution checks (KS tests).

    python make_split.py [--seed 20261210]

Writes ~/research-log/tune/splits/{train,val,test}.txt (one integer event ID per line, sorted),
split_meta.json (seed, counts, overlap with the cmp 1416/354 split) and split_checks.{json,md}.
Statistics (Pix0.6 definitions, pre-filter): pixel hits / event (volumes 7, 8, 9), reconstructable particles / event
(pT > 0.6 GeV, |eta| < 4, >= 3 pixel hits; strict inequalities as the data loader and upstream), and the pT and eta of
the reconstructable particles. Two-sample KS test for every pair of splits.
The test list is never read by training, checkpoint selection or tuning.
"""
import argparse
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=20261210)
a = ap.parse_args()
OUT = Path.home() / "research-log/tune/splits"
DATA = Path("/ourdisk/hpc/ouhep/tanay/dont_archive/data_all")


def ids(d):
    return sorted(int(re.search(r"event(\d+)-hits", p.name).group(1)) for p in (DATA / d).glob("event*-hits.parquet"))


cmp_train, cmp_val = ids("train"), ids("val")
allids = np.array(sorted(cmp_train + cmp_val))
where = {i: ("train" if i in set(cmp_train) else "val") for i in allids}
rng = np.random.default_rng(a.seed)
perm = rng.permutation(allids)
n = len(perm); ntr = int(round(0.8 * n)); nva = (n - ntr) // 2
split = {"train": sorted(perm[:ntr].tolist()), "val": sorted(perm[ntr:ntr + nva].tolist()), "test": sorted(perm[ntr + nva:].tolist())}
for k, v in split.items():
    (OUT / f"{k}.txt").write_text("\n".join(map(str, v)) + "\n")
meta = {"seed": a.seed, "n_events": int(n), "counts": {k: len(v) for k, v in split.items()},
        "source": str(DATA) + "/{train,val} (Kaggle train_1, event IDs %d-%d)" % (allids.min(), allids.max()),
        "overlap_with_cmp_train_1416": {k: sum(where[i] == "train" for i in v) for k, v in split.items()},
        "overlap_with_cmp_val_354": {k: sum(where[i] == "val" for i in v) for k, v in split.items()}}

rows, pts, etas = [], {k: [] for k in split}, {k: [] for k in split}
for k, v in split.items():
    for i in v:
        d = DATA / where[i]
        h = pd.read_parquet(d / f"event{i:09d}-hits.parquet", columns=["particle_id", "volume_id"])
        p = pd.read_parquet(d / f"event{i:09d}-parts.parquet", columns=["particle_id", "px", "py", "pz"])
        h = h[h["volume_id"].isin([7, 8, 9])]
        pt = np.hypot(p["px"], p["py"]); eta = np.arctanh(p["pz"] / np.sqrt(p["px"] ** 2 + p["py"] ** 2 + p["pz"] ** 2))
        nh = p["particle_id"].map(h["particle_id"].value_counts()).fillna(0)
        reco = (pt > 0.6) & (eta.abs() < 4) & (nh >= 3)
        reco25 = (pt > 0.6) & (eta.abs() < 2.5) & (nh >= 3)
        rows.append({"split": k, "event": i, "pixel_hits": len(h), "reco": int(reco.sum()), "reco_eta2p5": int(reco25.sum()),
                     "hits_on_reco": int(h["particle_id"].isin(p["particle_id"][reco]).sum())})
        pts[k].append(pt[reco].to_numpy()); etas[k].append(eta[reco].to_numpy())
df = pd.DataFrame(rows)
df.to_csv(OUT / "split_events.csv", index=False)
pts = {k: np.concatenate(v) for k, v in pts.items()}; etas = {k: np.concatenate(v) for k, v in etas.items()}
summ = {k: {"events": int((df.split == k).sum()),
            "pixel_hits_per_event_mean": float(df[df.split == k].pixel_hits.mean()),
            "reco_per_event_mean": float(df[df.split == k].reco.mean()),
            "reco_per_event_max": int(df[df.split == k].reco.max()),
            "reco_eta2p5_per_event_mean": float(df[df.split == k].reco_eta2p5.mean()),
            "hits_on_reco_per_event_mean": float(df[df.split == k].hits_on_reco.mean()),
            "reco_pt_median": float(np.median(pts[k])), "reco_abs_eta_median": float(np.median(np.abs(etas[k])))} for k in split}
ks = {}
for x, y in combinations(split, 2):
    ks[f"{x}-{y}"] = {
        "pixel_hits_per_event": ks_2samp(df[df.split == x].pixel_hits, df[df.split == y].pixel_hits).pvalue,
        "reco_per_event": ks_2samp(df[df.split == x].reco, df[df.split == y].reco).pvalue,
        "reco_pt": ks_2samp(pts[x], pts[y]).pvalue, "reco_eta": ks_2samp(etas[x], etas[y]).pvalue,
        "reco_pt_D": ks_2samp(pts[x], pts[y]).statistic, "reco_eta_D": ks_2samp(etas[x], etas[y]).statistic}
json.dump({"meta": meta, "summary": summ, "ks_pvalues": ks}, open(OUT / "split_checks.json", "w"), indent=1)
json.dump(meta, open(OUT / "split_meta.json", "w"), indent=1)
L = [f"# Split checks (seed {a.seed}; {n} events -> {meta['counts']})", "",
     f"Overlap with the cmp split: cmp-train events in new train/val/test = {meta['overlap_with_cmp_train_1416']}; cmp-val = {meta['overlap_with_cmp_val_354']}.", "",
     "| split | events | pixel hits/event | reco/event (Pix0.6) | max reco/event | reco/event (|eta|<2.5) | hits on reco/event | reco pT median | reco |eta| median |",
     "|---|---|---|---|---|---|---|---|---|"]
for k, s in summ.items():
    L.append(f"| {k} | {s['events']} | {s['pixel_hits_per_event_mean']:.0f} | {s['reco_per_event_mean']:.0f} | {s['reco_per_event_max']} | {s['reco_eta2p5_per_event_mean']:.0f} | {s['hits_on_reco_per_event_mean']:.0f} | {s['reco_pt_median']:.3f} | {s['reco_abs_eta_median']:.3f} |")
L += ["", "KS two-sample p-values (per-event quantities over events; pT / eta over all reconstructable particles, where n is large and D is the effect size):", "",
      "| pair | pixel hits/event | reco/event | reco pT (D) | reco eta (D) |", "|---|---|---|---|---|"]
for k, s in ks.items():
    L.append(f"| {k} | {s['pixel_hits_per_event']:.3f} | {s['reco_per_event']:.3f} | {s['reco_pt']:.3f} ({s['reco_pt_D']:.4f}) | {s['reco_eta']:.3f} ({s['reco_eta_D']:.4f}) |")
(OUT / "split_checks.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
