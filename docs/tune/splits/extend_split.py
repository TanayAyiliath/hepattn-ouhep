"""Extend the Track N split with Kaggle train_2..5 (T 2026-12-11) without disturbing it.

Original lists train/val/test.txt (1416/177/177, seed 20261210) stay as they are (read-only) and keep their assignments.
The 7,080 new events (data_ext/train_{2..5}) are permuted with the same seed and split 80/10/10 (5664/708/708), then
appended: train_ext/val_ext/test_ext.txt = original + new (7080/885/885). Same per-event statistics and KS tests as
make_split.py, for the extended splits and also old-vs-new events (is train_2..5 the same population as train_1?).
"""
import json, re
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

SEED = 20261210
OUT = Path.home() / "research-log/tune/splits"
EXT = Path("/ourdisk/hpc/ouhep/tanay/dont_archive/data_ext")
old = {k: [int(x) for x in (OUT / f"{k}.txt").read_text().split()] for k in ("train", "val", "test")}
assert [len(v) for v in old.values()] == [1416, 177, 177]
loc = {}
for d in sorted(EXT.glob("train_*")):
    for p in d.glob("event*-hits.parquet"):
        loc[int(re.search(r"event(\d+)-hits", p.name).group(1))] = d
newids = np.array(sorted(loc)); assert len(newids) == 7080, len(newids)
assert not set(newids) & set(sum(old.values(), [])), "new events overlap train_1"
perm = np.random.default_rng(SEED).permutation(newids)
n = len(perm); ntr = int(round(0.8 * n)); nva = (n - ntr) // 2
new = {"train": sorted(perm[:ntr].tolist()), "val": sorted(perm[ntr:ntr + nva].tolist()), "test": sorted(perm[ntr + nva:].tolist())}
ext = {k: sorted(old[k] + new[k]) for k in old}
assert [len(v) for v in ext.values()] == [7080, 885, 885]
for k, v in ext.items():
    (OUT / f"{k}_ext.txt").write_text("\n".join(map(str, v)) + "\n")

prev = pd.read_csv(OUT / "split_events.csv"); prev["origin"] = "train_1"
rows = []
for k, v in new.items():
    for i in v:
        h = pd.read_parquet(loc[i] / f"event{i:09d}-hits.parquet", columns=["particle_id", "volume_id"])
        p = pd.read_parquet(loc[i] / f"event{i:09d}-parts.parquet", columns=["particle_id", "px", "py", "pz"])
        h = h[h["volume_id"].isin([7, 8, 9])]
        pt = np.hypot(p["px"], p["py"]); eta = np.arctanh(p["pz"] / np.sqrt(p["px"] ** 2 + p["py"] ** 2 + p["pz"] ** 2))
        nh = p["particle_id"].map(h["particle_id"].value_counts()).fillna(0)
        reco = (pt > 0.6) & (eta.abs() < 4) & (nh >= 3); reco25 = (pt > 0.6) & (eta.abs() < 2.5) & (nh >= 3)
        rows.append({"split": k, "event": i, "pixel_hits": len(h), "reco": int(reco.sum()), "reco_eta2p5": int(reco25.sum()),
                     "hits_on_reco": int(h["particle_id"].isin(p["particle_id"][reco]).sum()), "origin": loc[i].name,
                     "_pt": pt[reco].to_numpy(), "_eta": eta[reco].to_numpy()})
nd = pd.DataFrame(rows)
nd.drop(columns=["_pt", "_eta"]).to_csv(OUT / "split_events_new.csv", index=False)
# particle-level pT/eta of old events: recompute (split_events.csv has per-event counts only)
DATA = Path("/ourdisk/hpc/ouhep/tanay/dont_archive/data_all")
def parts_of(i):
    for d in ("train", "val"):
        f = DATA / d / f"event{i:09d}-hits.parquet"
        if f.exists():
            h = pd.read_parquet(f, columns=["particle_id", "volume_id"]); h = h[h.volume_id.isin([7, 8, 9])]
            p = pd.read_parquet(DATA / d / f"event{i:09d}-parts.parquet", columns=["particle_id", "px", "py", "pz"])
            pt = np.hypot(p.px, p.py); eta = np.arctanh(p.pz / np.sqrt(p.px ** 2 + p.py ** 2 + p.pz ** 2))
            nh = p.particle_id.map(h.particle_id.value_counts()).fillna(0); r = (pt > 0.6) & (eta.abs() < 4) & (nh >= 3)
            return pt[r].to_numpy(), eta[r].to_numpy()
pt_old = {k: [] for k in old}; eta_old = {k: [] for k in old}
for k, v in old.items():
    for i in v:
        a, b = parts_of(i); pt_old[k].append(a); eta_old[k].append(b)
ev = pd.concat([prev, nd.drop(columns=["_pt", "_eta"])], ignore_index=True)
PT = {k: np.concatenate(pt_old[k] + list(nd[nd.split == k]._pt)) for k in old}
ETA = {k: np.concatenate(eta_old[k] + list(nd[nd.split == k]._eta)) for k in old}
PT["old(train_1)"] = np.concatenate(sum(pt_old.values(), [])); PT["new(train_2-5)"] = np.concatenate(list(nd._pt))
ETA["old(train_1)"] = np.concatenate(sum(eta_old.values(), [])); ETA["new(train_2-5)"] = np.concatenate(list(nd._eta))
sel = {k: ev[ev.split == k] for k in old}; sel["old(train_1)"] = ev[ev.origin == "train_1"]; sel["new(train_2-5)"] = ev[ev.origin != "train_1"]
summ = {k: {"events": len(s), "pixel_hits_per_event_mean": float(s.pixel_hits.mean()), "reco_per_event_mean": float(s.reco.mean()),
            "reco_per_event_max": int(s.reco.max()), "reco_eta2p5_per_event_mean": float(s.reco_eta2p5.mean()),
            "reco_pt_median": float(np.median(PT[k])), "reco_abs_eta_median": float(np.median(np.abs(ETA[k])))} for k, s in sel.items()}
ks = {}
for x, y in list(combinations(old, 2)) + [("old(train_1)", "new(train_2-5)")]:
    ks[f"{x}-{y}"] = {"pixel_hits_per_event": ks_2samp(sel[x].pixel_hits, sel[y].pixel_hits).pvalue,
                      "reco_per_event": ks_2samp(sel[x].reco, sel[y].reco).pvalue,
                      "reco_pt": ks_2samp(PT[x], PT[y]).pvalue, "reco_pt_D": ks_2samp(PT[x], PT[y]).statistic,
                      "reco_eta": ks_2samp(ETA[x], ETA[y]).pvalue, "reco_eta_D": ks_2samp(ETA[x], ETA[y]).statistic}
meta = {"seed": SEED, "original": {k: len(v) for k, v in old.items()}, "new": {k: len(v) for k, v in new.items()},
        "extended": {k: len(v) for k, v in ext.items()}, "new_source": str(EXT) + "/train_{2..5} (Kaggle train_2..5, prep.py)",
        "original_lists_unchanged": True}
json.dump({"meta": meta, "summary": summ, "ks_pvalues": ks}, open(OUT / "split_ext_checks.json", "w"), indent=1)
L = [f"# Extended split checks (seed {SEED}): original {meta['original']} + new {meta['new']} -> {meta['extended']}", "",
     "| set | events | pixel hits/event | reco/event (Pix0.6) | max reco/event | reco/event (|eta|<2.5) | reco pT median | reco |eta| median |", "|---|---|---|---|---|---|---|---|"]
for k, s in summ.items():
    L.append(f"| {k} | {s['events']} | {s['pixel_hits_per_event_mean']:.0f} | {s['reco_per_event_mean']:.0f} | {s['reco_per_event_max']} | {s['reco_eta2p5_per_event_mean']:.0f} | {s['reco_pt_median']:.3f} | {s['reco_abs_eta_median']:.3f} |")
L += ["", "KS p-values (pT/eta over all reconstructable particles; D = effect size):", "", "| pair | pixel hits/event | reco/event | reco pT (D) | reco eta (D) |", "|---|---|---|---|---|"]
for k, s in ks.items():
    L.append(f"| {k} | {s['pixel_hits_per_event']:.3f} | {s['reco_per_event']:.3f} | {s['reco_pt']:.3f} ({s['reco_pt_D']:.4f}) | {s['reco_eta']:.3f} ({s['reco_eta_D']:.4f}) |")
(OUT / "split_ext_checks.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
