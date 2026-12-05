"""Eval sanity check (CPU, read-only).
(1) Hit ordering: for every event in both eval h5, targets/hit_particle_id and targets/hit_valid (per hit, in the order
    the model saw them) and targets/particle_id must be identical between REF (Run 2) and NEW (M4-pre).
(2) Spot check of NEW: for N events, the predicted tracks (track_valid & track_hit_valid) vs truth (hit_particle_id):
    per track the majority particle, purity = matched hits / track hits, particle fraction = matched hits / that particle's
    hits. Per event: tracks, reconstructable particles (pt>0.6, |eta|<2.5, particle_valid), DM-style matches
    (purity > 0.5 and fraction > 0.5), duplicates, and a few example tracks.
Usage: python eval_sanity.py REF_H5 NEW_H5 [--events 3]"""
import argparse
from collections import Counter

import h5py
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("ref"); ap.add_argument("new"); ap.add_argument("--events", type=int, default=3)
a = ap.parse_args()
fr, fn = h5py.File(a.ref, "r"), h5py.File(a.new, "r")
kr, kn = list(fr.keys()), list(fn.keys())
print(f"(1) events: ref {len(kr)}, new {len(kn)}, same key set {set(kr) == set(kn)}, same key order {kr == kn}")
bad = 0
for k in kr:
    for d in ("targets/hit_particle_id", "targets/hit_valid", "targets/particle_id"):
        x, y = fr[k][d][()], fn[k][d][()]
        if x.shape != y.shape or not np.array_equal(x, y):
            bad += 1; print(f"  MISMATCH event {k} {d}: {x.shape} vs {y.shape}")
print(f"  hit ordering / truth identical in {len(kr) - bad}/{len(kr)} events x 3 arrays -> {'PASS' if bad == 0 else 'FAIL'}")

print(f"\n(2) spot check of NEW, {a.events} events")
for k in sorted(kn, key=int)[: a.events]:
    g = fn[k]
    hpid = g["targets/hit_particle_id"][0]
    tv = g["preds/final/track_valid/track_valid"][0].astype(bool)
    thv = g["preds/final/track_hit_valid/track_hit_valid"][0].astype(bool)
    pid, pv = g["targets/particle_id"][0], g["targets/particle_valid"][0].astype(bool)
    pt, eta = g["targets/particle_pt"][0], g["targets/particle_eta"][0]
    reco = pv & (pt > 0.6) & (np.abs(eta) < 2.5)
    nh_part = Counter(hpid[hpid != 0].tolist())
    rows, matched = [], Counter()
    for q in np.flatnonzero(tv):
        h = hpid[thv[q]]
        if len(h) == 0:
            rows.append((q, 0, 0, 0.0, 0.0)); continue
        p, c = Counter(h.tolist()).most_common(1)[0]
        pur = c / len(h); frac = c / nh_part[p] if p != 0 and nh_part[p] else 0.0
        rows.append((q, len(h), p, pur, frac))
        if p != 0 and pur > 0.5 and frac > 0.5:
            matched[p] += 1
    reco_ids = set(pid[reco].tolist())
    found = len(reco_ids & set(matched))
    dup = sum(v - 1 for v in matched.values())
    empty = sum(r[1] == 0 for r in rows)
    print(f"event {k}: hits {len(hpid)}, valid hits {int((hpid != 0).sum())}, predicted tracks {len(rows)} (empty {empty}), "
          f"reconstructable particles {len(reco_ids)}, found (DM-style) {found} = {found / max(1, len(reco_ids)):.3f}, "
          f"tracks matched {sum(matched.values())}, unmatched (fake) {len(rows) - sum(matched.values())}, duplicates {dup}")
    for q, n, p, pur, frac in rows[:3] + [r for r in rows if not (r[2] and r[3] > 0.5 and r[4] > 0.5)][:2]:
        tp = pt[pid == p][0] if p in pid else float("nan")
        print(f"    query {q:4d}: {n:3d} hits -> particle {p} (pt {tp:.2f} GeV, {nh_part.get(p, 0)} hits): purity {pur:.2f}, fraction {frac:.2f}")
