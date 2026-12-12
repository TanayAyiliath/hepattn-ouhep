"""chain@w / pair@w locality metrics on the cmp pixel data: all val events, F3 filter outputs at threshold 0.1.

Usage: python run_metrics_f3.py <data_dir> <f3_val_eval.h5> <out_prefix> [n_events]

Hits: volumes 7-9, kept where the F3 prob >= 0.1 (same mask as TrackMLDataset.load_event). Sort keys are the training
keys: phi, and hepattn.utils.sfc.sfc_field(name) as computed in data.py, cast to fp32 (as the dataloader does) and sorted
with a stable argsort. Gaps are cyclic, as in metrics.py (the CPU study). Valid tracks: two cut sets,
  study : pT > 0.6, |eta| < 4,   >= 3 kept hits  (the CPU study's definition; compare with studies/sfc/README)
  cmp   : pT > 0.6, |eta| < 2.5, >= 3 kept hits  (the tracking targets of the cmp / sfc runs)
"""

import glob
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import PT_BINS, WINDOWS, score, score_union  # noqa: E402

from hepattn.utils.sfc import sfc_field  # noqa: E402

KEYS = ["phi", "sfc_band0p5", "sfc_band0p5_sh", "sfc_hilbert7"]
COMBOS = {"band0p5 pair": ["sfc_band0p5", "sfc_band0p5_sh"]}
CUTS = {"study": 4.0, "cmp": 2.5}


def load(data_dir, h5, eid):
    h = pd.read_parquet(f"{data_dir}/event{eid:09d}-hits.parquet")
    h = h[h.volume_id.isin([7, 8, 9])].copy()
    for c in "xyz":
        h[c] = h[c] * 0.01  # as data.py
    h["r"] = np.sqrt(h.x**2 + h.y**2)
    s = np.sqrt(h.x**2 + h.y**2 + h.z**2)
    h["phi"] = np.arctan2(h.y, h.x)
    h["eta"] = -np.log(np.tan(np.arccos(h.z / s) / 2))
    prob = h5[f"{eid}/preds/final/hit_filter/hit_on_valid_particle_prob"][0]
    assert len(prob) == len(h), (eid, len(prob), len(h))
    h = h[prob >= 0.1].reset_index(drop=True)
    p = pd.read_parquet(f"{data_dir}/event{eid:09d}-parts.parquet")
    p["pt"] = np.hypot(p.px, p.py)
    p["peta"] = np.arctanh(p.pz / np.sqrt(p.px**2 + p.py**2 + p.pz**2))
    return h, p[["particle_id", "pt", "peta"]]


def keys_for(h):
    eta, phi = torch.from_numpy(h.eta.to_numpy()), torch.from_numpy(h.phi.to_numpy())
    out = {"phi": torch.from_numpy(h.phi.to_numpy()).float()}
    for k in KEYS[1:]:
        out[k] = sfc_field(k, eta, phi, r=torch.from_numpy(h.r.to_numpy() * 0.1)).float()
    return {k: v.numpy() for k, v in out.items()}


def gaps(pid, r, pt, key):
    n = len(key)
    pos = np.empty(n, dtype=np.int64)
    pos[np.argsort(key, kind="stable")] = np.arange(n)
    d = pd.DataFrame({"pid": pid, "r": r, "pos": pos, "pt": pt})
    d = d[d.pid != 0].sort_values(["pid", "r"], kind="stable")
    same = d.pid.to_numpy()[1:] == d.pid.to_numpy()[:-1]
    g = np.abs(np.diff(d.pos.to_numpy()))
    g = np.minimum(g, n - g)[same]
    return pd.DataFrame({"pid": d.pid.to_numpy()[1:][same], "gap": g, "pt": d.pt.to_numpy()[1:][same]})


def main():
    data_dir, h5path, out = sys.argv[1], sys.argv[2], sys.argv[3]
    nmax = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
    ids = sorted(int(re.search(r"event(\d+)-hits", f).group(1)) for f in glob.glob(f"{data_dir}/event*-hits.parquet"))[:nmax]
    G = {c: {k: [] for k in KEYS} for c in CUTS}
    nh, nt = [], {c: [] for c in CUTS}
    with h5py.File(h5path, "r") as h5:
        for i, eid in enumerate(ids):
            h, p = load(data_dir, h5, eid)
            ks = keys_for(h)
            nh.append(len(h))
            m = h[["particle_id"]].merge(p, on="particle_id", how="left")
            cnt = h.particle_id.value_counts()
            for c, emax in CUTS.items():
                ok = p[(p.pt > 0.6) & (p.peta.abs() < emax)].particle_id
                ok = ok[ok.isin(cnt[cnt >= 3].index) & (ok != 0)]
                pid = np.where(h.particle_id.isin(ok), h.particle_id.to_numpy(), 0).astype(np.int64)
                nt[c].append(len(ok))
                pid = np.where(pid != 0, i * 10**13 + pid, 0)  # unique across events
                for k in KEYS:
                    G[c][k].append(gaps(pid, h.r.to_numpy(), m.pt.to_numpy(), ks[k]))
            if i % 50 == 0:
                print(f"{i}/{len(ids)} event {eid}: {len(h)} hits", flush=True)
    res = {"n_events": len(ids), "hits_per_event": float(np.mean(nh)), "tracks_per_event": {c: float(np.mean(v)) for c, v in nt.items()}, "cuts": {}}
    lines = [f"# chain@w locality, cmp pixel val ({len(ids)} events, F3 thr 0.1, {np.mean(nh):.0f} hits/event)", ""]
    for c in CUTS:
        g = {k: pd.concat(v, ignore_index=True) for k, v in G[c].items()}
        rows, trs = {}, {}
        for k in KEYS:
            rows[k], trs[k] = score(g[k])
        for name, ks in COMBOS.items():
            rows[name], trs[name] = score_union([g[k] for k in ks])
        t = pd.DataFrame(rows).T
        res["cuts"][c] = t.to_dict(orient="index")
        cols = [f"chain@{w}" for w in WINDOWS]
        lines += [f"## cuts '{c}': pT > 0.6, |eta| < {CUTS[c]}, >= 3 kept hits ({np.mean(nt[c]):.0f} tracks/event)", "",
                  "| order | " + " | ".join(cols) + " | gap median | gap p90 |", "|---" * (len(cols) + 3) + "|"]
        for k, r in t.iterrows():
            lines.append(f"| {k} | " + " | ".join(f"{r[x]:.3f}" for x in cols) + f" | {r['gapmed']:.0f} | {r['gap90']:.0f} |")
        lines += ["", f"chain@64 / chain@512 by pT ({c} cuts)", "", "| order | " + " | ".join(f"pT {a}-{b}" for a, b in zip(PT_BINS[:-1], PT_BINS[1:])) + " |",
                  "|---" * len(PT_BINS) + "|"]
        for k, tr in trs.items():
            b = pd.cut(tr.pt, PT_BINS)
            for w in (64, 512):
                v = (tr.maxgap <= w // 2).groupby(b, observed=False).mean()
                lines.append(f"| {k} @{w} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
        lines.append("")
    Path(out + ".md").write_text("\n".join(lines))
    Path(out + ".json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
