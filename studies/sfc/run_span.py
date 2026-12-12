"""Decoder-side metric (LSCA-style local cross-attention): a query centred on its track must see
ALL of the track's hits inside one window of the serialised sequence. span = max-min position of
a track's hits (cyclic: smallest arc). fits@w = fraction of tracks with span < w. For multi-order,
a track fits if it fits in any order (the query can use the best order)."""
import glob, sys, numpy as np, pandas as pd
from events import load_sample_parquet, load_sample_full
from metrics import key_band, key_sfc
from hepattn.utils.sfc import curvature_phi
import torch
rot = lambda p: np.remainder(p + 2 * np.pi, 2 * np.pi) - np.pi
def spans(e, key):
    n = len(e); pos = np.empty(n, np.int64); pos[np.argsort(key, kind="stable")] = np.arange(n)
    d = pd.DataFrame({"pid": e.particle_id.to_numpy(), "pos": pos, "pt": e.pt.to_numpy()})
    d = d[d.pid != 0].sort_values(["pid", "pos"])
    def arc(p):
        p = np.sort(p); g = np.diff(np.r_[p, p[0] + n]); return n - g.max()
    return d.groupby("pid").agg(span=("pos", arc), pt=("pt", "first"))
def run(evs, K, U, W):
    S = {k: pd.concat([spans(e, f(e)) for e in evs]) for k, f in K.items()}
    R = {}
    for k, s in S.items():
        R[k] = {f"fits@{w}": (s.span < w).mean() for w in W} | {"span_med": s.span.median(), "span90": s.span.quantile(.9)}
    for k, ks in U.items():
        m = np.min(np.stack([S[x].span.to_numpy() for x in ks]), 0)
        R[k] = {f"fits@{w}": (m < w).mean() for w in W} | {"span_med": np.median(m), "span90": np.quantile(m, .9)}
    return pd.DataFrame(R).T
ids = sorted(int(p.split("/")[-1][5:14]) for p in glob.glob("/home/user/sfcdata/f3_filtered/*.parquet"))
pix = [load_sample_parquet("/home/user/sfcdata", i) for i in ids]
K = {"phi": lambda e: e.phi.to_numpy(), "hilbert": lambda e: key_sfc(e, curve="hilbert", bits=7),
     "b0.5": lambda e: key_band(e, 0.5), "b0.5s": lambda e: key_band(e, 0.5, eta=e.eta.to_numpy() + 0.25, phi=rot(e.phi.to_numpy())),
     "b1.0": lambda e: key_band(e, 1.0), "b1.0s": lambda e: key_band(e, 1.0, eta=e.eta.to_numpy() + 0.5, phi=rot(e.phi.to_numpy()))}
U = {"U b0.5 pair": ["b0.5", "b0.5s"], "U b1.0 pair": ["b1.0", "b1.0s"]}
pd.set_option("display.width", 250)
W = (32, 64, 128, 256, 512, 1024, 2048)
print("PIXEL (49 ev, F3)"); t = run(pix, K, U, W); print(t.round(3).to_string()); t.to_csv("out_span_pixel.csv")
hid = sorted(int(p.split("/")[-1][5:14]) for p in glob.glob("/home/user/sfcdata/raw/*-hits.parquet"))
full = [load_sample_full("/home/user/sfcdata", i) for i in hid]
c = lambda e, k: curvature_phi(torch.as_tensor(e.phi.to_numpy()), torch.as_tensor(e.r.to_numpy()), k).numpy()
for k in (-1.0, 1.0):
    K[f"b0.5_c{k}"] = lambda e, k=k: key_band(e, 0.5, phi=c(e, k))
    K[f"b0.5s_c{k}"] = lambda e, k=k: key_band(e, 0.5, eta=e.eta.to_numpy() + 0.25, phi=rot(c(e, k)))
U["U b0.5 pair + curv ±1"] = ["b0.5", "b0.5s", "b0.5_c-1.0", "b0.5s_c-1.0", "b0.5_c1.0", "b0.5s_c1.0"]
print("FULL (20 ev)"); t = run(full, K, U, W); print(t.round(3).to_string()); t.to_csv("out_span_full.csv")
