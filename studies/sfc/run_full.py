"""Full-detector (pixel+strip, r up to 1 m) locality metrics: where low-pT phi drift matters."""
import glob, numpy as np, pandas as pd
from events import load_sample_full
from metrics import gaps, score, score_union, pt_table, key_band, key_sfc
from hepattn.utils.sfc import curvature_phi
import torch
ids = sorted(int(p.split("/")[-1][5:14]) for p in glob.glob("/home/user/sfcdata/raw/*-hits.parquet"))
evs = [load_sample_full("/home/user/sfcdata", i) for i in ids]
print("events", len(evs), "hits/ev", int(np.mean([len(e) for e in evs])), "tracks/ev", int(np.mean([e.particle_id[e.particle_id != 0].nunique() for e in evs])))
rot = lambda p: np.remainder(p + 2 * np.pi, 2 * np.pi) - np.pi
def curv(e, k):
    return curvature_phi(torch.as_tensor(e.phi.to_numpy()), torch.as_tensor(e.r.to_numpy()), k).numpy()
K = {"phi": lambda e: e.phi.to_numpy(), "hilbert": lambda e: key_sfc(e, curve="hilbert", bits=8)}
for w in (0.5, 0.25):
    K[f"b{w}"] = lambda e, w=w: key_band(e, w)
    K[f"b{w}s"] = lambda e, w=w: key_band(e, w, eta=e.eta.to_numpy() + w / 2, phi=rot(e.phi.to_numpy()))
for k in (-1.0, -0.5, 0.5, 1.0):
    K[f"b0.5_c{k}"] = lambda e, k=k: key_band(e, 0.5, phi=curv(e, k))
    K[f"b0.5s_c{k}"] = lambda e, k=k: key_band(e, 0.5, eta=e.eta.to_numpy() + 0.25, phi=rot(curv(e, k)))
G = {k: pd.concat([gaps(e, f(e)) for e in evs], keys=range(len(evs))).reset_index(level=0).assign(pid=lambda d: d.level_0 * 10**12 + d.pid) for k, f in K.items()}
W = (16, 32, 64, 128, 256, 512, 1024, 2048)
R, T = {}, {}
for k in ("phi", "hilbert", "b0.5", "b0.25"):
    R[k], T[k] = score(G[k], W)
U = {"U b0.5+s": ["b0.5", "b0.5s"], "U b0.25+s": ["b0.25", "b0.25s"],
     "U b0.5+s, curv ±1": ["b0.5", "b0.5s", "b0.5_c-1.0", "b0.5s_c-1.0", "b0.5_c1.0", "b0.5s_c1.0"],
     "U b0.5+s, curv ±0.5,±1": ["b0.5", "b0.5s"] + [f"b0.5{s}_c{k}" for k in (-1.0, -0.5, 0.5, 1.0) for s in ("", "s")],
     "U b0.5 curv -1,0,+1 (3 orders)": ["b0.5", "b0.5s_c-1.0", "b0.5_c1.0"],
     "U phi + b0.5+s": ["phi", "b0.5", "b0.5s"]}
for k, ks in U.items():
    R[k], T[k] = score_union([G[x] for x in ks], W)
t = pd.DataFrame(R).T
pd.set_option("display.width", 250)
print(t[[f"chain@{w}" for w in W] + ["gapmed", "gap90"]].round(3).to_string())
print("\nchain by pT at w=64 / w=512")
for w in (64, 512):
    print(w); print(pd.DataFrame({k: pt_table(T[k], w) for k in ["phi", "U b0.5+s", "U b0.5+s, curv ±1", "U b0.5 curv -1,0,+1 (3 orders)"]}).T.round(3).to_string())
t.to_csv("out_metrics_full.csv")
