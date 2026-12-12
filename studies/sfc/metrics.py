"""No-training locality metrics for hit orderings.

For each valid track, hits are taken in r order; consecutive-hit gaps are measured as
cyclic distance in the serialised sequence (hepattn wraps the sequence).
  pair@w  : fraction of consecutive same-track hit pairs with gap <= w/2
            (both hits see each other in a sliding window of width w)
  chain@w : fraction of tracks whose every consecutive pair has gap <= w/2
            (track connected through the window graph)
  gapmed  : median gap (how far back an SSM must remember)
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hepattn.utils.sfc import curvature_phi, sfc_key  # noqa: E402

WINDOWS = (16, 32, 64, 128, 256, 512)
PT_BINS = (0.6, 1.0, 2.0, 4.0, 10.0, 1e9)


def T(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)


def key_sfc(df, **kw):
    r = T(df.r) if kw.pop("use_r", False) else None
    return sfc_key(T(df.eta), T(df.phi), r=r, **kw).numpy()


def key_band(df, width, phi=None, snake=True, eta=None):
    eta = df.eta.to_numpy() if eta is None else eta
    phi = df.phi.to_numpy() if phi is None else phi
    band = np.floor((eta + 4) / width)
    p = (phi + math.pi) / (2 * math.pi)
    if snake:  # alternate direction so band ends join
        p = np.where(band % 2 == 1, 1 - p, p)
    return band * 2 + p


def key_curv(df, qopt, width):
    phic = curvature_phi(T(df.phi), T(df.r), qopt).numpy()
    return key_band(df, width, phi=phic)


def key_oracle(df):
    """Sort by true particle (eta, phi), then r. Noise hits at their own (eta, phi)."""
    v = df.particle_id.to_numpy() != 0
    e = np.where(v, df.peta.fillna(0), df.eta)
    p = np.where(v, df.pphi.fillna(0), df.phi)
    k = key_band(df, 0.02, phi=p, eta=e, snake=False)
    return k + df.r.to_numpy() * 1e-6


def key_eta0(df, width):
    """Band order with eta measured from the true vertex z (removes z0 smear): oracle-ish."""
    z0 = df.pvz.fillna(0).to_numpy()
    eta0 = np.arcsinh((df.z.to_numpy() - z0) / df.r.to_numpy())
    return key_band(df, width, eta=eta0)


def orderings(df, rng):
    o = {
        "random": rng.random(len(df)),
        "phi": df.phi.to_numpy(),
        "eta": df.eta.to_numpy(),
        "oracle_truth": key_oracle(df),
    }
    for b in (6, 7, 8):
        o[f"hilbert_b{b}"] = key_sfc(df, curve="hilbert", bits=b)
    for s in (4, 16, 32):
        o[f"hilbert_b7_s{s}"] = key_sfc(df, curve="hilbert", bits=7, n_strips=s)
    o["hilbert_b5_s16_r"] = key_sfc(df, curve="hilbert", bits=5, n_strips=16, use_r=True)
    o["zorder_b7"] = key_sfc(df, curve="zorder", bits=7)
    o["zorder_b7_s16"] = key_sfc(df, curve="zorder", bits=7, n_strips=16)
    for w in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
        o[f"band{w}"] = key_band(df, w)
    for w in (0.2, 0.5):
        o[f"band{w}_eta0(oracle z0)"] = key_eta0(df, w)
    return o


def gaps(df, key):
    n = len(df)
    pos = np.empty(n, dtype=np.int64)
    pos[np.argsort(key, kind="stable")] = np.arange(n)
    d = pd.DataFrame({"pid": df.particle_id.to_numpy(), "r": df.r.to_numpy(), "pos": pos, "pt": df.pt.to_numpy()})
    d = d[d.pid != 0].sort_values(["pid", "r"])
    same = d.pid.to_numpy()[1:] == d.pid.to_numpy()[:-1]
    g = np.abs(np.diff(d.pos.to_numpy()))
    g = np.minimum(g, n - g)[same]
    return pd.DataFrame({"pid": d.pid.to_numpy()[1:][same], "gap": g, "pt": d.pt.to_numpy()[1:][same]})


def score(g, windows=WINDOWS):
    out = {}
    tr = g.groupby("pid").agg(maxgap=("gap", "max"), pt=("pt", "first"))
    for w in windows:
        out[f"pair@{w}"] = (g.gap <= w // 2).mean()
        out[f"chain@{w}"] = (tr.maxgap <= w // 2).mean()
    out["gapmed"] = g.gap.median()
    out["gap90"] = g.gap.quantile(0.9)
    return out, tr


def score_union(gs, windows=WINDOWS):
    """Multi-order: pair is linked if linked in any of the orders (gaps aligned by construction)."""
    m = gs[0].copy()
    m["gap"] = np.min(np.stack([g.gap.to_numpy() for g in gs]), axis=0)
    return score(m, windows)


def pt_table(tr, w):
    b = pd.cut(tr.pt, PT_BINS, labels=[f"{a}-{c}" for a, c in zip(PT_BINS[:-1], PT_BINS[1:])])
    return (tr.maxgap <= w // 2).groupby(b, observed=False).mean()
