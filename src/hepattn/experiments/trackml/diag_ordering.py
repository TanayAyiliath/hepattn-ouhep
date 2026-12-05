"""CPU-only: how 'local' is each 1D hit ordering for real tracks?

For a sequence model (window attention or Mamba) the relevant number is the distance, in sequence
positions, between hits of the same particle. Reports per ordering:
  span  = last - first position of a particle's hits (percentiles over particles)
  in_w  = fraction of particles whose span fits in the attention window (default 512)
Also split by pT bin, since low-pT tracks curve more in phi.

Usage:  python diag_ordering.py --data_dir /ourdisk/.../data_all/val --n 5 --min_pt 0.6 --max_eta 2.5
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def hilbert_index(x, y, order=16):
    """Hilbert curve index for integer coords in [0, 2**order)."""
    x, y = x.astype(np.int64).copy(), y.astype(np.int64).copy()
    d = np.zeros_like(x)
    s = 1 << (order - 1)
    while s > 0:
        rx = ((x & s) > 0).astype(np.int64)
        ry = ((y & s) > 0).astype(np.int64)
        d += s * s * ((3 * rx) ^ ry)
        swap = ry == 0
        flip = swap & (rx == 1)
        x[flip] = s - 1 - x[flip]
        y[flip] = s - 1 - y[flip]
        x[swap], y[swap] = y[swap], x[swap].copy()
        s >>= 1
    return d


def orderings(h):
    q = lambda v, lo, hi: np.clip((v - lo) / (hi - lo) * 65535, 0, 65535)  # noqa: E731
    eta = h.eta.to_numpy()
    phi = h.phi.to_numpy()
    out = {
        "phi": np.argsort(phi, kind="stable"),
        "eta": np.argsort(eta, kind="stable"),
        "hilbert(phi,eta)": np.argsort(hilbert_index(q(phi, -np.pi, np.pi), q(eta, -4.5, 4.5)), kind="stable"),
    }
    for nb in (4, 8):
        band = np.digitize(eta, np.linspace(-4.5, 4.5, nb + 1))
        out[f"eta{nb}bands>phi"] = np.lexsort((phi, band))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--min_pt", type=float, default=0.6)
    ap.add_argument("--max_eta", type=float, default=2.5)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--volumes", type=int, nargs="+", default=[7, 8, 9])
    a = ap.parse_args()

    rows = []
    for hp in sorted(Path(a.data_dir).glob("event*-hits.parquet"))[: a.n]:
        h = pd.read_parquet(hp)
        p = pd.read_parquet(str(hp).replace("-hits", "-parts"))
        h = h[h.volume_id.isin(a.volumes)].reset_index(drop=True)
        r = np.hypot(h.x, h.y)
        h["phi"] = np.arctan2(h.y, h.x)
        h["eta"] = np.arcsinh(h.z / r)
        p["pt"] = np.hypot(p.px, p.py)
        p["eta"] = np.arcsinh(p.pz / p.pt)
        p = p[(p.pt > a.min_pt) & (p.eta.abs() < a.max_eta)]
        cnt = h.particle_id.value_counts()
        p = p[p.particle_id.isin(cnt[cnt >= 3].index)]
        pt_of = p.set_index("particle_id").pt
        on = h.particle_id.isin(p.particle_id).to_numpy()
        for name, idx in orderings(h).items():
            pos = np.empty(len(h), np.int64)
            pos[idx] = np.arange(len(h))
            g = pd.DataFrame({"pid": h.particle_id[on].to_numpy(), "pos": pos[on]}).groupby("pid").pos
            span = (g.max() - g.min()).to_frame("span")
            span["pt"] = pt_of.reindex(span.index).to_numpy()
            span["ordering"] = name
            rows.append(span)
        print(f"{hp.name}: {len(h)} hits, {len(p)} particles")

    df = pd.concat(rows)
    df["ptbin"] = pd.cut(df.pt, [0, 0.9, 2, 1e9], labels=["<0.9", "0.9-2", ">2"])
    w = a.window
    print(f"\nspan of a particle's hits in sequence positions (window = {w})")
    print(f"{'ordering':20s} {'p50':>7s} {'p90':>7s} {'p99':>8s} {'in_w all':>9s} {'<0.9':>6s} {'0.9-2':>6s} {'>2':>6s}")
    for name, d in df.groupby("ordering", sort=False):
        s = d.span
        by = d.groupby("ptbin", observed=False).span.apply(lambda x: (x < w).mean())
        print(f"{name:20s} {s.quantile(.5):7.0f} {s.quantile(.9):7.0f} {s.quantile(.99):8.0f} {(s < w).mean():9.3f} "
              + " ".join(f"{by.get(k, np.nan):6.3f}" for k in ["<0.9", "0.9-2", ">2"]))


if __name__ == "__main__":
    main()
