"""Event loaders for the SFC ordering study. Output: one DataFrame per event with
hit columns eta, phi, r (m), z (m), particle_id (0 = noise / not reconstructable),
and particle columns pt, q, peta, pphi, pvz (m) joined per hit (NaN for noise)."""

from pathlib import Path

import numpy as np
import pandas as pd

PIX = [7, 8, 9]


def _hit_coords(h):
    h["r"] = np.hypot(h.x, h.y)
    h["phi"] = np.arctan2(h.y, h.x)
    h["eta"] = np.arcsinh(h.z / h.r)
    return h


def _parts(p):
    p = p.copy()
    p["pt"] = np.hypot(p.px, p.py)
    p["peta"] = np.arcsinh(p.pz / p.pt)
    p["pphi"] = np.arctan2(p.py, p.px)
    p["pvz"] = p.vz
    return p[["particle_id", "pt", "q", "peta", "pphi", "pvz"]]


def _select(m, min_pt, max_eta, min_hits):
    ok = (m.pt > min_pt) & (m.peta.abs() < max_eta)
    cnt = m[ok].groupby("particle_id").size()
    good = cnt[cnt >= min_hits].index
    m["valid"] = m.particle_id.isin(good) & ok
    return m


def load_repo_csv(stem, min_pt=0.6, max_eta=4.0, min_hits=3, keep_other=0.15, seed=0):
    """Kaggle csv event (repo data/trackml/raw). Pixel hits only. Emulates a hit filter:
    keep all hits of valid particles plus a random fraction keep_other of the rest."""
    h = pd.read_csv(f"{stem}-hits.csv.gz")
    t = pd.read_csv(f"{stem}-truth.csv.gz")[["hit_id", "particle_id"]]
    p = _parts(pd.read_csv(f"{stem}-particles.csv.gz"))
    h = h[h.volume_id.isin(PIX)].merge(t, on="hit_id")
    for c in "xyz":
        h[c] = h[c] * 1e-3  # mm -> m
    p["pvz"] = p.pvz * 1e-3
    m = _select(_hit_coords(h).merge(p, on="particle_id", how="left"), min_pt, max_eta, min_hits)
    rng = np.random.default_rng(seed)
    keep = m.valid | (rng.random(len(m)) < keep_other)
    m = m[keep].reset_index(drop=True)
    m.loc[~m.valid, "particle_id"] = 0
    return m


def load_sample_parquet(root, event, min_pt=0.6, max_eta=4.0, min_hits=3, with_cluster=False):
    """OSCER sample (~/sfc_sample): F3-filtered hits (pass_f3_thr0p1) + raw particles.
    Sample coords are mm*0.01 (10 cm units) -> converted to m. Particle vz mm -> m.
    with_cluster: join cluster-shape features (geta, gphi, leta, lphi, cell_count, charge_sum)
    and truth momentum at the hit (tpx, tpy, tpz) from raw hits (needs the -hits file)."""
    root = Path(root)
    f = pd.read_parquet(root / "f3_filtered" / f"event{int(event):09d}-f3.parquet")
    f = f[f.pass_f3_thr0p1].copy()
    for c in "xyz":
        f[c] = f[c] * 0.1
    p = _parts(pd.read_parquet(root / "raw" / f"event{int(event):09d}-parts.parquet"))
    p["pvz"] = p.pvz * 1e-3
    if with_cluster:
        cols = ["hit_id", "geta", "gphi", "leta", "lphi", "cell_count", "charge_sum", "tpx", "tpy", "tpz"]
        h = pd.read_parquet(root / "raw" / f"event{int(event):09d}-hits.parquet", columns=cols)
        f = f.merge(h, on="hit_id", how="left")
    m = _select(_hit_coords(f).merge(p, on="particle_id", how="left"), min_pt, max_eta, min_hits)
    m.loc[~m.valid, "particle_id"] = 0
    return m.reset_index(drop=True)


def load_sample_full(root, event, min_pt=0.6, max_eta=4.0, min_hits=3, keep_other=0.1, seed=0, volumes=None):
    """Full detector (pixel + strips) from the OSCER raw hits parquet (mm), truth-emulated filter:
    all hits of valid particles + a random fraction keep_other of the rest."""
    root = Path(root)
    h = pd.read_parquet(root / "raw" / f"event{int(event):09d}-hits.parquet", columns=["hit_id", "x", "y", "z", "volume_id", "particle_id"])
    if volumes is not None:
        h = h[h.volume_id.isin(volumes)]
    for c in "xyz":
        h[c] = h[c] * 1e-3
    p = _parts(pd.read_parquet(root / "raw" / f"event{int(event):09d}-parts.parquet"))
    p["pvz"] = p.pvz * 1e-3
    m = _select(_hit_coords(h).merge(p, on="particle_id", how="left"), min_pt, max_eta, min_hits)
    rng = np.random.default_rng(seed)
    m = m[m.valid | (rng.random(len(m)) < keep_other)].reset_index(drop=True)
    m.loc[~m.valid, "particle_id"] = 0
    return m
