"""Prompt 06 step 3 report (2026-12-27). One table per test, on all 885 test_ext events and on the clean 708 (id >= 2820).
3a crowd shuffle (SortKeyShuffle block 16; modes all / dense / sparse) on mamba-opt s42 and attn s42 vs the unshuffled run:
   checks each sort_key_shuffle.json (events 885, mode, mean |shift|), DM / perfect overall and in density groups:
   n_dR10 tertiles (other reconstructable particles within dR 1.0 at the first hit; integer cut values, ties together,
   edges from the 885-event pT > 0.6 set) and shared hits n_shared_05mm 0 / 1 / >= 2.
3b attention window 1024 at inference (trained 512), attn s42 and s3: DM / perfect for pT 0.6-0.9 and 0.9-1.5 vs 512.
Particles: reconstructable, pT > 0.6, |eta| < 4 (headline set; per-particle eff_dm / eff_perfect from parts_<run>.parquet).
Differences are paired (same particles); SE = event-block bootstrap (2000 multinomial event-weight replicates, seed 12345).
Overall 885 values are cross-checked against each eval's metrics.json headline (must agree to 1e-9).
Writes binned/step3.md and step3.csv."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

B = Path(__file__).resolve().parent
C = Path("/ourdisk/hpc/ouhep/tanay/dont_archive/pix06cmp")


def require(f):  # fail closed: input must exist and be non-empty
    f = Path(f)
    if not f.exists() or f.stat().st_size == 0:
        sys.exit(f"FAIL: {f} missing/empty")
    return f

SHUF = [(f"nt_shuf-{m}_{r}", r, m) for r in ["pix06_mamba-opt_s42", "pix06_attn_s42"] for m in ["all", "dense", "sparse"]]
WIN = [(f"nt_win1024_{r}", r, "win1024") for r in ["pix06_attn_s42", "pix06_attn_s3"]]
SUBS = {"885": lambda s: s >= 0, "708": lambda s: s >= 2820}
LAB = {"pix06_mamba-opt_s42": "mamba-opt s42", "pix06_attn_s42": "attn s42", "pix06_attn_s3": "attn s3"}

dens = pd.read_parquet(B / "density_parts.parquet").set_index(["sample_id", "particle_id"])


def load(run):
    p = pd.read_parquet(B / f"parts_{run}.parquet", columns=["sample_id", "particle_id", "pt", "eta", "reconstructable_no_pt", "eff_dm", "eff_perfect"])
    p = p[p.reconstructable_no_pt.astype(bool) & (p.pt > 0.6) & (p.eta.abs() < 4)]
    return p.set_index(["sample_id", "particle_id"]).sort_index()


bases = {r: load(r) for r in {b for _, b, _ in SHUF + WIN}}
idx = next(iter(bases.values())).index
for r, p in bases.items():
    assert p.index.equals(idx), r
D = dens.loc[idx]
assert len(D) == len(idx) and D.n_dR10.notna().all()
sid = idx.get_level_values(0).values
uev, evi = np.unique(sid, return_inverse=True)
W = np.random.default_rng(12345).multinomial(len(uev), np.ones(len(uev)) / len(uev), size=2000).astype(np.float64)


def tert(x):
    vals, cnt = np.unique(x, return_counts=True); cf = np.cumsum(cnt) / cnt.sum(); best = None
    for i in range(len(vals)):
        for k in range(i + 1, len(vals) - 1):
            c = abs(cf[i] - 1 / 3) + abs(cf[k] - 2 / 3)
            if best is None or c < best[0]:
                best = (c, vals[i], vals[k])
    return best[1], best[2]


xd = D.n_dR10.values
a, b = tert(xd[(D.n_dR10 >= 0).values])  # 885-event edges
groups = {f"n_dR10 <= {a}": xd <= a, f"{a} < n_dR10 <= {b}": (xd > a) & (xd <= b), f"n_dR10 > {b}": xd > b,
          "shared 0": D.n_shared_05mm.values == 0, "shared 1": D.n_shared_05mm.values == 1, "shared >= 2": D.n_shared_05mm.values >= 2}
pt = bases["pix06_attn_s42"].pt.values
ptg = {"pT 0.6-0.9": (pt > 0.6) & (pt <= 0.9), "pT 0.9-1.5": (pt > 0.9) & (pt <= 1.5), "pT > 0.6 (all)": pt > 0.6}


def stats(ev_new, ev_old, mask):
    """eff new / old and paired diff with bootstrap SE over events (mask selects particles and the event subset)."""
    n = np.bincount(evi[mask], minlength=len(uev)).astype(float)
    sn = np.bincount(evi[mask], weights=ev_new[mask], minlength=len(uev))
    so = np.bincount(evi[mask], weights=ev_old[mask], minlength=len(uev))
    en, eo = sn.sum() / n.sum(), so.sum() / n.sum()
    bn, bo, bd = W @ sn, W @ so, W @ n
    se = np.std(bn / bd - bo / bd, ddof=1)
    return int(n.sum()), en, eo, en - eo, se


rows, chk = [], []
for name, base, mode in SHUF + WIN:
    e = C / name / "eval"
    m = json.load(open(require(e / "metrics.json")))
    if mode != "win1024":
        j = json.load(open(require(e / "sort_key_shuffle.json")))
        ok = j["events"] == 885 and j["mode"] == mode and j["block"] == 16
        chk.append(f"| {name} | {j['mode']} | {j['events']} | {j['block']} | {j['mean_abs_shift']:.3f} | {j['max_abs_shift']:.0f} | {j['frac_hits_moved']:.3f} | {'OK' if ok else 'FAIL'} |")
        assert ok, name
    p = load(name)
    assert p.index.equals(idx), name
    h = m["headline"]
    for k, col in [("eff_dm", "eff_dm"), ("eff_perfect", "eff_perfect")]:
        v = p[col].astype(float).mean()
        assert abs(v - h[k]) < 1e-9, (name, k, v, h[k])
    for metric in ["eff_dm", "eff_perfect"]:
        new, old = p[metric].astype(float).values, bases[base][metric].astype(float).values
        G = {"overall": np.ones(len(idx), bool)} | (groups if mode != "win1024" else ptg)
        for sub, f in SUBS.items():
            sm = f(sid)
            for g, gm in G.items():
                n, en, eo, d, se = stats(new, old, gm & sm)
                rows.append(dict(test="window 1024" if mode == "win1024" else f"shuffle {mode}", run=LAB[base], subset=sub,
                                 metric=metric.replace("eff_", ""), group=g, n=n, new=en, base=eo, diff=d, se=se))
R = pd.DataFrame(rows)
R.to_csv(B / "step3.csv", index=False)


def tbl(df):
    out = ["| model | group | n particles | DM base | DM test | ΔDM ± SE | perfect base | perfect test | Δperfect ± SE |", "|---|---|---|---|---|---|---|---|---|"]
    for (run, g), x in df.groupby(["run", "group"], sort=False):
        d = x.set_index("metric")
        out.append(f"| {run} | {g} | {d.loc['dm', 'n']:,} | {100 * d.loc['dm', 'base']:.2f} | {100 * d.loc['dm', 'new']:.2f} | {100 * d.loc['dm', 'diff']:+.2f} ± {100 * d.loc['dm', 'se']:.2f} | "
                   f"{100 * d.loc['perfect', 'base']:.2f} | {100 * d.loc['perfect', 'new']:.2f} | {100 * d.loc['perfect', 'diff']:+.2f} ± {100 * d.loc['perfect', 'se']:.2f} |")
    return "\n".join(out)


md = ["# Prompt 06 step 3: crowd shuffle and attention window 1024", "", __doc__.strip(), "",
      "## sort_key_shuffle.json checks", "", "| eval | mode | events | block | mean abs shift | max | frac hits moved | check |", "|---|---|---|---|---|---|---|---|", *chk, "",
      f"Density tertile edges (885, pT > 0.6): n_dR10 <= {a} / {a} < n_dR10 <= {b} / > {b}. Values in %; Δ = test - base (paired).", ""]
for t in ["shuffle all", "shuffle dense", "shuffle sparse", "window 1024"]:
    for sub in SUBS:
        md += [f"## {t}, {sub} events", "", tbl(R[(R.test == t) & (R.subset == sub)]), ""]
md += ["Window 1024 is indicative only (one inference-time change; model trained with window 512)."]
(B / "step3.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
