"""Run locality metrics over events. Usage: python run_metrics.py repo|sample [root] [n_events]"""
import sys, glob
import numpy as np, pandas as pd
from events import load_repo_csv, load_sample_parquet
from metrics import orderings, gaps, score, score_union, pt_table, WINDOWS

src = sys.argv[1]
if src == "repo":
    evs = [load_repo_csv(s[:-12]) for s in sorted(glob.glob("../../data/trackml/raw/*-hits.csv.gz"))]
else:
    root = sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    ids = sorted(int(p.split("/")[-1][5:14]) for p in glob.glob(f"{root}/f3_filtered/*.parquet"))[:n]
    evs = [load_sample_parquet(root, i) for i in ids]
print("events", len(evs), "hits/ev", np.mean([len(e) for e in evs]).round(), "tracks/ev", np.mean([e.particle_id[e.particle_id!=0].nunique() for e in evs]).round())

rng = np.random.default_rng(0)
G = {}
for e in evs:
    for k, key in orderings(e, rng).items():
        G.setdefault(k, []).append(gaps(e, key))
G = {k: pd.concat(v, keys=range(len(v))).reset_index(level=0).assign(pid=lambda d: d.level_0 * 10**12 + d.pid) for k, v in G.items()}
rows, trs = {}, {}
for k, g in G.items():
    rows[k], trs[k] = score(g)
combos = {
    "multi:phi+eta": ["phi", "eta"],
    "multi:hilbert_b7_s16+band0.2": ["hilbert_b7_s16", "band0.2"],
    "multi:band0.1+band0.2+band0.5": ["band0.1", "band0.2", "band0.5"],
    "multi:phi+band0.2": ["phi", "band0.2"],
}
for k, ks in combos.items():
    rows[k], trs[k] = score_union([G[x] for x in ks])
t = pd.DataFrame(rows).T
cols = [f"chain@{w}" for w in WINDOWS] + [f"pair@{w}" for w in (32, 128)] + ["gapmed", "gap90"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(t[cols].sort_values("chain@64", ascending=False).round(3).to_string())
print("\nchain@64 by pT")
print(pd.DataFrame({k: pt_table(trs[k], 64) for k in ["random","phi","eta","hilbert_b7","hilbert_b7_s16","band0.2","band0.5","band0.2_eta0(oracle z0)","oracle_truth"]}).T.round(3).to_string())
t.to_csv(f"out_metrics_{src}.csv")
