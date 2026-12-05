"""Filter metrics from a filter *_eval.h5 at a working threshold: valid-hit recall, noise rejection (true-negative rate on hits not
on a valid particle), purity of kept hits, hits kept per event (before -> after). Same predicate data.py uses for tracking: prob >= thr."""
import argparse, h5py, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("h5"); ap.add_argument("--thr", type=float, default=0.1); ap.add_argument("--label", default="")
a = ap.parse_args()
with h5py.File(a.h5, "r") as f:
    keys = list(f.keys()); names = []
    f[keys[0]].visit(names.append)
    pk = [n for n in names if n.endswith("hit_filter/hit_on_valid_particle_prob") and "final" in n][0]
    tk = [n for n in names if n.startswith("targets") and n.endswith("hit_on_valid_particle")][0]
    print(f"{a.label} file={a.h5}\n  events={len(keys)} pred key={pk} target key={tk}")
    TP = FN = TN = FP = 0; pre, post = [], []
    for k in keys:
        p = f[k][pk][0] >= a.thr; t = f[k][tk][0].astype(bool)
        TP += int((p & t).sum()); FN += int((~p & t).sum()); TN += int((~p & ~t).sum()); FP += int((p & ~t).sum())
        pre.append(p.size); post.append(int(p.sum()))
pre, post = np.array(pre), np.array(post)
print(f"  thr={a.thr}: valid recall={TP/(TP+FN):.4f}  noise rejection={TN/(TN+FP):.4f}  purity(kept)={TP/(TP+FP):.4f}  "
      f"hits/event before={pre.mean():.0f} after={post.mean():.0f} (kept fraction {post.sum()/pre.sum():.4f}; per-event min/max kept {post.min()}/{post.max()})  "
      f"valid hits lost/event={FN/len(keys):.1f}")
