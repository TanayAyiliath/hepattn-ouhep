"""Hit-order check for tracking PredictionWriter output (upstream PRs #253/#255/#258: sorted preds vs unsorted targets).

For a few events of an eval h5:
  1. Reload the event with the run's own data config and compare targets/hit_particle_id in the h5 with the truth
     particle_id of each hit (dataset order, keyed by hit_id): targets must be in dataset (input) order.
  2. For predicted-valid tracks with >= 3 hits, the purity of the predicted hit set w.r.t. truth particle ids, assuming
     the pred hit axis is (a) in input order, (b) in phi-sorted order, (c) randomly permuted. If preds are in input order,
     (a) is clearly above (b) and (c) for a trained model. For an untrained model all three are low: then only 1. counts.
Usage: order_check.py <eval.h5> <run config.yaml> [--n 3] [--require-purity-gap 0.2]
"""

import argparse
import sys

import h5py
import numpy as np
import yaml

from hepattn.experiments.trackml.data import TrackMLDataset

p = argparse.ArgumentParser()
p.add_argument("h5")
p.add_argument("config")
p.add_argument("--n", type=int, default=3)
p.add_argument("--require-purity-gap", type=float, default=None)
p.add_argument("--test_dir", default=None, help="override data.test_dir (as passed to the test run)")
p.add_argument("--hit_eval_test", default=None, help="override data.hit_eval_test")
a = p.parse_args()

d = yaml.safe_load(open(a.config))["data"]
d["test_dir"] = a.test_dir or d["test_dir"]
d["hit_eval_test"] = a.hit_eval_test or d["hit_eval_test"]
skip = {"train_dir", "val_dir", "test_dir", "num_workers", "num_train", "num_val", "num_test", "pin_memory",
        "hit_eval_train", "hit_eval_val", "hit_eval_test", "batch_size"}
kw = {k: v for k, v in d.items() if k not in skip}
ds = TrackMLDataset(dirpath=d["test_dir"], num_events=-1, hit_eval_path=d["hit_eval_test"], **kw)
rng = np.random.default_rng(0)
ok = True
gaps = []


def purity(masks, labels):
    out = []
    for m in masks:
        lab = labels[m]
        lab = lab[lab != 0]  # 0 = noise in TrackML
        n = int(m.sum())
        out.append(np.bincount(np.unique(lab, return_inverse=True)[1]).max() / n if lab.size else 0.0)
    return float(np.mean(out)) if out else float("nan")


with h5py.File(a.h5, "r") as f:
    keys = list(f.keys())[: a.n]
    first = keys[0]
    print("h5 layout (first event):")
    f[first].visit(lambda name: print("   ", name, getattr(f[first][name], "shape", "")))
    for sid in keys:
        g = f[sid]
        idx = ds.sample_ids.index(int(sid))
        hits, _ = ds.load_event(idx)
        truth_pid = hits["particle_id"].to_numpy()
        hit_ids = hits["hit_id"].to_numpy()
        tgt_pid = g["targets/hit_particle_id"][0]
        same = tgt_pid.shape == truth_pid.shape and np.array_equal(tgt_pid, truth_pid)
        ok &= same
        # explicit dataset names: the groups also hold *_prob and track_class, and keys() is alphabetical
        # (taking the first key read track_class instead of track_valid; fixed after 36662498)
        mask = g["preds/final/track_hit_valid/track_hit_valid"][0]
        tv = g["preds/final/track_valid/track_valid"][0]
        mask = np.asarray(mask, bool)
        sel = np.asarray(tv, bool) & (mask.sum(-1) >= 3)
        ok &= mask.shape[-1] == truth_pid.shape[0]
        order_sorted = np.argsort(hits["phi"].to_numpy(), kind="stable")
        pa = purity(mask[sel], truth_pid)
        pb = purity(mask[sel], truth_pid[order_sorted])
        pc = purity(mask[sel], truth_pid[rng.permutation(truth_pid.size)])
        gaps.append(pa - max(pb, pc))
        print(f"event {sid}: n_hits={truth_pid.size} hit_id[:5]={hit_ids[:5].tolist()} targets==truth(by dataset hit order): {same}; "
              f"pred mask N={mask.shape[-1]}; valid tracks>=3 hits: {int(sel.sum())}; purity input-order={pa:.3f} "
              f"phi-sorted={pb:.3f} random={pc:.3f}")
if a.require_purity_gap is not None:
    g = float(np.nanmean(gaps))
    print(f"mean purity gap (input-order minus best alternative) = {g:.3f}, required >= {a.require_purity_gap}")
    ok &= g >= a.require_purity_gap
print("ORDER CHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
