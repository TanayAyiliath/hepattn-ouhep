"""CPU-only sanity check for the hit filter (no GPU, no queue).

Answers two questions before any more GPU time is spent on P1:
  1. Are the 16 input features finite and representable in fp16 (data.py casts with .half())?
  2. How far below the trivial loss L can a *per-hit* model get?  A gradient-boosted tree sees
     each hit in isolation (no event context), so it is a floor the transformer filter must beat.

Loss is computed exactly like HitFilterTask.loss: per-event BCE with pos_weight = 1/m.

Usage (pixi default env, login or CPU node, ~5-15 min):
  python diag_filter_cpu.py --config configs/filtering.yaml --n_train 20 --n_val 10
"""

import argparse
import time

import numpy as np
import torch
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier

from hepattn.experiments.trackml.data import TrackMLDataset

FP16_MAX = 65504.0


def weighted_bce(p, y):
    """HitFilterTask loss for one event (probabilities p, labels y)."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    m = y.mean()
    return float(np.mean(-(1 / m) * y * np.log(p) - (1 - y) * np.log(1 - p)))


def trivial_loss(y):
    m = y.mean()
    p = 1 / (2 - m)
    return weighted_bce(np.full_like(y, p, dtype=float), y)


def load(ds, idx, fields):
    inputs, targets = ds[idx]
    x = np.stack([inputs[f"hit_{f}"][0].float().numpy() for f in fields], axis=1)
    y = targets["hit_on_valid_particle"][0].numpy().astype(np.float64)
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/filtering.yaml")
    ap.add_argument("--n_train", type=int, default=20)
    ap.add_argument("--n_val", type=int, default=10)
    ap.add_argument("--max_train_hits", type=int, default=400_000)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    d = cfg["data"]
    fields = cfg["model"]["model"]["init_args"]["input_nets"]["init_args"]["modules"][0]["init_args"]["fields"]
    common = {
        "inputs": {"hit": fields},
        "targets": d["targets"],
        "hit_volume_ids": d["hit_volume_ids"],
        "particle_min_pt": d["particle_min_pt"],
        "particle_max_abs_eta": d["particle_max_abs_eta"],
        "particle_min_num_hits": d["particle_min_num_hits"],
        "event_max_num_particles": d["event_max_num_particles"],
    }
    res = {}
    for dtype in ["float32", "float16", "bfloat16"]:
        tr = TrackMLDataset(d["train_dir"], num_events=args.n_train, input_dtype=dtype, **common)
        va = TrackMLDataset(d["val_dir"], num_events=args.n_val, input_dtype=dtype, **common)
        t0 = time.time()
        Xtr, Ytr = zip(*[load(tr, i, fields) for i in range(len(tr))])
        val = [load(va, i, fields) for i in range(len(va))]
        print(f"[{dtype}] loaded {len(Xtr)}+{len(val)} events in {time.time() - t0:.0f}s")

        if dtype == "float32":
            X = np.concatenate(Xtr)
            print("\nfeature              min          max      |max|>fp16  non-finite  fp16 rel.err(median)")
            for j, f in enumerate(fields):
                c = X[:, j]
                fin = np.isfinite(c)
                rel = np.median(np.abs(c[fin].astype(np.float16).astype(np.float32) - c[fin]) / (np.abs(c[fin]) + 1e-12))
                print(f"{f:12s} {np.nanmin(c[fin]):12.4g} {np.nanmax(c[fin]):12.4g} {np.sum(np.abs(c[fin]) > FP16_MAX):10d} {np.sum(~fin):10d}   {rel:.2e}")
            phi = X[:, fields.index("phi")]
            print(f"\nunique phi fp32/fp16 (first event): {len(np.unique(Xtr[0][:, fields.index('phi')]))} / "
                  f"{len(np.unique(Xtr[0][:, fields.index('phi')].astype(np.float16)))} of {len(Xtr[0])} hits")
            print(f"label fraction m: train {np.mean([y.mean() for y in Ytr]):.4f}  val {np.mean([y.mean() for _, y in val]):.4f}")

        X = np.concatenate(Xtr)
        Y = np.concatenate(Ytr)
        # event-level pos_weight is ~constant (m 0.14-0.18), so a global weight is a good proxy for training
        w = np.where(Y > 0, 1 / Y.mean(), 1.0)
        sel = np.random.default_rng(0).permutation(len(Y))[: args.max_train_hits]
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, early_stopping=False)
        t0 = time.time()
        clf.fit(X[sel], Y[sel], sample_weight=w[sel])
        print(f"[{dtype}] BDT fit {time.time() - t0:.0f}s")

        losses, trivial, eff_pur = [], [], []
        for x, y in val:
            p = clf.predict_proba(x)[:, 1]
            losses.append(weighted_bce(p, y))
            trivial.append(trivial_loss(y))
            thr = np.quantile(p[y > 0], 0.01)  # threshold keeping 99% of valid hits
            keep = p >= thr
            eff_pur.append((y[keep].sum() / y.sum(), y[keep].mean(), keep.mean()))
        e = np.mean(eff_pur, axis=0)
        res[dtype] = np.mean(losses)
        print(f"[{dtype}] val loss BDT {np.mean(losses):.4f} | trivial L {np.mean(trivial):.4f} | "
              f"@99% eff: purity {e[1]:.3f}, hits kept {e[2]:.3f}\n")

    print("Interpretation (Run 0 best = 1.129, Oct-25 best = 0.421, upstream filter ckpt = 0.158):")
    print("  BDT >~ 1.1        -> labels/features broken in prep: fix data before touching the model")
    print("  BDT << 1.13       -> per-hit info alone beats Run 0: GPU training/numerics is the problem")
    print("  fp16 >> fp32 loss -> the .half() input cast destroys information")
    print("  bf16 >> fp32 loss -> bf16 inputs (8-bit mantissa) destroy information")


if __name__ == "__main__":
    main()
