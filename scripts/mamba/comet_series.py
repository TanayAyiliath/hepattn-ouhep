"""Read-only: per-step series of some metrics of one Comet experiment; counts non-finite values and lists the metric
names that look like loss / grad / nan diagnostics. comet_ml.API() reads COMET_API_KEY from the environment; the key is
never printed or written.  Usage: python comet_series.py EXPERIMENT_KEY [METRIC ...]"""
import math
import os
import sys

import comet_ml

if not os.environ.get("COMET_API_KEY"):
    sys.exit("COMET_API_KEY is not set (source ~/.bashrc first)")
key, want = sys.argv[1], sys.argv[2:] or ["train/loss", "train_loss", "train/loss_step"]
e = comet_ml.API().get_experiment_by_key(key)
if e is None:
    sys.exit(f"experiment {key} not found")
names = sorted({m["name"] for m in e.get_metrics_summary()})
print("experiment", key, e.get_name(), "|", len(names), "metrics")
print("loss/grad/nan-like metric names:", [n for n in names if any(s in n.lower() for s in ("train", "grad", "nan", "finite"))])
for w in want:
    rows = e.get_metrics(w)
    if not rows:
        print(f"{w}: not logged"); continue
    vals = []
    for r in rows:
        try: vals.append((int(r.get("step") or -1), float(r["metricValue"])))
        except (TypeError, ValueError): vals.append((int(r.get("step") or -1), float("nan")))
    bad = [(s, v) for s, v in vals if not math.isfinite(v)]
    steps = sorted({s for s, _ in vals})
    print(f"{w}: {len(vals)} points, steps {steps[0]}..{steps[-1]} (spacing ~{(steps[-1] - steps[0]) / max(1, len(steps) - 1):.0f}), "
          f"non-finite {len(bad)} {bad[:10]}; min {min(v for _, v in vals if math.isfinite(v)):.4g} max {max(v for _, v in vals if math.isfinite(v)):.4g}")
