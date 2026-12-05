"""Load one event through a TrackMLDataset built from a run's merged config.yaml (train split, as in training) and report
the data settings, max charge_frac (dataframe after load_event and model input tensor after the cast), and hit counts.
Usage: event_check.py <config.yaml> [--event 1266]"""
import argparse
import pandas as pd, torch, yaml
from hepattn.experiments.trackml.data import TrackMLDataset

p = argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("--event", type=int, default=1266); a = p.parse_args()
d = yaml.safe_load(open(a.config))["data"]
print(f"config: {a.config}")
for k in ("feature_clip", "particle_min_pt", "particle_max_abs_eta", "particle_min_num_hits", "input_dtype", "hit_filter_threshold", "hit_eval_train"):
    print(f"  data.{k} = {d.get(k)!r}")
print(f"  trainer.precision = {yaml.safe_load(open(a.config))['trainer']['precision']!r}")
skip = {"train_dir", "val_dir", "test_dir", "num_workers", "num_train", "num_val", "num_test", "pin_memory",
        "hit_eval_train", "hit_eval_val", "hit_eval_test", "batch_size"}
kw = {k: v for k, v in d.items() if k not in skip}
ds = TrackMLDataset(dirpath=d["train_dir"], num_events=-1, hit_eval_path=d.get("hit_eval_train"), **kw)
idx = ds.sample_ids.index(a.event)
raw = pd.read_parquet(f"{d['train_dir']}/event{a.event:09d}-hits.parquet")
print(f"event {a.event} (train idx {idx}):")
if "charge_frac" in raw: print(f"  raw parquet charge_frac max = {raw['charge_frac'].max():.6g} (all volumes, {len(raw)} hits)")
hits, parts = ds.load_event(idx)
print(f"  load_event: hits={len(hits)} (after volume selection{' + hit filter' if d.get('hit_eval_train') else ''}), "
      f"charge_frac max={hits['charge_frac'].max():.6g}, on_valid_particle hits={int(hits['on_valid_particle'].sum()) if 'on_valid_particle' in hits else 'n/a'}, "
      f"particles passing cuts={len(parts)}")
inputs, targets = ds[idx]
cf = inputs["hit_charge_frac"]
print(f"  model input hit_charge_frac: dtype={cf.dtype}, max={cf.float().max().item():.6g}, non-finite={int((~torch.isfinite(cf.float())).sum())}")
print(f"  targets: hits={inputs['hit_valid'].shape[-1]}, valid hits (hit_on_valid_particle)="
      f"{int(targets['hit_on_valid_particle'].sum()) if 'hit_on_valid_particle' in targets else 'n/a'}, "
      f"hits on a valid particle via particle_hit_valid={int(targets['particle_hit_valid'].any(-2).sum())}, valid particles={int(targets['particle_valid'].sum())}")
