"""Per-run override YAML for the sfc experiments (SPEC.md). Merged after the base cmp config with a second --config.

    python make_cfg.py <E0..E4|M0|M1> <base_config.yaml>  > override.yaml

Recipe (identical for all runs; tune S2, the cell with the most reliable val-loss drop in phase 1):
  Lion, OneCycle initial 4e-7 -> max 2e-4 -> end 4e-5 (cmp x4), pct_start 0.02, weight_decay 1e-5, OneCycle length =
  30 epochs (max_epochs 30 as cmp), stop_after_epochs 10. trainer.devices 1 (1416 steps/epoch, schedule 42,480 steps).
Per-run keys: input_sort_field, encoder window (E: window_size + window_wrap; M: wrap), data.inputs.hit (+ sfc fields).
"""
import sys

import yaml

BAND = ["sfc_band0p5", "sfc_band0p5_sh"]
RUNS = {  # id: (arch, sort field(s), window / wrap, window_wrap)
    "E0": ("A", "phi", 512, True),
    "E1": ("A", "phi", 64, True),
    "E2": ("A", BAND, 64, False),
    "E3": ("A", BAND, 32, False),
    "E4": ("A", "sfc_hilbert7", 64, False),
    "M0": ("B", "phi", 256, None),
    "M1": ("B", BAND, 0, None),
}
LRS = {"initial": 4.0e-07, "max": 2.0e-04, "end": 4.0e-05, "pct_start": 0.02, "weight_decay": 1.0e-05, "stop_after_epochs": 10}


def override(rid, base):
    arch, sort, win, wwrap = RUNS[rid]
    b = yaml.safe_load(open(base))
    hit = list(b["data"]["inputs"]["hit"])
    sorts = [sort] if isinstance(sort, str) else list(sort)
    hit += [f for f in sorts if f.startswith("sfc_") and f not in hit]
    enc = {"window_size": win, "window_wrap": wwrap} if arch == "A" else {"wrap": win}
    lrs = dict(b["model"]["lrs_config"]); lrs.update(LRS)
    return {
        "trainer": {"devices": 1},
        "model": {"lrs_config": lrs, "model": {"init_args": {"input_sort_field": sort, "encoder": {"init_args": enc}}}},
        "data": {"inputs": {"hit": hit}},
    }


if __name__ == "__main__":
    rid, base = sys.argv[1], sys.argv[2]
    print(f"# sfc run {rid}: overrides on {base} (make_cfg.py)")
    print(yaml.safe_dump(override(rid, base), sort_keys=False))
