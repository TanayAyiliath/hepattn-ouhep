"""Config gate for the comparable runs (SPEC.md). Exit non-zero on any failure.

  python gate.py MERGED_1.yaml [MERGED_2.yaml ...]

Each file is a fully merged config (run_tracking.py fit ... --print_config). The gate
 (1) checks every file against the SPEC's fixed settings (absolute checks), and
 (2) diffs every pair, allowing only: the encoder block, input_sort_field, run name, seed,
     and the per-run output paths (default_root_dir, Comet offline_directory, which are named after the run).
"""
import itertools
import sys

import yaml

F3 = "/ourdisk/hpc/ouhep/tanay/dont_archive/F3/epoch=050-val_loss=0.10989"
DATA = "/ourdisk/hpc/ouhep/tanay/dont_archive/data_all"
CMP = "/ourdisk/hpc/ouhep/tanay/dont_archive/cmp"
ALLOW = (
    "model.model.init_args.encoder",  # encoder block (wrap is inside it)
    "model.model.init_args.input_sort_field",
    "name",
    "seed_everything",
    "trainer.default_root_dir",  # <CMP>/<run>
    "trainer.logger.init_args.offline_directory",  # <CMP>/<run>
)


def flat(d, p=""):
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out.update(flat(v, f"{p}.{k}" if p else str(k)))
        return out
    if isinstance(d, list) and d and all(isinstance(x, dict) and "class_path" in x for x in d):
        out = {}
        for x in d:  # key callbacks / modules by class_path so order-only changes are visible as such
            out.update(flat(x, f"{p}[{x['class_path']}]"))
        out[p + ".__order__"] = [x["class_path"] for x in d]
        return out
    return {p: d}


def get(f, k):
    return f.get(k, "<absent>")


def absolute(path, c):
    f = flat(c)
    bad = []
    want = {
        "trainer.devices": 1 if str(c.get("name", "")).startswith("cmpR0") else 2,  # R0 = 1-GPU reference (A config)
        "trainer.num_nodes": 1,
        "trainer.max_epochs": 30,
        "trainer.precision": "bf16-mixed",
        "trainer.accumulate_grad_batches": 1,
        "trainer.gradient_clip_val": 0.1,
        "data.input_dtype": "float32",
        "data.feature_clip.charge_frac": 1.0,
        "data.num_workers": 0,
        "data.num_train": -1,
        "data.num_val": -1,
        "data.num_test": -1,
        "data.train_dir": f"{DATA}/train/",
        "data.val_dir": f"{DATA}/val/",
        "data.hit_eval_train": f"{F3}_train_eval.h5",
        "data.hit_eval_val": f"{F3}_val_eval.h5",
        "data.hit_eval_test": f"{F3}_val_eval.h5",
        "data.hit_filter_threshold": 0.1,
        "data.particle_min_pt": 0.6,
        "data.particle_max_abs_eta": 2.5,
        "model.model.init_args.matcher.init_args.adaptive_solver": False,
        "model.model.init_args.matcher.init_args.parallel_solver": False,
        "model.model.init_args.matcher.init_args.n_jobs": 1,
        "model.lrs_config.initial": 1.0e-07,
        "model.lrs_config.max": 5.0e-05,
        "model.lrs_config.end": 1.0e-05,
        "model.lrs_config.pct_start": 0.02,
        "model.optimizer": "Lion",
    }
    for k, v in want.items():
        got = get(f, k)
        if k == "trainer.devices" and str(got) == str(v):  # CLI override --trainer.devices=1 is stored as the string '1'
            continue
        if got != v:
            bad.append(f"{k} = {got!r}, want {v!r}")
    ck = "trainer.callbacks[hepattn.callbacks.Checkpoint].init_args."
    for k, v in {"save_top_k": 3, "save_last": True, "monitor": "val/loss", "mode": "min"}.items():
        if get(f, ck + k) != v:
            bad.append(f"Checkpoint {k} = {get(f, ck + k)!r}, want {v!r}")
    es = "trainer.callbacks[lightning.pytorch.callbacks.EarlyStopping].init_args."
    if get(f, es + "check_finite") is not True:
        bad.append("EarlyStopping check_finite (NaN guard) missing")
    for k in ("trainer.default_root_dir", "trainer.logger.init_args.offline_directory"):
        if not str(get(f, k)).startswith(CMP + "/"):
            bad.append(f"{k} = {get(f, k)!r} not under {CMP}/<run>")
    enc = c["model"]["model"]["init_args"]["encoder"]
    sortf = c["model"]["model"]["init_args"].get("input_sort_field")
    kind = None
    if enc["class_path"] == "hepattn.models.Encoder":
        e = enc["init_args"]
        kind = "A" if (e.get("window_size") == 512 and e.get("window_wrap") is True and sortf == "phi") else None
    elif enc["class_path"] == "hepattn.models.mamba_encoder.MambaEncoder":
        e = enc["init_args"]
        core = e.get("bidir_mode") == "split" and e.get("d_state") == 64 and e.get("headdim") == 64 and e.get("use_mem_eff_path") is False
        if core and e.get("wrap") == 256 and sortf == "phi":
            kind = "B"
        elif core and e.get("wrap") == 0 and sortf == "eta":
            kind = "C"
    if kind is None:
        bad.append(f"encoder/sort is none of A/B/C: {enc['class_path']} {enc['init_args']} sort={sortf}")
    print(f"[{path}] model={kind} name={c.get('name')} seed={c.get('seed_everything')} -> {'PASS' if not bad else 'FAIL'}")
    for b in bad:
        print("   ", b)
    return not bad


def pair(p1, c1, p2, c2):
    f1, f2 = flat(c1), flat(c2)
    diffs = [k for k in sorted(set(f1) | set(f2)) if get(f1, k) != get(f2, k)]
    allow = ALLOW + (("trainer.devices",) if any(str(c.get("name", "")).startswith("cmpR0") for c in (c1, c2)) else ())
    bad = [k for k in diffs if not any(k == a or k.startswith(a + ".") or k.startswith(a + "[") for a in allow)]
    print(f"[{p1} vs {p2}] {len(diffs)} differences, {len(bad)} disallowed -> {'PASS' if not bad else 'FAIL'}")
    for k in diffs:
        tag = "DISALLOWED" if k in bad else "allowed"
        print(f"    {tag:10s} {k}: {get(f1, k)!r} | {get(f2, k)!r}")
    return not bad


cfgs = [(p, yaml.safe_load(open(p))) for p in sys.argv[1:]]
ok = all([absolute(p, c) for p, c in cfgs])
for (p1, c1), (p2, c2) in itertools.combinations(cfgs, 2):
    ok &= pair(p1, c1, p2, c2)
print("GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
