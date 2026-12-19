"""sfc config diff gate (SPEC.md). Exit non-zero on any failure.

    python gate.py RID RUN_MERGED.yaml CMP_REF_MERGED.yaml [BASELINE_MERGED.yaml]

1. vs the matching cmp run (cmpA_s<seed> for E*, cmpB_s<seed> for M*; their merged_fit.yaml): may differ only in
   - the sfc recipe (same for every sfc run): trainer.devices 1, model.lrs_config.{initial,max,end} = cmp x4,
     stop_after_epochs 10 (pct_start, weight_decay unchanged);
   - order / window: input_sort_field, encoder window_size / window_wrap (E) or wrap (M), data.inputs.hit (only sfc_*
     fields appended to cmp's list);
   - run name, output paths, logging callbacks (tunediag.LossCSV appended).
   seed_everything must equal the cmp run's (same seed number).
2. vs the arch baseline at the same seed (E0 for E1-E4, M0 for M1), if given: only order / window / name / paths.
"""
import sys

import yaml

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from make_cfg import RUNS  # noqa: E402

SFC = "/ourdisk/hpc/ouhep/tanay/dont_archive/sfc"
LR = "model.lrs_config."
ENC = "model.model.init_args.encoder.init_args."
SORT = "model.model.init_args.input_sort_field"
HIT = "data.inputs.hit"
PATHS = ("name", "trainer.default_root_dir", "trainer.logger.init_args.offline_directory", "trainer.callbacks[tunediag.LossCSV]")
ORDER_WINDOW = (SORT, ENC + "window_size", ENC + "window_wrap", ENC + "wrap", HIT)


def flat(d, p=""):
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out.update(flat(v, f"{p}.{k}" if p else str(k)))
        return out
    if isinstance(d, list) and d and all(isinstance(x, dict) and "class_path" in x for x in d):
        out = {}
        for x in d:
            out.update(flat(x, f"{p}[{x['class_path']}]"))
        out[p + ".__order__"] = [x["class_path"] for x in d]
        return out
    return {p: d}


def allowed_key(k, allow):
    return any(k == a or k.startswith(a + ".") or k.startswith(a + "[") for a in allow)


def main():
    rid, run_p, ref_p = sys.argv[1:4]
    base_p = sys.argv[4] if len(sys.argv) > 4 else None
    arch, sort, win, wwrap = RUNS[rid]
    fr, fc = flat(yaml.safe_load(open(run_p))), flat(yaml.safe_load(open(ref_p)))
    g = lambda f, k: f.get(k, "<absent>")  # noqa: E731
    bad, lines = [], []
    sorts = [sort] if isinstance(sort, str) else list(sort)
    want = {
        "trainer.devices": 1, LR + "initial": fc[LR + "initial"] * 4, LR + "max": fc[LR + "max"] * 4, LR + "end": fc[LR + "end"] * 4,
        LR + "pct_start": fc[LR + "pct_start"], LR + "weight_decay": fc[LR + "weight_decay"], LR + "stop_after_epochs": 10,
        "trainer.max_epochs": 30, "model.optimizer": "Lion", SORT: sort,
        HIT: list(fc[HIT]) + [f for f in sorts if f.startswith("sfc_") and f not in fc[HIT]],
    }
    if arch == "A":
        want.update({ENC + "window_size": win, ENC + "window_wrap": wwrap, "model.model.init_args.encoder.class_path": "hepattn.models.Encoder"})
    else:
        want.update({ENC + "wrap": win, "model.model.init_args.encoder.class_path": "hepattn.models.mamba_encoder.MambaEncoder"})
    for k, v in want.items():
        rv = g(fr, k)
        ok = (abs(float(rv) - v) <= 1e-9 * abs(v)) if isinstance(v, float) and isinstance(rv, (int, float)) else (rv == v or str(rv) == str(v))
        lines.append(f"    {'ok ' if ok else 'BAD'} {k}: run {rv!r} want {v!r} (cmp {g(fc, k)!r})")
        bad += [] if ok else [k]
    allow1 = PATHS + ORDER_WINDOW + ("trainer.devices", LR + "initial", LR + "max", LR + "end", LR + "stop_after_epochs", "trainer.callbacks.__order__")
    diffs = [k for k in sorted(set(fr) | set(fc)) if g(fr, k) != g(fc, k) and str(g(fr, k)) != str(g(fc, k))]
    for k in diffs:
        ok = allowed_key(k, allow1) and k != "seed_everything"
        lines.append(f"    {'allowed   ' if ok else 'DISALLOWED'} {k}: run {g(fr, k)!r} | cmp {g(fc, k)!r}")
        bad += [] if ok else [k]
    o_r, o_c = fr.get("trainer.callbacks.__order__", []), fc.get("trainer.callbacks.__order__", [])
    if o_r[: len(o_c)] != o_c or any(c != "tunediag.LossCSV" for c in o_r[len(o_c):]):
        bad.append("callbacks order"); lines.append(f"    DISALLOWED callbacks order {o_r} vs cmp {o_c}")
    for k in ("trainer.default_root_dir", "trainer.logger.init_args.offline_directory"):
        if not str(g(fr, k)).startswith(SFC + "/"):
            bad.append(k); lines.append(f"    BAD {k} = {g(fr, k)!r} not under {SFC}/<run>")
    if g(fr, LR + "total_steps") != "<absent>":
        bad.append("total_steps"); lines.append("    BAD lrs_config.total_steps in a fit config (pre-flight only)")
    print(f"[gate 1: {rid} vs cmp] {run_p} vs {ref_p}: {len(diffs)} differences")
    print("\n".join(lines))
    if base_p:
        fb = flat(yaml.safe_load(open(base_p)))
        d2 = [k for k in sorted(set(fr) | set(fb)) if g(fr, k) != g(fb, k) and str(g(fr, k)) != str(g(fb, k))]
        print(f"[gate 2: {rid} vs arch baseline] {base_p}: {len(d2)} differences")
        for k in d2:
            ok = allowed_key(k, PATHS + ORDER_WINDOW)
            print(f"    {'allowed   ' if ok else 'DISALLOWED'} {k}: run {g(fr, k)!r} | baseline {g(fb, k)!r}")
            bad += [] if ok else [f"baseline:{k}"]
    print("GATE", "PASS" if not bad else f"FAIL {bad}")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
