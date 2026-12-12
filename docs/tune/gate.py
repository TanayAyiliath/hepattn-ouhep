"""Track S config diff gate (tune SPEC.md, practice 4). Exit non-zero on any failure.

    python gate.py CELL MERGED_RUN.yaml CMPB_MERGED_FIT.yaml

MERGED_RUN.yaml: the run's resolved config (run_tracking.py fit ... --print_config, same args as the fit).
CMPB_MERGED_FIT.yaml: /ourdisk/.../cmp/cmpB_s<seed>/merged_fit.yaml (what cmpB_s<seed> actually ran).
Only these may differ from cmpB: run name, seed (must equal cmpB's, i.e. same seed number), output paths, logging
callbacks, lrs_config.stop_after_epochs (must be 10), and the cell's own keys with exactly the intended values:
  S1 LR x2, S2 LR x4, S3 unmask_all_false true, S4 LR x2 + unmask true, S5 pct_start halved.
"""
import sys

import yaml

TUNE = "/ourdisk/hpc/ouhep/tanay/dont_archive/tune"
LR = "model.lrs_config."
UNMASK = "model.model.init_args.decoder.init_args.unmask_all_false"
CELLS = {  # cell -> (LR multiplier, unmask_all_false, pct_start factor)
    "S1": (2, False, 1.0),
    "S2": (4, False, 1.0),
    "S3": (1, True, 1.0),
    "S4": (2, True, 1.0),
    "S5": (1, False, 0.5),
    "S6": (8, False, 1.0),  # T 2026-12-11
    "T1": (4, False, 1.0),  # round 2 (T 2026-12-12): S2 peak, initial = end = peak / 5
    "T2": (4, False, 1.0),  # round 2: S2 initial/peak, linear warm-up + hold + ReduceLROnPlateau
    "T6": (8, False, 10.0),  # round 2: S6 with pct_start 0.2 (cmpB 0.02 x 10)
    "A1": (1, False, 1.0),  # round 2 AdamW cells: LR keys set explicitly below
    "A2": (1, False, 1.0),
    "A3": (1, False, 1.0),
}
ADAMW_PEAK = {"A1": 6e-4, "A2": 1.5e-3, "A3": 3e-3}
ALLOW_ANY = (
    "name",
    "trainer.default_root_dir",
    "trainer.logger.init_args.offline_directory",
    "trainer.callbacks[tunediag.LossCSV]",  # logging (losses.csv every 50 steps)
    "trainer.callbacks.__order__",  # only checked below: cmpB's list + logging callbacks appended
)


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


cell, run_p, ref_p = sys.argv[1:4]
mult, unmask, pfac = CELLS[cell]
run, ref = yaml.safe_load(open(run_p)), yaml.safe_load(open(ref_p))
fr, fb = flat(run), flat(ref)
g = lambda f, k: f.get(k, "<absent>")  # noqa: E731
want = {
    LR + "initial": fb[LR + "initial"] * mult,
    LR + "max": fb[LR + "max"] * mult,
    LR + "end": fb[LR + "end"] * mult,
    LR + "pct_start": fb[LR + "pct_start"] * pfac,
    LR + "stop_after_epochs": 10,
    UNMASK: unmask,
}
if cell == "T1":
    want[LR + "initial"] = want[LR + "end"] = fb[LR + "max"] * mult / 5
if cell == "T2":
    want.update({LR + "schedule": "warmup_plateau", LR + "plateau_factor": 0.5, LR + "plateau_patience": 2, LR + "plateau_min_lr": 1e-6})
if cell in ADAMW_PEAK:
    pk = ADAMW_PEAK[cell]
    want.update({LR + "initial": pk / 25, LR + "max": pk, LR + "end": pk / 25 / 1e4, LR + "pct_start": 0.1, LR + "weight_decay": 0.05,
                 LR + "wd_exclude": True, LR + "betas": [0.9, 0.95], LR + "cycle_momentum": False, "model.optimizer": "AdamW"})
bad, lines = [], []
for k, v in want.items():
    ok = abs(float(g(fr, k)) - v) <= 1e-12 * abs(v) if isinstance(v, float) and not isinstance(g(fr, k), str) else g(fr, k) == v
    lines.append(f"    {'ok ' if ok else 'BAD'} {k}: run {g(fr, k)!r} want {v!r} (cmpB {g(fb, k)!r})")
    if not ok:
        bad.append(k)
diffs = [k for k in sorted(set(fr) | set(fb)) if g(fr, k) != g(fb, k)]
for k in diffs:
    if k in want:
        continue
    allowed = any(k == a or k.startswith(a + ".") or k.startswith(a + "[") for a in ALLOW_ANY)
    if k == "seed_everything":
        allowed = False  # the run must use cmpB's seed: same seed number -> identical values
    lines.append(f"    {'allowed   ' if allowed else 'DISALLOWED'} {k}: run {g(fr, k)!r} | cmpB {g(fb, k)!r}")
    if not allowed:
        bad.append(k)
# callback order: cmpB's callbacks unchanged and in the same order, only logging callbacks appended
o_r, o_b = fr.get("trainer.callbacks.__order__", []), fb.get("trainer.callbacks.__order__", [])
if o_r[: len(o_b)] != o_b or any(c not in ("tunediag.LossCSV",) for c in o_r[len(o_b):]):
    bad.append("trainer.callbacks order"); lines.append(f"    DISALLOWED callbacks order: {o_r} vs cmpB {o_b}")
for k in ("trainer.default_root_dir", "trainer.logger.init_args.offline_directory"):
    if not str(g(fr, k)).startswith(TUNE + "/"):
        bad.append(k); lines.append(f"    BAD {k} = {g(fr, k)!r} not under {TUNE}/<run>")
if g(fr, LR + "total_steps") != "<absent>":
    bad.append("total_steps"); lines.append("    BAD lrs_config.total_steps set in a fit config (pre-flight only)")
print(f"[gate {cell}] {run_p} vs {ref_p}: {len(diffs)} differences")
print("\n".join(lines))
print("GATE", "PASS" if not bad else f"FAIL {bad}")
sys.exit(0 if not bad else 1)
