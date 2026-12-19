"""results/<run>.json for one sfc run (SPEC.md): settings, GPU type / node / jobs, val loss per epoch, drop, s/epoch,
epoch-10 eval (cmp eval_extra.json: eff_dm, fake_dm, dup, eff_lhc, eff_perfect, pT / eta tables, val/p0.5_eff).
    python run_json.py sfcE2_s42
Drop (as tune S_SUMMARY): val loss falls by > 1.0 within 2 epochs, windows starting at epoch >= 1 and landing < 3.5.
"""
import csv, glob, json, os, re, statistics, sys
import yaml

run = sys.argv[1]
rid, seed = run[3:].split("_s")
S = "/ourdisk/hpc/ouhep/tanay/dont_archive/sfc"; D = f"{S}/{run}"
OUT = os.path.expanduser(f"~/research-log/sfc/results/{run}.json")


def drop(v):
    for k in range(2, len(v)):
        for j in (k - 1, k - 2):
            if j >= 1 and v[j] - v[k] > 1.0 and v[k] < 3.5:
                return k, round(v[j] - v[k], 4)
    return None


segs = [d for d in ("diag", "diag_r1", "diag_r2") if os.path.exists(f"{D}/{d}/epochs.csv")]
val, p05, spe = {}, {}, []
for s in segs:
    for r in csv.DictReader(open(f"{D}/{s}/epochs.csv")):
        val[int(r["epoch"])] = float(r["val/loss"]); p05[int(r["epoch"])] = float(r.get("val/p0.5_eff") or "nan")
    by = {}
    for r in csv.DictReader(open(f"{D}/{s}/steps.csv")):
        by.setdefault(int(r["epoch"]), []).append(float(r["t_s"]))
    spe += [max(t) - min(t) for e, t in by.items() if len(t) > 1000]
vl = [val[e] for e in sorted(val)]
c = yaml.safe_load(open(os.path.expanduser(f"~/research-log/sfc/configs/{run}.yaml")))
enc = c["model"]["model"]["init_args"]["encoder"]["init_args"]
jobs = [l.split() for l in open(f"{D}/JOBS")] if os.path.exists(f"{D}/JOBS") else []
gpus = sorted({m.group(1) for l in open(f"{D}/JOBS") for m in [re.search(r"gpu '([^']*)'", l)] if m and m.group(1)}) if jobs else []
walls = {os.path.basename(f)[5:]: open(f).read().strip() for f in glob.glob(f"{D}/WALL_*")}
dr = drop(vl)
R = {"run": run, "id": rid, "seed": int(seed), "sort": c["model"]["model"]["init_args"]["input_sort_field"],
     "encoder": c["model"]["model"]["init_args"]["encoder"]["class_path"].split(".")[-1],
     "window": enc.get("window_size", enc.get("wrap")), "window_wrap": enc.get("window_wrap"),
     "lrs_config": c["model"]["lrs_config"], "gpu_types": gpus, "jobs": [" ".join(j) for j in jobs], "walls": walls,
     "val_loss_per_epoch": vl, "val_p0.5_eff_per_epoch": [p05[e] for e in sorted(p05)],
     "drop": bool(dr), "drop_epoch": dr[0] if dr else None, "drop_size": dr[1] if dr else None,
     "s_per_train_epoch_median": statistics.median(spe) if spe else None,
     "hangs": sum(os.path.exists(f"{D}/{s}/WATCHDOG_KILLED") for s in segs), "resumes": len(segs) - 1}
R["eval_epoch"] = int(open(f"{D}/EVAL_EPOCH").read()) if os.path.exists(f"{D}/EVAL_EPOCH") else (9 if os.path.exists(f"{D}/eval_extra.json") else None)
R["matched_evals"] = {}  # eval_extra_ep<N>.json (N = 1-based epoch) incl. matched-epoch evals (SFC_EVAL_EPOCH)
for f in sorted(glob.glob(f"{D}/eval_extra_ep*.json")):
    e = json.load(open(f)); n = int(re.search(r"_ep(\d+)\.json", f).group(1))
    R["matched_evals"][n] = {k: e.get(k) for k in ("eff_dm", "fake_dm", "eff_lhc", "dup", "pt_table", "eta_table", "val_p0.5_eff")}
if os.path.exists(f"{D}/eval_extra.json"):
    e = json.load(open(f"{D}/eval_extra.json"))
    R["ep10_eval"] = {k: e.get(k) for k in ("eff_dm", "fake_dm", "eff_lhc", "fake_lhc", "eff_perfect", "dup", "eff_dm_boot95",
                                             "pt_table", "eta_table", "val_p0.5_eff", "val_p0.5_pur", "reconstructable_particles", "ckpt")}
json.dump(R, open(OUT, "w"), indent=1, default=str)
print(f"{run}: val {['%.3f' % x for x in vl]} drop {dr} s/epoch {R['s_per_train_epoch_median']} gpu {gpus} eval {'yes' if 'ep10_eval' in R else 'no'} -> {OUT}")
