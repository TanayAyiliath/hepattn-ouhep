"""Rebuild the per-run and per-model sections of RESULTS.md from results/*.json (between the section headings)."""
import glob, json, os, re
import numpy as np
D = os.path.expanduser("~/research-log/cmp")
R = {json.load(open(f))["run"]: json.load(open(f)) for f in glob.glob(f"{D}/results/cmp*_s*.json")}
order = [f"cmp{m}_s{s}" for m in "ABC" for s in ("42", "2", "3")]
def hms(s): return f"{int(s//3600)}:{int(s%3600//60):02d}"
def crossed(r):  # the sharp drop: val/loss below 2.0 at the end (pre-drop runs plateau at 2.6-3.6, crossed runs 1.27)
    return "yes" if r["best_val_loss"] < 2.0 else "no"
rows = ["| run | model | seed | best ep | best val loss | crossed | eff_dm [95% CI] | fake_dm | eff_lhc | fake_lhc | eff_perfect | dup | s/epoch (train) | fit wall | hangs/resumes | partition/node |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for run in order:
    if run not in R:
        rows.append(f"| {run} | {run[3]} | {run[6:]} | _pending_ | | | | | | | | | | | | |"); continue
    r = R[run]; j = r.get("jobs", {})
    pn = ", ".join(f"{k} {v.get('partition')}/{v.get('node')}" for k, v in j.items())
    ci = r["eff_dm_boot95"]
    rows.append(f"| {run} | {run[3]} | {run[6:]} | {r['best_epoch']} | {r['best_val_loss']:.4f} | {crossed(r)} | {r['eff_dm']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] | {r['fake_dm']:.4f} | {r['eff_lhc']:.4f} | {r['fake_lhc']:.4f} | {r['eff_perfect']:.4f} | {r['dup']:.4f} | {r['s_per_epoch_train_median']:.0f} | {hms(r['wall_s_total_fit'])} | {r['hangs']}/{r['resumes']} | {pn} |")
per = ["| model | n | eff_dm | fake_dm | eff_lhc | fake_lhc | eff_perfect | dup | best val loss | runs crossed |", "|---|---|---|---|---|---|---|---|---|---|"]
for m in "ABC":
    rs = [R[x] for x in order if x.startswith(f"cmp{m}_") and x in R]
    if not rs: continue
    def ms(k):
        v = np.array([r[k] for r in rs]); return f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" if len(v) > 1 else f"{v[0]:.4f} (n=1)"
    per.append(f"| {m} | {len(rs)} | " + " | ".join(ms(k) for k in ["eff_dm", "fake_dm", "eff_lhc", "fake_lhc", "eff_perfect", "dup", "best_val_loss"]) + f" | {sum(crossed(r) == 'yes' for r in rs)}/{len(rs)} |")
p = f"{D}/RESULTS.md"; s = open(p).read()
a = s.index("## Per-run table"); b = s.index("**Step budget"); c = s.index("## Per-model mean"); d = min(s.index(m) for m in ("## Loss drop", "## Reference rows") if m in s)  # never overwrite hand-written sections
new_runs = "## Per-run table (A/B/C x seeds 42, 2, 3)\n_Generated from results/<run>.json by build_results_tables.py. 95% CI = per-event bootstrap on eff_dm. \"crossed\" = the run made the sharp loss drop (final val loss < 2.0; see below)._\n\n" + "\n".join(rows) + "\n\n"
new_per = "## Per-model mean ± std over seeds\n_Sample std (ddof 1). B and C are bimodal (1 of 3 seeds dropped in each), so their mean ± std describes neither group; read the per-run rows and the by-mode tables in Loss drop._\n\n" + "\n".join(per) + "\n\n"
s = s[:a] + new_runs + s[b:c] + new_per + s[d:]
open(p, "w").write(s); print("\n".join(rows)); print(); print("\n".join(per))
