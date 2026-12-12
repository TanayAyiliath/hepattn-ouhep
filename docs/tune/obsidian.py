"""Obsidian notes for T's vault (standing rule 2026-12-12): one per run, one per cell summary, plus F4 / data prep /
phase-1 report. Regenerated from results/*.json, resolved configs and logs; then obsidian.tgz is rebuilt.
    python obsidian.py            # all notes
"""
import glob, json, os, re, tarfile, datetime
from pathlib import Path
import yaml

R = Path.home() / "research-log/tune"; O = R / "obsidian"; O.mkdir(exist_ok=True)
TUNE = Path("/ourdisk/hpc/ouhep/tanay/dont_archive/tune")
CELLDESC = {"S1": "LR x2", "S2": "LR x4", "S3": "unmask_all_false true", "S4": "LR x2 + unmask true", "S5": "pct_start halved",
            "S6": "LR x8", "T1": "S2 peak, start = final = peak/5", "T2": "S2 peak, linear warm-up 2% + hold + ReduceLROnPlateau"}
SUMMARY_PATH = R / "S_SUMMARY.md"


def fm(tags, date, runs, status, stage="tracking", extra=None):
    d = {"tags": tags, "date": date, "runs": runs, "branch": "mamba-tune", "status": status}
    d.update(extra or {})
    return "---\n" + yaml.safe_dump(d, sort_keys=False) + "---\n"


def cfg_block(path):
    if not path or not Path(path).exists():
        return "\n> [!note]- Resolved config\n> (not available)\n"
    txt = Path(path).read_text()
    body = "\n".join("> " + x for x in ("```yaml\n" + txt.rstrip("\n") + "\n```").split("\n"))
    return f"\n## Resolved config\n`{path}`\n\n> [!example]- Full resolved config (click to expand)\n{body}\n"


def g(c, path, default="-"):
    d = c
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def first_date(run):
    j = TUNE / run / "JOBS"
    if j.exists():
        for l in j.read_text().splitlines():
            if " pffit " in l or " fit " in l or " pf " in l:
                return l[:10]
        return j.read_text()[:10]
    return datetime.date.today().isoformat()


def drop_info(run):
    if not SUMMARY_PATH.exists():
        return "-"
    for l in SUMMARY_PATH.read_text().splitlines():
        cells = [x.strip() for x in l.strip("|").split("|")]
        if len(cells) > 3 and cells[0].startswith(run[4:6]) and cells[1] == run.split("_s")[1]:
            return f"{cells[2]} ({cells[3]})"
    return "-"


def run_note(js):
    run, cell, seed = js["run"], js["cell"], js["seed"]
    cfgp = R / "configs" / f"{run}.yaml"
    if not cfgp.exists():
        cfgp = TUNE / run / "merged_fit.yaml"
    c = yaml.safe_load(open(cfgp)) if cfgp.exists() else {}
    l = g(c, "model.lrs_config", {})
    dec = g(c, "model.model.init_args.decoder.init_args", {})
    qi = [m for m in g(c, "model.model.init_args.encoder_tasks.init_args.modules", []) if m.get("init_args", {}).get("name") == "query_init"]
    enc = g(c, "model.model.init_args.encoder.init_args", {})
    jobs = js.get("jobs", {})
    nodes = sorted({x["node"] for v in jobs.values() for x in v if x.get("node")})
    ev = js.get("ep10_eval") or {}
    date = first_date(run)
    sched = l.get("schedule", "onecycle")
    status = "done" if ev else "running"
    tags = ["ouhep", "type/run", f"exp/tune-{cell}", "stage/tracking", "model/mamba2-split", "branch/mamba-tune",
            f"gpu/{g(c, 'trainer.devices', 2)}", "order/phi", f"run/{run}"]
    vl = js.get("val_loss_per_epoch", [])
    one = (f"{run}: {CELLDESC.get(cell, cell)} (seed {seed}), 10 of 30 OneCycle epochs on the cmpB setup; "
           f"val loss {vl[0]:.2f} -> {vl[-1]:.2f}, drop {drop_info(run)}; eff_dm {ev.get('eff_dm', float('nan')):.3f}.") if vl else f"{run}: {CELLDESC.get(cell, cell)}"
    S = [fm(tags, date, [run], status), f"# {run}\n", one + "\n",
         "## Settings\n", "| key | value |", "|---|---|",
         f"| LR start / peak / final | {l.get('initial')} / {l.get('max')} / {l.get('end')} |",
         f"| schedule | {sched}, pct_start {l.get('pct_start')}, " + ("30-epoch OneCycle, stopped after 10" if sched == "onecycle" else
             f"warm-up then hold, ReduceLROnPlateau factor {l.get('plateau_factor')} patience {l.get('plateau_patience')} min {l.get('plateau_min_lr')}; stopped after 10") + " |",
         f"| optimizer | {g(c, 'model.optimizer')}, wd {l.get('weight_decay')} |",
         f"| grad clip | {g(c, 'trainer.gradient_clip_val')} ({g(c, 'trainer.gradient_clip_algorithm') or 'norm'}) |",
         f"| N_max (num_queries) | {dec.get('num_queries')} |",
         f"| first-hit threshold | {qi[0]['init_args'].get('threshold') if qi else '-'} |",
         f"| unmask_all_false | {dec.get('unmask_all_false')} |",
         f"| encoder | {g(c, 'model.model.init_args.encoder.class_path').split('.')[-1]} {enc.get('num_layers')} layers, {enc.get('bidir_mode')}, wrap {enc.get('wrap')} / {dec.get('num_decoder_layers')} dec |",
         f"| cuts | pT > {g(c, 'data.particle_min_pt')}, abs(eta) < {g(c, 'data.particle_max_abs_eta')}, >= {g(c, 'data.particle_min_num_hits')} hits, max {g(c, 'data.event_max_num_particles')} particles |",
         f"| filter | {Path(str(g(c, 'data.hit_eval_train'))).name} thr {g(c, 'data.hit_filter_threshold')} |",
         f"| data | train {g(c, 'data.train_dir')} / val {g(c, 'data.val_dir')} (1416 / 354) |",
         f"| seed | {seed} |", f"| epochs | 10 (of 30) |", f"| precision / GPUs | {g(c, 'trainer.precision')} / {g(c, 'trainer.devices')} |",
         f"| node(s) | {', '.join(nodes)} |", f"| commit | {', '.join(x[:8] for x in js.get('commits', []))} |",
         f"| wall (s) | {js.get('wall_s')} ; median s/train-epoch {js.get('s_per_train_epoch_median')} |", "",
         "## Results\n", "| epoch | " + " | ".join(str(i) for i in range(len(vl))) + " |", "|---|" + "---|" * len(vl),
         "| val loss | " + " | ".join(f"{x:.3g}" for x in vl) + " |",
         "| cmpB same seed | " + " | ".join(f"{x:.3g}" for x in js.get("cmpB_val_loss_ep0_9", [])) + " |", "",
         f"- Drop (> 1.0 within 2 epochs): **{drop_info(run)}**",
         f"- Epoch-10 eval (old metric, 354 val): eff_dm **{ev.get('eff_dm', float('nan')):.4f}**, fake_dm {ev.get('fake_dm', float('nan')):.4f}, dup {ev.get('dup', float('nan')):.4f}, "
         f"eff_perfect {ev.get('eff_perfect', float('nan')):.4f}", ""]
    unusual = []
    if js.get("hangs"):
        unusual.append(f"{js['hangs']} watchdog kill(s), {js.get('resumes')} resume(s) (HANGS.md); restore checks PASS")
    if vl and max(vl) > 3 * vl[0]:
        unusual.append(f"val loss spikes (max {max(vl):.3g}) while train loss stayed normal")
    if cell.startswith("S"):
        unusual.append("phase-1 run: predates the saved-config rule; config shown is the run's merged_fit.yaml")
    S += ["## Unusual\n"] + ([f"- {u}" for u in unusual] or ["- nothing"]) + [""]
    S.append(cfg_block(cfgp))
    (O / f"{date}_{run}.md").write_text("\n".join(S))


def cell_note(cell, rows):
    date = max(first_date(r["run"]) for r in rows)
    ev = [r.get("ep10_eval") or {} for r in rows]
    m = lambda k: sum(e.get(k, 0) for e in ev) / max(1, len([e for e in ev if e]))
    tags = ["ouhep", "type/summary", f"exp/tune-{cell}", "stage/tracking", "model/mamba2-split", "branch/mamba-tune", "gpu/2", "order/phi"]
    S = [fm(tags, date, [r["run"] for r in rows], "done" if all(ev) else "running"), f"# Track S cell {cell}: {CELLDESC.get(cell)}\n",
         f"{cell}: {CELLDESC.get(cell)}, 3 seeds. Mean eff_dm {m('eff_dm'):.3f}, fake_dm {m('fake_dm'):.3f}, dup {m('dup'):.4f}.\n",
         "| run | drop | val loss ep 4 | ep 9 | eff_dm | fake_dm | dup |", "|---|---|---|---|---|---|---|"]
    for r, e in zip(rows, ev):
        vl = r.get("val_loss_per_epoch", [])
        S.append(f"| [[{first_date(r['run'])}_{r['run']}]] | {drop_info(r['run'])} | {vl[4] if len(vl) > 4 else float('nan'):.3g} | {vl[-1] if vl else float('nan'):.3g} | "
                 f"{e.get('eff_dm', float('nan')):.4f} | {e.get('fake_dm', float('nan')):.4f} | {e.get('dup', float('nan')):.4f} |")
    S.append("\nSee S_SUMMARY.md (round 1) / S_SUMMARY2.md (round 2) for the full table and the recommendation.\n")
    (O / f"{date}_tune-{cell}-summary.md").write_text("\n".join(S))


def text_note(name, date, tags, runs, status, summary, body, cfg=None):
    S = [fm(tags, date, runs, status), f"# {name}\n", summary + "\n", body]
    if cfg:
        S.append(cfg_block(cfg))
    (O / f"{date}_{name}.md").write_text("\n".join(S))


res = [json.load(open(f)) for f in sorted(glob.glob(str(R / "results/tune*.json")))]
for js in res:
    run_note(js)
for cell in sorted({r["cell"] for r in res}):
    cell_note(cell, [r for r in res if r["cell"] == cell])

# F4
thr = json.load(open(R / "f4/f4_threshold.json")) if (R / "f4/f4_threshold.json").exists() else {}
f4cfg = TUNE / "F4/merged_fit.yaml"
text_note("F4", "2026-12-10", ["ouhep", "type/run", "exp/tune-F4", "stage/filter", "model/hitfilter", "branch/mamba-tune", "gpu/1", "order/phi", "run/F4"],
          ["F4"], "done",
          "F4 hit filter (F3 recipe, Pix0.6 cuts, new split, 1 GPU, 80 epochs): threshold 0.07 keeps 99.03% of reconstructable particles, 23.5k hits/event (paper 20.3k).",
          "## Settings\n| key | value |\n|---|---|\n| recipe | F3 config, changed only in cuts (pT>0.6, abs(eta)<4, >=3 hits), event_max_num_particles 4000, split, num_workers 0, 1 GPU, 80 epochs |\n"
          "| LR | Lion 1e-5 -> 5e-5 -> 1e-6 (F3's) |\n| data | tune/splits train 1416 / val 177 |\n| nodes | c1092 (pf + fit to ep 9), c1092 r1 (ep 10-79) |\n| jobs | fit 36837800 (cancelled after ep 9 to move, T-approved), r1 36839833 (restore check PASS), eval 36839835 |\n\n"
          "## Results\n- best val loss epoch 45 (0.179); rises to 0.298 at epoch 79 (overfits on 1416 events); eval on the epoch-45 ckpt.\n"
          "- threshold 0.07: retention 0.9903 (0.6-0.9 GeV 0.985, 0.9-1.5 0.995, 1.5-3 0.997, 3-10 0.993, >10 0.983), hit recall 0.991, purity 0.758, 23,518 hits/event (train 23,125).\n"
          "- paper's 20.3k hits/event reached only at thr 0.3 (retention 0.978).\n\n## Unusual\n- first pre-flight failed on duplicate diag callbacks writing one steps.csv; eval failed once on missing HEPDIAG_OUT (fixed).\n- full threshold scan: f4/f4_threshold.md\n",
          f4cfg)
# data prep
dp = sorted(glob.glob(str(R / "dataprep/train_[2-5].txt")))
body = "## Per-zip log\n" + "\n".join(f"### {Path(p).stem}\n```\n{Path(p).read_text()}```" for p in dp) if dp else "(not run yet)"
text_note("dataprep-train2-5", "2026-12-11", ["ouhep", "type/data", "exp/tune-data", "stage/prep", "branch/mamba-tune", "run/dataprep"],
          ["tuneN_prep2", "tuneN_prep3", "tuneN_prep4", "tuneN_prep5", "tuneN_splitext"], "done" if len(dp) == 4 and all("DONE" in Path(p).read_text() for p in dp) else "running",
          "Kaggle train_2..5 (7,080 events) from jburzyns's read-only zips -> /scratch CSV -> unmodified prep.py -> /ourdisk data_ext parquet; verified vs train_1; split extended 7080/885/885 (seed 20261210, originals unchanged).",
          body + "\n\n## Unusual\n- first train_2 job (36863342) stopped at the reproduction check: train_1 event 1000 re-prepped differs from data_all only in charge_sum/charge_frac at <= 5e-16 relative (float summation order); check now rtol 1e-12.\n"
          + ("\n## Split checks\n" + (R / "splits/split_ext_checks.md").read_text() if (R / "splits/split_ext_checks.md").exists() else ""))
# phase-1 report
text_note("phase1-report", "2026-12-11", ["ouhep", "type/report", "exp/tune", "stage/tracking", "model/mamba2-split", "branch/mamba-tune"],
          [r["run"] for r in res if r["cell"].startswith("S")] + ["F4"], "done",
          "Phase 1: LR is the lever (S2 = LR x4 recommended; x8 unstable); new Pix0.6 benchmark set up (split, cuts, paper metric, F4).",
          (R / "PHASE1_REPORT.md").read_text())

with tarfile.open(R / "obsidian.tgz", "w:gz") as t:
    t.add(O, arcname="obsidian")
print(f"{len(list(O.glob('*.md')))} notes -> {O}; tar {R / 'obsidian.tgz'}")
