"""Obsidian note per sfc run (T's vault format, as ~/research-log/tune/obsidian.py): ~/research-log/sfc/obsidian/YYYY-MM-DD_<run>.md
    python obsidian.py <run> [<run> ...]     (written at submission, rewritten after the eval); rebuilds obsidian.tgz
"""
import json, os, sys, tarfile, datetime
from pathlib import Path
import yaml

R = Path.home() / "research-log/sfc"; O = R / "obsidian"; O.mkdir(exist_ok=True)
DESC = {"E0": "attention, phi, window 512 (baseline)", "E1": "attention, phi, window 64", "E2": "attention, band pair 0.5 (+shifted), window 64",
        "E3": "attention, band pair 0.5 (+shifted), window 32", "E4": "attention, Hilbert 7-bit, window 64",
        "M0": "Mamba, phi, wrap 256 (baseline)", "M1": "Mamba, band pair 0.5 (+shifted), wrap 0"}
nan = float("nan")


def g(c, path, d="-"):
    for k in path.split("."):
        if not isinstance(c, dict) or k not in c:
            return d
        c = c[k]
    return c


def note(run):
    rid, seed = run[3:].split("_s")
    cp = R / "configs" / f"{run}.yaml"
    c = yaml.safe_load(open(cp)) if cp.exists() else {}
    js = json.load(open(R / "results" / f"{run}.json")) if (R / "results" / f"{run}.json").exists() else {}
    ev = js.get("ep10_eval") or {}
    enc = g(c, "model.model.init_args.encoder.init_args", {})
    l = g(c, "model.lrs_config", {})
    sort = g(c, "model.model.init_args.input_sort_field")
    order = "phi" if sort == "phi" else ("band0p5-pair" if isinstance(sort, list) else str(sort).replace("sfc_", ""))
    date = (R / "configs" / f"{run}.yaml").exists() and datetime.date.fromtimestamp(cp.stat().st_mtime).isoformat() or datetime.date.today().isoformat()
    for f in O.glob(f"*_{run}.md"):
        date = f.name[:10]
    status = "done" if ev else ("running" if js else "queued")
    model = "attention-window" if rid[0] == "E" else "mamba2-split"
    tags = ["ouhep", "type/run", "exp/sfc", "stage/tracking", f"model/{model}", "branch/sfc-gpu", "gpu/1", f"order/{order}", f"run/{run}"]
    fm = "---\n" + yaml.safe_dump({"tags": tags, "date": date, "runs": [run], "branch": "sfc-gpu", "status": status}, sort_keys=False) + "---\n"
    vl = js.get("val_loss_per_epoch", [])
    one = f"{run}: {DESC[rid]}, seed {seed}, tune S2 recipe, 10 of 30 OneCycle epochs, 1 GPU."
    if vl:
        one += f" Val loss {vl[0]:.2f} -> {vl[-1]:.2f}, drop {'epoch ' + str(js['drop_epoch']) if js.get('drop') else 'no'}"
    if ev:
        one += f"; eff_dm {ev['eff_dm']:.3f}, fake_dm {ev['fake_dm']:.3f}, dup {ev['dup']:.4f}."
    win = f"window {enc.get('window_size')}, wrap {enc.get('window_wrap')}" if rid[0] == "E" else f"wrap {enc.get('wrap')}"
    S = [fm, f"# {run}\n", one + "\n", "## Settings\n", "| key | value |", "|---|---|",
         f"| encoder | {str(g(c, 'model.model.init_args.encoder.class_path')).split('.')[-1]}, {enc.get('num_layers')} layers, {win} |",
         f"| hit order (input_sort_field) | {sort} |",
         f"| LR (Lion) | {l.get('initial')} -> {l.get('max')} -> {l.get('end')}, pct_start {l.get('pct_start')}, wd {l.get('weight_decay')}; OneCycle over {g(c, 'trainer.max_epochs')} epochs, stop after {l.get('stop_after_epochs')} |",
         f"| data / filter | data_all 1416 train / 354 val, F3 thr {g(c, 'data.hit_filter_threshold')}, pT > {g(c, 'data.particle_min_pt')}, abs(eta) < {g(c, 'data.particle_max_abs_eta')} |",
         f"| precision / GPUs | {g(c, 'trainer.precision')} / {g(c, 'trainer.devices')} |",
         f"| GPU type(s) | {', '.join(js.get('gpu_types', [])) or '-'} |",
         f"| s/epoch (median) | {js.get('s_per_train_epoch_median') or '-'} |", ""]
    if vl:
        S += ["## Val loss\n", "| epoch | " + " | ".join(map(str, range(len(vl)))) + " |", "|---|" + "---|" * len(vl),
              "| val loss | " + " | ".join(f"{x:.3f}" for x in vl) + " |", ""]
    if ev:
        S += [f"## Eval at epoch {(9 if js.get('eval_epoch') is None else js['eval_epoch']) + 1} of 10 (354 val, cmp pinned metrics)\n", f"- eff_dm {ev['eff_dm']:.4f}, fake_dm {ev['fake_dm']:.4f}, eff_lhc {ev['eff_lhc']:.4f}, "
              f"eff_perfect {ev['eff_perfect']:.4f}, dup {ev['dup']:.4f}, val/p0.5_eff {ev.get('val_p0.5_eff')}", ""]
    S += ["## Unusual\n", f"- hangs {js.get('hangs', 0)}, resumes {js.get('resumes', 0)}" if js else "- (not run yet)", ""]
    if cp.exists():
        body = "\n".join("> " + x for x in ("```yaml\n" + cp.read_text().rstrip("\n") + "\n```").split("\n"))
        S.append(f"\n## Resolved config\n`{cp}`\n\n> [!example]- Full resolved config (click to expand)\n{body}\n")
    for f in O.glob(f"*_{run}.md"):
        f.unlink()
    (O / f"{date}_{run}.md").write_text("\n".join(S))


for run in sys.argv[1:]:
    note(run)
with tarfile.open(R / "obsidian.tgz", "w:gz") as t:
    t.add(O, arcname="obsidian")
print(f"notes: {sys.argv[1:]} -> {O}")
