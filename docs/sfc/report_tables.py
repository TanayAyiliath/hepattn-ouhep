"""Tables + figures for REPORT.md from results/sfc*_s*.json (run_json.py). Missing runs are shown as '-'.
    $(cat /scratch/tanay/mamba/MAMBA_ENV)/bin/python ~/research-log/sfc/report_tables.py
Writes results/report_tables.md and plots/{eff_pt_E0_E2_E3,eff_eta_all,valloss_all}.png.
Seed columns: value per seed; mean shown only when both seeds exist.
"""
import glob, json, os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.expanduser("~/research-log/sfc")
os.makedirs(f"{D}/plots", exist_ok=True)
ORDER = ["E0", "E1", "E2", "E3", "E4", "M0", "M1"]
DESC = {"E0": "attn phi w512", "E1": "attn phi w64", "E2": "attn band pair w64", "E3": "attn band pair w32",
        "E4": "attn hilbert7 w64", "M0": "Mamba phi wrap256", "M1": "Mamba band pair wrap0"}
CHAIN = {"E0": 0.997, "E1": 0.482, "E2": 0.997, "E3": 0.994, "E4": 0.761, "M0": None, "M1": None}
NOTE = {("E2", "2"): "diverged (val loss 140 at ep 6), no eval; best pre-divergence epoch 3 was before any loss drop (p0.5_eff 0.32)"}
R = {}
for f in glob.glob(f"{D}/results/sfc*_s*.json"):
    j = json.load(open(f)); R[(j["id"], str(j["seed"]))] = j


def g(j, *k):
    for x in k:
        if j is None: return None
        j = j.get(x) if isinstance(j, dict) else None
    return j


def fmt(v, p=3):
    return "-" if v is None else (f"{v:.{p}f}" if isinstance(v, float) else str(v))


L = ["## Runs x metrics (eval at epoch 10 unless noted; cmp pixel val 354 events)", "",
     "| run | setup | chain@w | seed | eval epoch | eff_dm | fake_dm | dup | eff_lhc | val/p0.5_eff | eff_dm pT 0.6-0.9 | final val loss | drop (epoch, size) | s/epoch | GPU |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in ORDER:
    for s in ("42", "2"):
        j = R.get((r, s))
        if j is None and s == "2": continue
        e = g(j, "ep10_eval")
        pt = g(e, "pt_table") or {}
        lo = pt.get(next(iter(pt))) if pt else None  # first (lowest) pT bin
        vl = g(j, "val_loss_per_epoch")  # drop_epoch in run json is a 0-based index; shown 1-based
        dr = NOTE[(r, s)] if (r, s) in NOTE else f"{j['drop_epoch'] + 1}, {j['drop_size']:.2f}" if j and j.get("drop") else ("no" if j and vl else "-")
        L.append(f"| {r} | {DESC[r]} | {fmt(CHAIN[r])} | {s} | {fmt(None if g(j,'eval_epoch') is None or e is None else g(j,'eval_epoch') + 1)} | {fmt(g(e,'eff_dm'))} | {fmt(g(e,'fake_dm'))} | {fmt(g(e,'dup'),4)} | "
                 f"{fmt(g(e,'eff_lhc'))} | {fmt(g(e,'val_p0.5_eff'))} | {fmt(g(lo,'eff_dm'))} | {fmt(vl[-1] if vl else None)} | {dr} | "
                 f"{fmt(g(j,'s_per_train_epoch_median'),0)} | {', '.join(g(j,'gpu_types') or []) or '-'} |")
L += ["", "chain@w = fraction of tracks (pT>0.6, |eta|<2.5) whose consecutive-in-r hits lie within w/2 sequence positions "
      "(results/locality_354.md); not defined for Mamba (no window).", ""]


def table(key, title):
    bins = None
    rows = []
    for r in ORDER:
        for s in ("42", "2"):
            t = g(R.get((r, s)), "ep10_eval", key)
            if not t: continue
            bins = bins or list(t)  # eval_extra order (ascending)
            rows.append(f"| {r} s{s} | " + " | ".join(fmt(g(t, b, "eff_dm")) for b in bins) + " |")
    if not bins: return []
    return [f"### eff_dm vs {title}", "", f"| run | " + " | ".join(bins) + " |", "|---|" + "---|" * len(bins)] + rows + [""]


L += table("pt_table", "pT [GeV]") + table("eta_table", "eta")

def per_epoch(key, title, p=3):
    out = [f"### {title} per epoch (epoch 1..10; '-' = not reached)", "", "| run | " + " | ".join(map(str, range(1, 11))) + " |", "|---|" + "---|" * 10]
    for r in ORDER:
        for s in ("42", "2"):
            v = g(R.get((r, s)), key)
            if v: out.append(f"| {r} s{s} | " + " | ".join(fmt(v[i] if i < len(v) else None, p) for i in range(10)) + " |")
    return out + [""]


M = ["## Matched epochs", "", "Epoch convention: REPORT.md counts epochs 1..10 (epoch k = after k full epochs, step 1416*k). Checkpoint files, EVAL_EPOCH, SFC_EVAL_EPOCH and STATUS lines marked '0-based' count from 0: epoch=005.ckpt = epoch 6 here; eval_extra_ep<N>.json is already 1-based.", "", "All runs share the same OneCycle (42,480 steps, 1416 steps/epoch), so epoch k means the same step and LR in every run.", ""]
M += per_epoch("val_loss_per_epoch", "val loss") + per_epoch("val_p0.5_eff_per_epoch", "val/p0.5_eff (Lightning val metric)")
def mevals(j):  # matched_evals (1-based keys); runs evaluated before 2026-12-12 21:00 only have ep10_eval
    m = dict(g(j, "matched_evals") or {})
    if g(j, "ep10_eval") and str((j.get("eval_epoch") if j.get("eval_epoch") is not None else 9) + 1) not in m:
        m[str((j.get("eval_epoch") if j.get("eval_epoch") is not None else 9) + 1)] = j["ep10_eval"]
    return m


rows = [(r, s, n, e) for r in ORDER for s in ("42", "2") for n, e in sorted(mevals(R.get((r, s))).items(), key=lambda x: int(x[0]))]
if rows:
    M += ["### eff_dm / fake_dm / dup at matched epochs (cmp pinned metrics on the epoch-k ckpt)", "",
          "| run | epoch | eff_dm | fake_dm | dup | eff_lhc | val/p0.5_eff |", "|---|---|---|---|---|---|---|"]
    M += [f"| {r} s{s} | {n} | {fmt(g(e,'eff_dm'))} | {fmt(g(e,'fake_dm'))} | {fmt(g(e,'dup'),4)} | {fmt(g(e,'eff_lhc'))} | {fmt(g(e,'val_p0.5_eff'))} |" for r, s, n, e in rows]
    M += [""]
ev = [f"{r} s{s}: epoch {R[(r, s)]['eval_epoch'] + 1}" for r in ORDER for s in ("42", "2") if (r, s) in R and R[(r, s)].get("eval_epoch") not in (None, 9)]
if ev: M += ["Runs whose main eval is not at epoch 10 (fit stopped early; best val-loss epoch): " + "; ".join(ev), ""]
L += M
open(f"{D}/results/report_tables.md", "w").write("\n".join(L) + "\n")

COL = {"E0": "#6b6b6b", "E1": "#b0b0b0", "E2": "#257de0", "E3": "#00b894", "E4": "#a05fd0", "M0": "#f47230", "M1": "#d6336c"}
LS = {"42": "-", "2": (0, (4, 2))}
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.color": "#e6e6e6", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 160, "savefig.bbox": "tight"})


def curve(key, runs, fn, xl):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    n = 0
    for r in runs:
        for s in ("42", "2"):
            t = g(R.get((r, s)), "ep10_eval", key)
            if not t: continue
            ks = [k for k in t if k != "all"]
            xs = list(range(len(ks)))
            ax.plot(xs, [t[k]["eff_dm"] for k in ks], color=COL[r], ls=LS[s], marker="o", ms=3, label=f"{r} {DESC[r]} s{s}")
            ax.set_xticks(xs, ks, rotation=30); n += 1
    if not n: plt.close(fig); return print("skip", fn)
    ax.set_xlabel(xl); ax.set_ylabel("eff_dm"); ax.legend(fontsize=8); fig.savefig(f"{D}/plots/{fn}.png"); plt.close(fig); print("wrote", fn)


curve("pt_table", ["E0", "E2", "E3"], "eff_pt_E0_E2_E3", "pT bin [GeV]")
curve("pt_table", ORDER, "eff_pt_all", "pT bin [GeV]")
curve("eta_table", ORDER, "eff_eta_all", "eta bin")
fig, ax = plt.subplots(figsize=(6.4, 4)); n = 0
for r in ORDER:
    for s in ("42", "2"):
        v = g(R.get((r, s)), "val_loss_per_epoch")
        if v: ax.plot(range(1, len(v) + 1), v, color=COL[r], ls=LS[s], label=f"{r} s{s}"); n += 1
if n:
    ax.set_xlabel("epoch"); ax.set_ylabel("val loss"); ax.legend(fontsize=8, ncol=2); fig.savefig(f"{D}/plots/valloss_all.png"); print("wrote valloss_all")
print(f"{len(R)} runs -> results/report_tables.md")
