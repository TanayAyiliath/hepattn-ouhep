"""cmp report figures -> ~/research-log/cmp/plots/*.{png,pdf}. Run with the mamba env python (has matplotlib):
    $(cat /scratch/tanay/mamba/MAMBA_ENV)/bin/python ~/research-log/cmp/plots.py [--timing DIR]
Inputs: results/cmp*_s*.json (eval_extra.py), filter/filter_eff_F2_F3_val_thr0.1.csv, refs.json (M4 pT table),
timing dir (timing.sh: cmp?_s42_sweep.csv). Figures whose inputs do not exist yet are skipped (printed).
Colours: categorical slots 1-3 of the dataviz reference palette in fixed order A, B, C; references in neutral gray.
Seed bands = min..max over the available seeds (n <= 3), line = mean; n is written in each legend entry.
"""

import argparse
import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CMPD = os.path.expanduser("~/research-log/cmp")
ap = argparse.ArgumentParser()
ap.add_argument("--timing", default=None, help="timing.sh output dir (…/cmp/timing/<jobid>)")
ap.add_argument("--out", default=f"{CMPD}/plots")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
REF = "#6b6b6b"
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
NAME = {"A": "A attention (phi, win 512)", "B": "B Mamba-2 (phi, wrap 256)", "C": "C Mamba-2 (eta, wrap 0)"}
SEEDS = ["42", "2", "3"]
LS = {"42": "-", "2": (0, (4, 2)), "3": (0, (1, 1.5))}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 160, "savefig.bbox": "tight",
})

R = {}
for f in sorted(glob.glob(f"{CMPD}/results/cmp*_s*.json")):
    r = json.load(open(f))
    R[r["run"]] = r
by_model = {m: {s: R[f"cmp{m}_s{s}"] for s in SEEDS if f"cmp{m}_s{s}" in R} for m in "ABC"}
models = [m for m in "ABC" if by_model[m]]
print("runs:", sorted(R))


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}/{name}.{ext}")
    plt.close(fig)
    print("wrote", f"{a.out}/{name}.png/.pdf")


NOTE = "checkpoint chosen on val loss, scored on the same 354 val events"

# 1. train + val loss vs epoch, seeds overlaid, one panel per model (shared y)
if models:
    fig, axs = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6), sharey=True, squeeze=False)
    for ax, m in zip(axs[0], models):
        for s, r in by_model[m].items():
            tl, vl = r.get("train_loss_per_epoch") or [], r.get("val_loss_per_epoch") or []
            ax.plot(range(len(vl)), vl, color=COL[m], ls=LS[s], label=f"val s{s}")
            ax.plot(range(len(tl)), tl, color=COL[m], ls=LS[s], lw=1, alpha=0.45, label=f"train s{s}")
        fin = "\n".join(f"s{s_}: final val {r_['val_loss_per_epoch'][-1]:.3f}" for s_, r_ in by_model[m].items() if r_.get("val_loss_per_epoch"))
        ax.text(0.97, 0.62, fin, transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK)
        ax.set_title(NAME[m], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("epoch")
        ax.set_yscale("log")
        ax.legend(fontsize=7, ncol=2)
    axs[0][0].set_ylabel("loss (log)  -  val bold, train faint")
    fig.suptitle("Train and val loss per epoch (2-GPU DDP, 708 steps/epoch)", x=0.01, y=1.04, ha="left", fontsize=11, color=INK)
    save(fig, "loss_vs_epoch")


# 2. eff_dm vs pT and vs eta, mean line + seed range band; M4 reference (pT) dashed gray
def binned(m, table, key="eff_dm"):
    rs = list(by_model[m].values())
    bins = [b for b in rs[0][table] if b != "all"]
    v = np.array([[r[table][b][key] for b in bins] for r in rs])
    return bins, v


refs = json.load(open(f"{CMPD}/refs.json")) if os.path.exists(f"{CMPD}/refs.json") else {}
for table, xlabel, fname in (("pt_table", "particle pT bin [GeV]", "eff_dm_vs_pt"), ("eta_table", "particle eta bin", "eff_dm_vs_eta")):
    if not models:
        break
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for m in models:
        bins, v = binned(m, table)
        x = np.arange(len(bins))
        ax.fill_between(x, v.min(0), v.max(0), color=COL[m], alpha=0.18, lw=0)
        ax.plot(x, v.mean(0), color=COL[m], marker="o", ms=5, label=f"{NAME[m]} (n={len(v)})")
        ax.annotate(m, (x[-1], v.mean(0)[-1]), xytext=(6, 0), textcoords="offset points", color=INK, fontsize=9, va="center")
    if table == "pt_table" and "M4" in refs and "pt_table" in refs["M4"]:
        t = refs["M4"]["pt_table"]
        bins = [b for b in t if b != "all"]
        ax.plot(np.arange(len(bins)), [t[b]["eff_dm"] for b in bins], color=REF, ls="--", lw=1.5, marker="s", ms=4,
                label="M4 reference (B encoder, 1 GPU, 2x steps)")
    ax.set_xticks(np.arange(len(bins)), bins)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("eff_dm (conditional on filter)")
    ax.set_title(f"Tracking efficiency (DM) vs {'pT' if table == 'pt_table' else 'eta'}; band = seed range", loc="left", fontsize=11, color=INK)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=1)
    ax.text(0, -0.52, NOTE, transform=ax.transAxes, fontsize=7, color=INK2)
    save(fig, fname)

# 3. fake_dm and dup: two panels (different scales, no dual axis), bar = seed mean, error bar = seed std (n >= 2)
if models:
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, key, title in ((axs[0], "fake_dm", "fake rate (DM)"), (axs[1], "dup", "duplicate rate")):
        for i, m in enumerate(models):
            v = np.array([r[key] for r in by_model[m].values()])
            err = v.std(ddof=1) if len(v) > 1 else 0
            ax.bar(i, v.mean(), width=0.6, color=COL[m], yerr=err if len(v) > 1 else None, capsize=4,
                   error_kw={"ecolor": INK, "elinewidth": 1.2})
            ax.scatter(np.full(len(v), i), v, s=14, color=INK, zorder=3)
            ax.annotate(f"{v.mean():.3f}\nn={len(v)}", (i, v.mean()), xytext=(0, 6 + (18 if len(v) > 1 else 0)),
                        textcoords="offset points", ha="center", fontsize=8, color=INK)
        ax.set_xticks(range(len(models)), models)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.margins(y=0.25)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Fake and duplicate rates: bar = seed mean, whisker = seed std, dots = seeds", x=0.01, y=1.04, ha="left", fontsize=11, color=INK)
    save(fig, "fake_dup")

# 4. F2 vs F3 filter: fraction of target particles still reconstructable (>= 3 hits kept), per pT bin
fcsv = f"{CMPD}/filter/filter_eff_F2_F3_val_thr0.1.csv"
if os.path.exists(fcsv):
    rows = list(csv.DictReader(open(fcsv)))
    bins = [r["pt_bin"] for r in rows if r["filter"] == "F3" and r["pt_bin"] != "all"]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for flt, col, lab in (("F2", REF, "F2 (trained with pT > 0.9 cut)"), ("F3", "#6a4ce2", "F3 (pT > 0.6, |eta| < 2.5; used by all cmp runs)")):
        v = [float(next(r for r in rows if r["filter"] == flt and r["pt_bin"] == b)["particle_keep_ge3hits"]) for b in bins]
        ax.plot(range(len(bins)), v, color=col, marker="o", ms=6, label=lab)
        ax.annotate(f"{v[0]:.3f}", (0, v[0]), xytext=(10, -14 if flt == "F3" else -3), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xticks(range(len(bins)), bins)
    ax.set_xlabel("particle pT bin [GeV]")
    ax.set_ylabel("target particles with >= 3 hits kept")
    ax.set_ylim(0, 1.05)
    ax.set_title("Hit filter efficiency vs pT (val, threshold 0.1)", loc="left", fontsize=11, color=INK)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "filter_eff_F2_F3_vs_pt")
else:
    print("skip filter plot: no", fcsv)

# 5. inference time vs hits/event (timing job sweep), one panel per quantity (forward / encoder / decoder)
if a.timing and glob.glob(f"{a.timing}/cmp?_s42_sweep.csv"):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
    for ax, key in zip(axs, ("forward_ms", "encoder_ms", "decoder_ms")):
        ends = []
        for m in "ABC":
            f = f"{a.timing}/cmp{m}_s42_sweep.csv"
            if not os.path.exists(f):
                continue
            rows = [r for r in csv.DictReader(open(f)) if r[key] not in ("", "nan")]
            n = [int(r["n_hits"]) / 1000 for r in rows]
            v = [float(r[key]) for r in rows]
            ax.plot(n, v, color=COL[m], marker="o", ms=6 if m != "C" else 4, ls="-" if m != "C" else (0, (4, 2)), label=m)
            if v:
                ends.append((v[-1], n[-1], m))
        # one end label per group of (nearly) coincident lines, e.g. "B, C"
        ends.sort(); groups = []
        for y, x, m in ends:
            if groups and abs(y - groups[-1][0]) < 0.04 * max(e[0] for e in ends):
                groups[-1][2].append(m)
            else:
                groups.append([y, x, [m]])
        for y, x, ms in groups:
            ax.annotate(", ".join(sorted(ms)), (x, y), xytext=(5, 0), textcoords="offset points", fontsize=9, color=INK, va="center")
        ax.set_title(key.replace("_ms", "") + " [ms]", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("hits per event [k]")
        ax.set_ylim(bottom=0)
    axs[0].legend(fontsize=8)
    fig.suptitle("Inference time vs hits/event (median of 10 reps; hits resampled from one val event; 1 GPU, batch 1, bf16). B and C coincide.", x=0.01, y=1.04, ha="left", fontsize=11, color=INK)
    save(fig, "time_vs_hits")
else:
    print("skip timing plot (no --timing dir with sweep csvs yet)")
