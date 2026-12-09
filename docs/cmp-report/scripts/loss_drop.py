"""Loss-drop analysis for RESULTS.md (user 2026-12-08). Run with the mamba env python:
    $(cat /scratch/tanay/mamba/MAMBA_ENV)/bin/python ~/research-log/cmp/loss_drop.py
Writes plots/loss_drop_terms.{png,pdf}, plots/loss_drop_train.{png,pdf}, loss_drop.json and prints the markdown section.

Definitions
- drop = the run's val loss falls below 2.0 (non-drop runs plateau at 2.6-3.6; dropped runs end at 0.8-1.3).
- first step with val < 2.0 = global_step at the end of the first epoch whose val loss < 2.0 (val is evaluated once per epoch).
- drop midpoint = first step where the 101-step rolling median of the train loss falls below the midpoint between its
  plateau (median over epochs 7-8) and its level after the drop (median over the epoch two epochs after the val drop);
  25%/75% points the same way. Train loss is the total only (per-term train losses were not logged: no Comet archive).
- per-term curves are the val terms logged once per epoch (epochs.csv), so their resolution is one epoch.
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

CMPD = os.path.expanduser("~/research-log/cmp")
CMP = "/ourdisk/hpc/ouhep/tanay/dont_archive/cmp"
M4 = "/scratch/tanay/mamba/M4/fit"
OUT = f"{CMPD}/plots"


def segs(rundir, name):
    return [f"{rundir}/{d}/{name}" for d in ("diag", "diag_r1", "diag_r2") if os.path.exists(f"{rundir}/{d}/{name}")]


def load(rundir):
    ep = [pd.read_csv(p) for p in segs(rundir, "epochs.csv") if os.path.getsize(p)]
    st = [pd.read_csv(p) for p in segs(rundir, "steps.csv") if os.path.getsize(p)]
    if not ep or not st:
        return None, None
    ep = pd.concat(ep).drop_duplicates("epoch", keep="last").sort_values("epoch").set_index("epoch")
    st = pd.concat(st).drop_duplicates("global_step", keep="last").sort_values("global_step").set_index("global_step")
    return ep, st


runs = {}
for d in sorted(glob.glob(f"{CMP}/cmp*_s*")):
    if os.path.isdir(d) and os.path.exists(f"{d}/diag/epochs.csv"):
        runs[os.path.basename(d)] = d
runs["M4"] = M4
rows = {}
for name, d in runs.items():
    ep, st = load(d)
    if ep is None:
        continue
    model = "M4" if name == "M4" else name[3:name.index("_")]
    gpus = 1 if model in ("M4", "R0") else 2
    spe = 1416 // gpus
    vl = ep["val/loss"]
    below = vl[vl < 2.0]
    r = {"run": name, "model": model, "gpus": gpus, "steps_done": int(st.index.max()), "steps_planned": 30 * spe,
         "epochs_done": int(len(ep)), "final_val_loss": float(vl.iloc[-1]), "min_val_loss": float(vl.min()),
         "drop": bool(len(below)), "first_step_val_below_2": int(ep.loc[below.index[0], "global_step"]) if len(below) else None,
         "first_epoch_val_below_2": int(below.index[0]) if len(below) else None, "complete": bool(os.path.exists(f"{d}/FIT_DONE")) or name == "M4"}
    if r["drop"]:
        # epoch of the largest single-epoch val-loss decrease = the drop epoch
        k = int(vl.diff().idxmin())
        pre = st.loc[(st.epoch >= k - 2) & (st.epoch <= k - 1), "loss"].median()
        post = st.loc[st.epoch == min(k + 2, int(st.epoch.max())), "loss"].median()
        m = st["loss"].rolling(101, center=True, min_periods=50).median().loc[(k - 3) * spe:(k + 2) * spe]
        q = {f: int(m[m < pre - f * (pre - post)].index[0]) for f in (0.25, 0.5, 0.75)}
        r.update({"drop_epoch": k, "train_plateau": float(pre), "train_after": float(post), "drop_q25": q[0.25], "drop_mid": q[0.5],
                  "drop_q75": q[0.75], "drop_width_steps": q[0.75] - q[0.25], "drop_mid_frac_schedule": q[0.5] / (30 * spe),
                  "lr_at_mid": float(st.loc[q[0.5], "lr"])})
    rows[name] = r
json.dump(rows, open(f"{CMPD}/loss_drop.json", "w"), indent=1)

# term order at the drop: for each dropped run, fraction of the window change (epochs k-2..k+3) done in each epoch
TERMS = {
    "val/layer_0_track_hit_valid_mask_dice": "mask dice, layer 0",
    "val/layer_1_track_hit_valid_mask_dice": "mask dice, layer 1",
    "val/layer_2_track_hit_valid_mask_dice": "mask dice, layer 2",
    "val/final_track_hit_valid_mask_dice": "mask dice, final",
    "val/layer_0_track_hit_valid_mask_focal": "mask focal, layer 0",
    "val/final_track_hit_valid_mask_focal": "mask focal, final",
    "val/final_track_valid_object_bce": "track_valid BCE, final",
    "val/final_track_iou_iou_mse": "IoU MSE, final",
    "val/encoder_query_init_bce": "query-init BCE (encoder)",
    "val/encoder_query_init_is_first_eff": "query-init is_first eff",
    "val/final_track_valid_query_frac_pred_valid": "frac queries predicted valid",
}
order = {}
for name, r in rows.items():
    if not r["drop"]:
        continue
    ep, _ = load(runs[name])
    k = r["drop_epoch"]
    win = ep.loc[k - 2:k + 3]
    o = {}
    for t, lab in TERMS.items():
        if t not in win:
            continue
        v = win[t]
        tot = v.iloc[-1] - v.iloc[0]
        frac = (v.diff() / tot) if abs(tot) > 1e-9 else v * 0
        o[lab] = {"share_in_drop_epoch": float(frac.loc[k]), "share_after": float(frac.loc[k + 1:].sum()),
                  "rel_change_window": float(tot / v.iloc[0])}
    order[name] = o

# ---- figures
COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "M4": "#6b6b6b", "R0": "#1757ac"}
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.8, "savefig.dpi": 160, "savefig.bbox": "tight"})
nd = {m: next((n for n, r in rows.items() if r["model"] == m and not r["drop"] and r["complete"]), None) for m in ("A", "B")}
show = [n for n in ("cmpB_s3", "cmpC_s3", "M4", nd["A"], nd["B"]) if n and (n == "M4" or n in rows)]
STY = {"cmpB_s3": ("-", "B s3 (dropped)"), "cmpC_s3": ((0, (6, 1.5, 1, 1.5)), "C s3 (dropped)"), "M4": ((0, (4, 2)), "M4 = B encoder, 1 GPU (dropped)"),
       nd["A"]: ("-", f"{nd['A']} (no drop)" if nd["A"] else ""), nd["B"]: ((0, (1, 1.5)), f"{nd['B']} (no drop)" if nd["B"] else "")}
for x_frac, fname in ((False, "loss_drop_terms"),):
    keys = list(TERMS)[:9]
    fig, axs = plt.subplots(3, 3, figsize=(12, 9), sharex=True)
    for ax, t in zip(axs.flat, keys):
        for n in show:
            ep, _ = load(runs[n])
            if t not in ep:
                continue
            ax.plot(ep["global_step"] / 1000, ep[t], color=COL[rows[n]["model"]], ls=STY[n][0], marker="o", ms=2.5, label=STY[n][1])
        ax.set_title(TERMS[t], loc="left", fontsize=9, color=INK)
    for ax in axs[-1]:
        ax.set_xlabel("optimizer step [k]")
    axs[0][0].legend(fontsize=7)
    fig.suptitle("Val loss terms per epoch vs optimizer step: in all three drops the mask terms move first (layer 0 most), track_valid BCE follows",
                 x=0.01, ha="left", y=0.995, fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{fname}.{ext}")
    plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, xf in zip(axs, (False, True)):
    for n in show:
        _, st = load(runs[n])
        sm = st["loss"].rolling(101, center=True, min_periods=50).median()
        x = st.index / (rows[n]["steps_planned"] if xf else 1000)
        ax.plot(x, sm, color=COL[rows[n]["model"]], ls=STY[n][0], lw=1.4, label=STY[n][1])
        short = {"cmpB_s3": "B s3", "cmpC_s3": "C s3", "M4": "M4"}.get(n, n.replace("cmp", "").replace("_", " "))
        ax.annotate(short, (x[-1], sm.dropna().iloc[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 20)
    ax.set_xlabel("fraction of the LR schedule" if xf else "optimizer step [k]")
    ax.set_title("train loss (101-step rolling median)" + (" vs schedule fraction" if xf else " vs step"), loc="left", fontsize=9, color=INK)
axs[0].legend(fontsize=7)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/loss_drop_train.{ext}")
plt.close(fig)

# ---- markdown
L = ["## Loss drop", "",
     "_Generated by loss_drop.py (definitions in its docstring). Drop = val loss falls below 2.0. Val terms are logged once per epoch; "
     "per-term train losses were not logged (no Comet archive), only the total train loss per step._", "",
     "### Per run", "",
     "| run | GPUs | optimizer steps (done / planned) | drop | first step with val < 2.0 (epoch) | train-loss drop 25% / 50% / 75% step | width | midpoint as schedule fraction | LR at midpoint | final val loss |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for n in sorted(rows, key=lambda n: (rows[n]["model"] in ("M4", "R0"), n)):
    r = rows[n]
    fs = f"{r['first_step_val_below_2']} (ep {r['first_epoch_val_below_2']})" if r["drop"] else "-"
    dq = f"{r['drop_q25']} / {r['drop_mid']} / {r['drop_q75']}" if r["drop"] else "-"
    L.append(f"| {n}{'' if r['complete'] else ' (running)'} | {r['gpus']} | {r['steps_done']} / {r['steps_planned']} | {'**yes**' if r['drop'] else 'no'} | {fs} | {dq} | "
             f"{r.get('drop_width_steps', '-')} | {('%.3f' % r['drop_mid_frac_schedule']) if r['drop'] else '-'} | {('%.2e' % r['lr_at_mid']) if r['drop'] else '-'} | {r['final_val_loss']:.3f} |")
# counts + Fisher (3x3 runs only, completed)
cnt = {m: [sum(r["drop"] for r in rows.values() if r["model"] == m and r["complete"]),
           sum(1 for r in rows.values() if r["model"] == m and r["complete"])] for m in "ABC"}
L += ["", "### Drop counts and Fisher exact tests (3x3 runs only; references excluded)", "",
      "| model | dropped / runs |", "|---|---|"] + [f"| {m} | {c[0]} / {c[1]} |" for m, c in cnt.items()]
tests = []
def fx(a, b, la, lb):
    t = [[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]]
    p = fisher_exact(t)[1]
    tests.append((la, lb, t, p))
fx(cnt["B"], cnt["A"], "B", "A")
fx(cnt["C"], cnt["A"], "C", "A")
fx(cnt["B"], cnt["C"], "B", "C")
fx([cnt["B"][0] + cnt["C"][0], cnt["B"][1] + cnt["C"][1]], cnt["A"], "Mamba (B+C)", "attention (A)")
L += ["", "| comparison | table [[drop, no drop], [drop, no drop]] | Fisher exact p (two-sided) |", "|---|---|---|"]
L += [f"| {a} vs {b} | {t} | {p:.3f} |" for a, b, t, p in tests]
L += ["", "With 2-3 runs per model, no drop-rate difference can reach significance (the smallest possible two-sided p for 1/3 vs 0/3 is 1.0; "
      "even 3/3 vs 0/3 gives p = 0.10). The counts are reported, not interpreted."]
# B by mode
R = {json.load(open(f))["run"]: json.load(open(f)) for f in glob.glob(f"{CMPD}/results/cmp*_s*.json")}
L += ["", "### Model B by mode (never only its mean)", "",
      "| B mode | runs | eff_dm | fake_dm | eff_lhc | dup | final val loss |", "|---|---|---|---|---|---|---|"]
for mode, want in (("dropped", True), ("no drop", False)):
    rr = [R[n] for n in R if n.startswith("cmpB_") and n in rows and rows[n]["drop"] == want]
    if not rr:
        continue
    def ms(k):
        v = np.array([x[k] for x in rr])
        return f"{v.mean():.4f}" + (f" ± {v.std(ddof=1):.4f}" if len(v) > 1 else "")
    L.append(f"| {mode} | {', '.join(x['run'] for x in rr)} | {ms('eff_dm')} | {ms('fake_dm')} | {ms('eff_lhc')} | {ms('dup')} | {ms('best_val_loss')} |")
# term order
L += ["", "### Which term moves first", "",
      "Share of each val term's change over the window (drop epoch - 2 to + 3) that happens in the drop epoch itself vs after it:", "",
      "| term | " + " | ".join(f"{n}: in drop epoch / after" for n in order) + " |", "|---|" + "---|" * len(order)]
for lab in TERMS.values():
    cells = []
    for n in order:
        o = order[n].get(lab)
        cells.append("-" if o is None else f"{o['share_in_drop_epoch']:.2f} / {o['share_after']:.2f} ({100 * o['rel_change_window']:+.0f}%)")
    L.append(f"| {lab} | " + " | ".join(cells) + " |")
L += ["", "(in parentheses: relative change of the term over the window)"]
txt = "\n".join(L)
open(f"{CMPD}/loss_drop.md", "w").write(txt + "\n")
print(txt)
