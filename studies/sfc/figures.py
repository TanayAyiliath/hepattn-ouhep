"""Figures for the SFC study (static PNGs for the report)."""
import glob, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from events import load_sample_parquet
from metrics import gaps, score, score_union, pt_table, key_band, key_sfc
OUT = sys.argv[1] if len(sys.argv) > 1 else "figs"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8})
ids = sorted(int(p.split("/")[-1][5:14]) for p in glob.glob("/home/user/sfcdata/f3_filtered/*.parquet"))
evs = [load_sample_parquet("/home/user/sfcdata", i) for i in ids]
rot = lambda p: np.remainder(p + 2 * np.pi, 2 * np.pi) - np.pi
K = {"phi": lambda e: e.phi.to_numpy(), "eta": lambda e: e.eta.to_numpy(),
     "hilbert": lambda e: key_sfc(e, curve="hilbert", bits=7),
     "band": lambda e: key_band(e, 0.5),
     "band_sh": lambda e: key_band(e, 0.5, eta=e.eta.to_numpy() + 0.25, phi=rot(e.phi.to_numpy())),
     "random": lambda e: np.random.default_rng(0).random(len(e))}
G = {k: pd.concat([gaps(e, f(e)) for e in evs], keys=range(len(evs))).reset_index(level=0).assign(pid=lambda d: d.level_0 * 10**12 + d.pid) for k, f in K.items()}
W = (4, 8, 16, 32, 64, 128, 256, 512, 1024)
S = {k: score(G[k], W) for k in ["phi", "eta", "hilbert", "band"]}
S["2 shifted bands"] = score_union([G["band"], G["band_sh"]], W)
names = {"phi": "phi sort (current)", "eta": "eta sort", "hilbert": "Hilbert curve (eta, phi)", "band": "eta band 0.5, then phi", "2 shifted bands": "2 shifted eta-band orders"}
# Fig 1: chain connectivity vs window
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for i, k in enumerate(["phi", "eta", "hilbert", "band", "2 shifted bands"]):
    y = [S[k][0][f"chain@{w}"] for w in W]
    ax.plot(W, y, color=C[i], lw=2, marker="o", ms=4, label=names[k])
ax.set_xscale("log", base=2); ax.set_xticks(W); ax.set_xticklabels(W)
ax.set_xlabel("sliding-window width (hits)"); ax.set_ylabel("tracks fully connected through window")
ax.set_ylim(0, 1.02); ax.set_xlim(3.5, 1300); ax.legend(frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1, 0.08))
ax.axvline(512, color="#bbbbbb", lw=1, ls="--"); ax.text(512, 0.04, " hepattn w=512", color=TXT2, fontsize=8)
ax.set_title("Same-track hit connectivity vs window, 49 val events (F3 filtered, ~12k hits)", fontsize=10, color=TXT, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_chain_vs_window.png", dpi=160)
# Fig 2: by pT at w=32, small multiples by ordering
bins = ["0.6-1", "1-2", "2-4", "4-10", ">10"]
fig, axs = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
for ax, w in zip(axs, (32, 128)):
    for i, k in enumerate(["phi", "hilbert", "2 shifted bands"]):
        y = pt_table(S[k][1], w).values
        ax.plot(bins, y, color=C[[0, 2, 4][i]], lw=2, marker="o", ms=5, label=names[k])
    ax.set_title(f"window {w}", fontsize=10, color=TXT, loc="left"); ax.set_xlabel("particle pT [GeV]")
axs[0].set_ylabel("tracks fully connected"); axs[0].set_ylim(0, 1.02)
axs[1].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_by_pt.png", dpi=160)
# Fig 3: the orders on a patch of one event
e = evs[0]
m = (e.eta.between(-0.6, 0.6)) & (e.phi.between(-0.6, 0.6))
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
for ax, k in zip(axs, ["phi", "hilbert", "band"]):
    o = np.argsort(K[k](e), kind="stable"); sel = o[m.to_numpy()[o]]
    ax.plot(e.phi.to_numpy()[sel], e.eta.to_numpy()[sel], color="#84b9f3", lw=0.6)
    ax.scatter(e.phi.to_numpy()[sel], e.eta.to_numpy()[sel], c=np.arange(len(sel)), cmap="Blues", s=6, vmin=-len(sel) * 0.3)
    ax.set_title(names[k], fontsize=10, color=TXT, loc="left"); ax.set_xlabel("phi")
axs[0].set_ylabel("hit eta")
fig.suptitle("Sequence path through one patch of event 2466 (darker = later in sequence)", fontsize=10, color=TXT, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_paths.png", dpi=160)
# table
t = pd.DataFrame({names[k]: S[k][0] for k in S}).T
t[[f"chain@{w}" for w in W] + ["gapmed", "gap90"]].round(3).to_csv(f"{OUT}/table_chain.csv")
print(t[[f"chain@{w}" for w in W]].round(3).to_string())
