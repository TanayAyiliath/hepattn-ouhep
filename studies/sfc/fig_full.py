import sys, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = sys.argv[1]
t = pd.read_csv("out_metrics_full.csv", index_col=0)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee",
                     "axes.edgecolor": "#bbbbbb", "xtick.color": "#666666", "ytick.color": "#666666"})
W = (16, 32, 64, 128, 256, 512, 1024, 2048)
rows = {"phi": "phi sort (current)", "hilbert": "Hilbert curve (eta, phi)", "b0.5": "eta band 0.5, then phi",
        "U b0.5+s": "2 shifted eta-band orders", "U b0.5+s, curv ±1": "+ 2 curvature-corrected (q/pT = ±1) = 4 orders"}
fig, ax = plt.subplots(figsize=(7.2, 5.0))
for i, (k, n) in enumerate(rows.items()):
    ax.plot(W, [t.loc[k, f"chain@{w}"] for w in W], color=C[i], lw=2, marker="o", ms=4, label=n)
ax.set_xscale("log", base=2); ax.set_xticks(W); ax.set_xticklabels(W); ax.set_ylim(0, 1.02)
ax.axvline(512, color="#bbbbbb", lw=1, ls="--"); ax.text(512, 0.04, " w=512", color="#666666", fontsize=8)
ax.set_xlabel("sliding-window width (hits)"); ax.set_ylabel("tracks fully connected through window")
ax.set_title("Full detector (pixel + strips), 20 events, ~39k hits, truth-emulated filter", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_full_detector.png", dpi=160)
