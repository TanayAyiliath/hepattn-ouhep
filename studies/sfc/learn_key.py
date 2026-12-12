"""Learned sort key, version 1 ("regress the ordering"): a small windowed-attention net
(phi order, block 128) regresses each hit's TRACK eta (removes the vertex-z0 smear of the
hit eta). The predicted eta then replaces hit eta in the eta-band key. Evaluate with the
no-training locality metrics on held-out events vs hit-eta bands and the truth-z0 oracle.

This is not circular in the bad sense: the regressor only needs local context (a few hits
of the same track nearby in phi), and it runs once, cheaply, before the main encoder.
"""

import glob
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from events import load_sample_parquet
from metrics import gaps, key_band, score, score_union
from train import BlockAttn, augment, featurise

torch.set_num_threads(int(os.environ.get("NT", "4")))
ROOT = "/home/user/sfcdata"


class Reg(nn.Module):
    def __init__(self, d=64, layers=3, block=128):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(7, d), nn.GELU(), nn.Linear(d, d))
        self.mix = nn.ModuleList(BlockAttn(d, 4, block, shift=i % 2 == 1) for i in range(layers))
        self.ln = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.ff = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(layers))
        self.head = nn.Linear(d, 1)

    def forward(self, x, perm):
        h = self.emb(x)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(len(perm))
        for mix, ln, ff in zip(self.mix, self.ln, self.ff):
            h = h + mix(ln(h)[perm])[inv]
            h = h + ff(h)
        return self.head(h).squeeze(-1)  # predicted (track eta - hit eta)


def batch(ev):
    x = featurise(ev)
    perm = torch.from_numpy(np.argsort(ev.phi.to_numpy(), kind="stable"))
    v = torch.from_numpy((ev.particle_id != 0).to_numpy())
    y = torch.from_numpy((ev.peta.fillna(0) - ev.eta).to_numpy().astype(np.float32))
    return x, perm, v, y


def main():
    ids = sorted(int(p.split("/")[-1][5:14]) for p in glob.glob(f"{ROOT}/f3_filtered/*.parquet"))
    evs = {i: load_sample_parquet(ROOT, i) for i in ids}
    tr, te = ids[:36], ids[-9:]
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    net = Reg()
    epochs = 20
    opt = torch.optim.AdamW(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * len(tr))
    for ep in range(epochs):
        tot = 0
        for i in rng.permutation(tr):
            x, perm, v, y = batch(augment(evs[i], rng))
            loss = F.smooth_l1_loss(net(x, perm)[v], y[v], beta=0.02)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        print(f"ep {ep} loss {tot / len(tr):.5f}", flush=True)
    net.eval()
    res = {}
    G = {}
    with torch.no_grad():
        for i in te:
            ev = evs[i]
            x, perm, v, y = batch(ev)
            d = net(x, perm).numpy()
            ev = ev.assign(eta_pred=ev.eta + d)
            r = (ev.eta_pred - ev.peta)[ev.particle_id != 0]
            r0 = (ev.eta - ev.peta)[ev.particle_id != 0]
            res.setdefault("resid_hit_eta_MAD", []).append(float((r0 - r0.median()).abs().median()))
            res.setdefault("resid_pred_eta_MAD", []).append(float((r - r.median()).abs().median()))
            res.setdefault("resid_hit_eta_q90", []).append(float(r0.abs().quantile(0.9)))
            res.setdefault("resid_pred_eta_q90", []).append(float(r.abs().quantile(0.9)))
            z0 = ev.pvz.fillna(0).to_numpy()
            eta0 = np.arcsinh((ev.z.to_numpy() - z0) / ev.r.to_numpy())
            keys = {}
            for w in (0.1, 0.2, 0.5):
                for sh in (0, 0.5):
                    keys[f"hit_band{w}_sh{sh}"] = key_band(ev, w, eta=ev.eta.to_numpy() + sh * w)
                    keys[f"pred_band{w}_sh{sh}"] = key_band(ev, w, eta=ev.eta_pred.to_numpy() + sh * w)
                    keys[f"z0oracle_band{w}_sh{sh}"] = key_band(ev, w, eta=eta0 + sh * w)
            keys["phi"] = ev.phi.to_numpy()
            for k, kk in keys.items():
                G.setdefault(k, []).append(gaps(ev, kk))
    print({k: round(float(np.mean(v)), 4) for k, v in res.items()})
    G = {k: pd.concat(v, keys=range(len(v))).reset_index(level=0).assign(pid=lambda d: d.level_0 * 10**12 + d.pid) for k, v in G.items()}
    rows = {k: score(g)[0] for k, g in G.items()}
    for src in ("hit", "pred", "z0oracle"):
        for w in (0.1, 0.2, 0.5):
            rows[f"U:{src}_band{w} sh0+sh0.5"] = score_union([G[f"{src}_band{w}_sh0"], G[f"{src}_band{w}_sh0.5"]])[0]
    t = pd.DataFrame(rows).T
    pd.set_option("display.width", 250)
    print(t[[f"chain@{w}" for w in (16, 32, 64, 128, 512)] + ["gapmed", "gap90"]].sort_values("chain@16", ascending=False).round(3).to_string())
    t.to_csv("out_learned_key.csv")
    torch.save(net.state_dict(), "logs/eta_regressor.pt")
    json.dump({k: float(np.mean(v)) for k, v in res.items()}, open("out_learned_key_resid.json", "w"))


if __name__ == "__main__":
    main()
