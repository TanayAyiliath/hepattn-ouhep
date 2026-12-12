"""Small CPU metric-learning tracker to test whether hit ordering changes learning.

hits -> MLP embed -> L layers of block-local attention (or a bidirectional diagonal
linear recurrence, "ssm") over the serialised sequence -> 12-d embedding per hit.
Loss: contrastive hinge on same-track pairs vs hard negatives. Eval: DBSCAN in embedding
space, double-majority efficiency (eff_dm) and fake rate on held-out events.

Usage: python train.py --order phi --block 128 [--mixer attn|ssm] [--epochs 12]
--order accepts a comma list; layer i uses order i % len (multi-order, PTv3 style).
"""

import argparse
import glob
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cluster import DBSCAN
from torch import nn

from events import load_sample_parquet
from metrics import key_band, key_sfc

import os
torch.set_num_threads(int(os.environ.get("NT", "4")))
ROOT = "/home/user/sfcdata"


def order_key(df, name):
    if name == "phi":
        return df.phi.to_numpy()
    if name == "eta":
        return df.eta.to_numpy()
    if name == "random":
        return np.random.default_rng(0).random(len(df))
    if name.startswith("band"):  # bandW or bandW_sh  (half-band shift)
        w = float(name[4:].split("_")[0])
        if name.endswith("_sh"):  # half-band eta shift + phi rotated by pi (as hepattn.utils.sfc)
            phi = np.remainder(df.phi.to_numpy() + 2 * math.pi, 2 * math.pi) - math.pi
            return key_band(df, w, eta=df.eta.to_numpy() + 0.5 * w, phi=phi)
        return key_band(df, w)
    if name == "oracle":  # upper bound: truth-grouped order (neighbours are same-track hits)
        from metrics import key_oracle
        return key_oracle(df)
    if name.startswith("hilbert"):
        return key_sfc(df, curve="hilbert", bits=7)
    raise ValueError(name)


def featurise(df):
    x = np.stack([df.x, df.y, df.z * 0.3, df.r * 5, df.eta / 2, np.cos(df.phi), np.sin(df.phi)], 1).astype(np.float32)
    return torch.from_numpy(x)


def prepare(ev, orders):
    perms = [torch.from_numpy(np.argsort(order_key(ev, o), kind="stable")) for o in orders]
    return {"x": featurise(ev), "pid": torch.from_numpy(ev.particle_id.to_numpy().astype(np.int64)),
            "pt": ev.pt.to_numpy(), "perms": perms}


def augment(ev, rng):
    ev = ev.copy()
    a = rng.uniform(-math.pi, math.pi)
    c, s = math.cos(a), math.sin(a)
    ev["x"], ev["y"] = c * ev.x - s * ev.y, s * ev.x + c * ev.y
    ev["phi"] = np.arctan2(ev.y, ev.x)
    if "pphi" in ev:
        ev["pphi"] = np.remainder(ev.pphi + a + math.pi, 2 * math.pi) - math.pi
    if rng.random() < 0.5:  # z flip: flip truth too (bug fix 12-12: peta/pvz were not flipped)
        ev["z"], ev["eta"] = -ev.z, -ev.eta
        if "peta" in ev:
            ev["peta"], ev["pvz"] = -ev.peta, -ev.pvz
    return ev


class BlockAttn(nn.Module):
    """Attention inside blocks of size B; alternate layers shift blocks by B/2 (Swin/PTv3)."""

    def __init__(self, d, heads, block, shift):
        super().__init__()
        self.qkv, self.o, self.h, self.B, self.shift = nn.Linear(d, 3 * d), nn.Linear(d, d), heads, block, shift

    def forward(self, x):  # x: (N, d) in sequence order
        n, d = x.shape
        B = self.B
        if self.shift:
            x = torch.roll(x, B // 2, 0)
        pad = (-n) % B
        xp = F.pad(x, (0, 0, 0, pad))
        q, k, v = self.qkv(xp).view(-1, B, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        mask = torch.ones(xp.shape[0], dtype=torch.bool)
        mask[n:] = False
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.view(-1, 1, 1, B))
        y = self.o(y.transpose(1, 2).reshape(-1, d))[:n]
        if self.shift:
            y = torch.roll(y, -(B // 2), 0)
        return y


class BiDiagRecurrence(nn.Module):
    """Bidirectional diagonal linear recurrence h_t = a*h_{t-1} + u_t (per channel a in (0,1)),
    computed as an FFT convolution with kernel a^k. A cheap SSM proxy (S4D/LRU-like, no
    input-dependent selectivity), cyclic so the sequence wraps like hepattn's phi window."""

    def __init__(self, d):
        super().__init__()
        self.inp, self.o = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        # decay lengths log-spaced 1..1000 hits
        self.log_tau = nn.Parameter(torch.log(torch.logspace(0, 3, d)).repeat(2))

    def forward(self, x):
        n, d = x.shape
        u = self.inp(x)  # (n, 2d): first d forward, second d backward
        u = torch.cat([u[:, :d], u[:, d:].flip(0)], 1)
        a = torch.exp(-1.0 / torch.exp(self.log_tau))  # (2d,)
        k = a.unsqueeze(0) ** torch.arange(n, dtype=x.dtype).unsqueeze(1)  # (n, 2d)
        L = 2 * n
        y = torch.fft.irfft(torch.fft.rfft(u, L, dim=0) * torch.fft.rfft(k, L, dim=0), L, dim=0)[:n]
        y = torch.cat([y[:, :d], y[:, d:].flip(0)], 1) * (1 - a)
        return self.o(y)


class SeqConv(nn.Module):
    """Depthwise conv over the serialised sequence (like Mamba's short conv1d), kernel k, cyclic."""

    def __init__(self, d, k=9):
        super().__init__()
        self.k = k
        self.dw = nn.Conv1d(d, d, k, groups=d)
        self.pw = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):  # (n, d)
        h = x.T.unsqueeze(0)
        h = F.pad(h, (self.k // 2, self.k // 2), mode="circular")
        return self.pw(self.dw(h)[0].T)


class Net(nn.Module):
    def __init__(self, n_orders, mixer="attn", d=64, layers=4, block=128, out=12):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(7, d), nn.GELU(), nn.Linear(d, d))
        self.n_orders = n_orders
        if mixer == "attn":
            self.mix = nn.ModuleList(BlockAttn(d, 4, block, shift=(i % 2 == 1)) for i in range(layers))
        elif mixer == "conv":
            self.mix = nn.ModuleList(SeqConv(d) for _ in range(layers))
        elif mixer == "ssm":
            self.mix = nn.ModuleList(BiDiagRecurrence(d) for _ in range(layers))
        else:  # "none": per-hit MLP only
            self.mix = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        self.mixer = mixer
        self.ff = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(layers))
        self.ln = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.head = nn.Linear(d, out)
        # learned order indicator (PointMamba-style) added before each layer
        self.order_tok = nn.Parameter(torch.zeros(n_orders, d))

    def forward(self, x, perms):
        h = self.emb(x)
        for i, (mix, ff, ln) in enumerate(zip(self.mix, self.ff, self.ln)):
            p = perms[i % len(perms)]
            z = ln(h + self.order_tok[i % len(perms)])
            if self.mixer == "none":
                h = h + mix(z)
            else:
                inv = torch.empty_like(p)
                inv[p] = torch.arange(len(p))
                h = h + mix(z[p])[inv]
            h = h + ff(h)
        return F.normalize(self.head(h), dim=-1)


def pairs(pid, x, rng, n_neg=4):
    """Positive: same-track pairs (all within track, sampled). Negatives: nearby hits in
    (eta, phi) (hard) + random."""
    idx = torch.nonzero(pid != 0).squeeze(1)
    p = pid[idx]
    o = torch.argsort(p, stable=True)
    idx, p = idx[o], p[o]
    same = p[1:] == p[:-1]
    pos = torch.stack([idx[:-1][same], idx[1:][same]], 1)
    same2 = p[2:] == p[:-2]
    pos = torch.cat([pos, torch.stack([idx[:-2][same2], idx[2:][same2]], 1)])
    n = len(pid)
    a = torch.randint(0, n, (len(pos) * n_neg,))
    # hard negatives: partner close in phi order (offset 1..30)
    phi_rank = torch.argsort(torch.argsort(torch.atan2(x[:, 6], x[:, 5])))
    by_rank = torch.argsort(phi_rank)
    off = torch.randint(1, 30, (len(a),))
    b = by_rank[(phi_rank[a] + off) % n]
    b2 = torch.randint(0, n, (len(a),))
    neg = torch.cat([torch.stack([a, b], 1), torch.stack([a, b2], 1)])
    neg = neg[(pid[neg[:, 0]] != pid[neg[:, 1]]) | (pid[neg[:, 0]] == 0)]
    return pos, neg


def loss_fn(e, pos, neg, margin=0.5):
    dp = (e[pos[:, 0]] - e[pos[:, 1]]).pow(2).sum(1)
    dn = (e[neg[:, 0]] - e[neg[:, 1]]).pow(2).sum(1).clamp_min(1e-9).sqrt()
    return dp.mean() + F.relu(margin - dn).pow(2).mean()


def evaluate(e, pid, pt, eps):
    lab = DBSCAN(eps=eps, min_samples=2).fit_predict(e)
    df = pd.DataFrame({"c": lab, "p": pid, "pt": pt})
    # cluster majority
    cl = df[df.c >= 0].groupby("c").p.agg(lambda s: s.value_counts().index[0]).rename("maj")
    csize = df[df.c >= 0].groupby("c").size().rename("cs")
    nmaj = df[df.c >= 0].groupby("c").apply(lambda g: (g.p == g.p.value_counts().index[0]).sum(), include_groups=False).rename("nm")
    cdf = pd.concat([cl, csize, nmaj], axis=1)
    tsize = df[df.p != 0].groupby("p").size()
    cdf["tsize"] = cdf.maj.map(tsize).fillna(0)
    cdf["dm"] = (cdf.maj != 0) & (cdf.nm / cdf.cs > 0.5) & (cdf.nm / cdf.tsize.clip(lower=1) > 0.5)
    matched = set(cdf[cdf.dm].maj)
    tr = df[df.p != 0].groupby("p").pt.first()
    eff = tr.index.isin(list(matched))
    fake = 1 - cdf.dm.mean() if len(cdf) else 1.0
    bins = pd.cut(tr, [0.6, 1, 2, 4, 1e9])
    return float(eff.mean()), float(fake), pd.Series(eff, index=tr.index).groupby(bins, observed=False).mean().round(3).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default="phi")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--mixer", default="attn")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_train", type=int, default=36)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--task", default="cluster", help="cluster (metric learning + DBSCAN) or qpt (per-hit q/pT regression)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    orders = a.order.split(",")
    ids = sorted(int(p.split("/")[-1][5:14]) for p in glob.glob(f"{ROOT}/f3_filtered/*.parquet"))
    evs = {i: load_sample_parquet(ROOT, i) for i in ids}
    tr_ids, te_ids = ids[: a.n_train], ids[-9:]
    test = [prepare(evs[i], orders) for i in te_ids]
    if a.task in TARGETS:
        return run_qpt(a, orders, evs, tr_ids, te_ids, rng)
    net = Net(len(orders), a.mixer, layers=a.layers, block=a.block)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    steps = a.epochs * len(tr_ids)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    t0 = time.time()
    hist = []
    for ep in range(a.epochs):
        net.train()
        tot = 0
        for i in rng.permutation(tr_ids):
            b = prepare(augment(evs[i], rng), orders)
            e = net(b["x"], b["perms"])
            pos, neg = pairs(b["pid"], b["x"], rng)
            loss = loss_fn(e, pos, neg)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        net.eval()
        with torch.no_grad():
            vl = np.mean([loss_fn(net(b["x"], b["perms"]), *pairs(b["pid"], b["x"], rng)).item() for b in test])
        hist.append((ep, tot / len(tr_ids), vl))
        print(f"ep {ep} train {tot / len(tr_ids):.4f} val {vl:.4f} t {time.time() - t0:.0f}s", flush=True)
    net.eval()
    res = {}
    with torch.no_grad():
        embs = [net(b["x"], b["perms"]).numpy() for b in test]
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        r = [evaluate(e, b["pid"].numpy(), b["pt"], eps) for e, b in zip(embs, test)]
        res[eps] = (np.mean([x[0] for x in r]), np.mean([x[1] for x in r]), np.nanmean([x[2] for x in r], 0).round(3).tolist())
    best = max(res, key=lambda k: res[k][0] - res[k][1])
    out = {"order": a.order, "block": a.block, "mixer": a.mixer, "layers": a.layers, "seed": a.seed, "epochs": a.epochs,
           "val_loss": hist[-1][2], "eps": best, "eff_dm": res[best][0], "fake": res[best][1], "eff_by_pt[0.6,1,2,4,inf]": res[best][2],
           "all_eps": {str(k): v for k, v in res.items()}, "time_s": time.time() - t0, "hist": hist}
    print(json.dumps({k: v for k, v in out.items() if k != "hist"}))
    with open("results.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")


def qpt_target(ev):
    """q/pT of the hit's particle (1/GeV), 0 for noise; plus a validity mask."""
    v = (ev.particle_id != 0).to_numpy()
    y = np.where(v, ev.q.fillna(0) / ev.pt.fillna(1), 0).astype(np.float32)
    return torch.from_numpy(y), torch.from_numpy(v)


def deta_target(ev):
    """(track eta - hit eta) x 10. A single hit cannot know its vertex z0, so it cannot remove the
    z0 smear of its eta (median 0.02, q90 0.1); seeing >= 1 other hit of the track (a line in r-z)
    can. Error after training measures how well the encoder gathers same-track context."""
    v = (ev.particle_id != 0).to_numpy()
    y = np.where(v, (ev.peta.fillna(0) - ev.eta) * 10, 0).astype(np.float32)
    return torch.from_numpy(y), torch.from_numpy(v)


TARGETS = {"qpt": qpt_target, "deta": deta_target}


def run_qpt(a, orders, evs, tr_ids, te_ids, rng):
    """Probe: a single hit cannot know its track's curvature; the encoder must gather the other
    hits of the track inside its window/recurrence. Lower error = better context = better order."""
    net = Net(len(orders), a.mixer, layers=a.layers, block=a.block, out=1)
    net.head = nn.Linear(64, 1)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tr_ids))

    def predict(b):
        h = net.emb(b["x"])
        for i, (mix, ff, ln) in enumerate(zip(net.mix, net.ff, net.ln)):
            p = b["perms"][i % len(b["perms"])]
            z = ln(h + net.order_tok[i % len(b["perms"])])
            if net.mixer == "none":
                h = h + mix(z)
            else:
                inv = torch.empty_like(p)
                inv[p] = torch.arange(len(p))
                h = h + mix(z[p])[inv]
            h = h + ff(h)
        return net.head(h).squeeze(-1)

    t0 = time.time()
    test = []
    for i in te_ids:
        b = prepare(evs[i], orders)
        b["y"], b["v"] = TARGETS[a.task](evs[i])
        test.append(b)
    hist = []
    for ep in range(a.epochs):
        net.train()
        tot = 0
        for i in rng.permutation(tr_ids):
            ev = augment(evs[i], rng)
            b = prepare(ev, orders)
            y, v = TARGETS[a.task](ev)
            loss = F.smooth_l1_loss(predict(b)[v], y[v], beta=0.1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        net.eval()
        with torch.no_grad():
            vl = np.mean([F.smooth_l1_loss(predict(b)[b["v"]], b["y"][b["v"]], beta=0.1).item() for b in test])
        hist.append((ep, tot / len(tr_ids), vl))
        print(f"ep {ep} train {tot / len(tr_ids):.4f} val {vl:.4f} t {time.time() - t0:.0f}s", flush=True)
    with torch.no_grad():
        err, pts, sgn = [], [], []
        for b in test:
            p = predict(b)[b["v"]].numpy()
            y = b["y"][b["v"]].numpy()
            err.append(np.abs(p - y))
            sgn.append(np.sign(p) == np.sign(y))
            pts.append(b["pt"][b["v"].numpy()])
    err, pts, sgn = np.concatenate(err), np.concatenate(pts), np.concatenate(sgn)
    bins = pd.cut(pts, [0.6, 1, 2, 4, 1e9])
    by = pd.DataFrame({"e": err, "s": sgn, "b": bins}).groupby("b", observed=False)
    out = {"task": a.task, "order": a.order, "block": a.block, "mixer": a.mixer, "layers": a.layers, "seed": a.seed, "epochs": a.epochs,
           "val_loss": hist[-1][2], "qpt_MAE": float(err.mean()), "qpt_medAE": float(np.median(err)), "charge_acc": float(sgn.mean()),
           "MAE_by_pt[0.6,1,2,4,inf]": by.e.mean().round(4).tolist(), "chargeacc_by_pt": by.s.mean().round(3).tolist(),
           "time_s": time.time() - t0, "hist": hist}
    print(json.dumps({k: v for k, v in out.items() if k != "hist"}))
    with open(f"results_{a.task}.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
