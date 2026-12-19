"""Cost of the encoder's sort / unsort ops alone (no layers), bf16 activations, batch 1, CUDA events.
    python sortcost.py OUT.csv [N_HITS ...]
single : what Encoder.forward / MambaEncoder.forward do once: stable argsort of an fp32 key, gather x (+ kv mask),
         argsort of the indices, gather back.
multi  : what _forward_multi_order does: one stable argsort over (B, N, K=2), then per layer (8) gather + scatter
         (+ kv-mask gather for attention).  extra = multi - single (the per-layer re-serialisation cost).
Median of 200 reps after 20 warm-up, dim 256, 8 layers.
"""
import csv, statistics, sys
import torch

out = sys.argv[1]; sizes = [int(x) for x in sys.argv[2:]] or [8000, 12000, 17000]
dev, L, dim, K = "cuda", 8, 256, 2


def t(fn, reps=200, warm=20):
    ts = []
    for i in range(warm + reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        if i >= warm:
            ts.append(s.elapsed_time(e))
    return statistics.median(ts)


rows = []
for n in sizes:
    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.randn(1, n, dim, device=dev, generator=g).bfloat16()
    kv = torch.ones(1, n, dtype=torch.bool, device=dev)
    key1 = torch.rand(1, n, device=dev, generator=g)
    keyk = torch.rand(1, n, K, device=dev, generator=g)

    def single():
        idx = torch.argsort(key1, dim=-1, stable=True)
        xs = torch.gather(x, -2, idx.unsqueeze(-1).expand_as(x)); torch.gather(kv, -1, idx)
        un = torch.argsort(idx, dim=-1)
        return torch.gather(xs, -2, un.unsqueeze(-1).expand_as(xs))

    def multi():
        idx = torch.argsort(keyk.float(), dim=-2, stable=True)
        y = x
        for i in range(L):
            ii = idx[..., i % K]
            xs = torch.gather(y, -2, ii.unsqueeze(-1).expand_as(y)); torch.gather(kv, -1, ii)
            y = torch.empty_like(xs).scatter_(-2, ii.unsqueeze(-1).expand_as(xs), xs)
        return y

    r = {"n_hits": n, "single_ms": t(single), "multi_ms": t(multi)}
    r["extra_ms"] = r["multi_ms"] - r["single_ms"]
    rows.append(r); print(f"[sortcost] {r}", flush=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
