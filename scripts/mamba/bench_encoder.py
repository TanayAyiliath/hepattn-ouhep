"""Encoder-only timing and memory: Mamba vs the baseline windowed flash-attention encoder.

Usage (on a GPU node, mamba env python):
    python scripts/mamba/bench_encoder.py --sizes 20000 40000 60000 --out /scratch/tanay/mamba/M1/bench.json
Reports median ms over --iters runs after --warmup runs, for forward (no grad, eval) and forward+backward,
plus peak memory. Attention is measured eager and torch.compile'd (the baseline compiles its encoder).
"""

import argparse
import json
import statistics

import torch

from hepattn.models import Encoder
from hepattn.models.mamba_encoder import MambaEncoder

DIM = 256


# Mamba variants: kind -> (bidir_mode, use_mem_eff_path). "mamba" = the original (full, no fused path).
MAMBA_KINDS = {
    "mamba": ("full", False),
    "mamba_full": ("full", False),
    "mamba_full_memeff": ("full", True),
    "mamba_split": ("split", False),
    "mamba_split_memeff": ("split", True),
}


def build(kind):
    if kind in MAMBA_KINDS:
        mode, memeff = MAMBA_KINDS[kind]
        return MambaEncoder(num_layers=8, dim=DIM, dense_kwargs={"activation": "SwiGLU"}, d_state=64, headdim=64, bidirectional=True, wrap=256,
                            bidir_mode=mode, use_mem_eff_path=memeff)
    # Mirrors the encoder block of configs/tracking.yaml
    return Encoder(
        num_layers=8,
        dim=DIM,
        attn_type="flash",
        window_size=512,
        window_wrap=True,
        hybrid_norm=True,
        norm="CustomLayerNorm",
        dense_kwargs={"activation": "SwiGLU"},
        attn_kwargs={"bias": False},
    )


def timeit(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", default=[20000, 40000, 60000])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--kinds", nargs="+", default=["mamba", "attn_eager", "attn_compiled"],
                   help=f"any of {list(MAMBA_KINDS)} + attn_eager, attn_compiled")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    results = []
    for kind in a.kinds:
        torch.manual_seed(0)
        enc = build(kind if kind in MAMBA_KINDS else "attn").cuda()
        n_params = sum(p.numel() for p in enc.parameters())
        if kind == "attn_compiled":
            enc = torch.compile(enc, dynamic=True)
        for n in a.sizes:
            x = torch.randn(1, n, DIM, device="cuda")
            phi = torch.rand(1, n, device="cuda") * 2 * torch.pi - torch.pi

            def fwd():
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    enc(x, x_sort_value=phi)

            def fwd_bwd():
                xi = x.clone().requires_grad_(True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = enc(xi, x_sort_value=phi)
                y.float().mean().backward()

            row = {"kind": kind, "n_hits": n, "params": n_params}
            try:
                enc.eval()
                torch.cuda.reset_peak_memory_stats()
                row["fwd_ms"] = timeit(fwd, a.warmup, a.iters)
                row["fwd_peak_GB"] = torch.cuda.max_memory_allocated() / 1e9
                enc.train()
                torch.cuda.reset_peak_memory_stats()
                row["fwd_bwd_ms"] = timeit(fwd_bwd, a.warmup, a.iters)
                row["fwd_bwd_peak_GB"] = torch.cuda.max_memory_allocated() / 1e9
            except Exception as e:  # noqa: BLE001
                row["error"] = repr(e)[:300]
            print(json.dumps(row), flush=True)
            results.append(row)
        del enc
        torch.cuda.empty_cache()

    print(f"{'kind':20s} {'params':>9s} {'n_hits':>7s} {'fwd ms':>8s} {'fwd+bwd ms':>11s} {'peak GB':>8s}")
    for r in results:
        print(f"{r['kind']:20s} {r['params']:9d} {r['n_hits']:7d} {r.get('fwd_ms', float('nan')):8.2f} {r.get('fwd_bwd_ms', float('nan')):11.2f} {r.get('fwd_bwd_peak_GB', float('nan')):8.2f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
