"""Crowd-shuffle test: locally scramble the encoder's hit order at inference time (no retraining).

Used to test whether Mamba's dense-region gain comes from reading hits in a meaningful sequence
(next-steps report, Section 3.1, explanation A). Windowed attention is almost invariant to a local
reorder (only window edges move), so it is the control.

The encoder sorts hits by a key (phi). We return a new key whose stable argsort gives the phi order
with hits permuted inside blocks of ``block`` consecutive positions. Which blocks are permuted:
  - "all":    every block
  - "dense":  blocks whose mean local hit density is in the top ``dense_frac`` of the event
  - "sparse": the same NUMBER of blocks as "dense", drawn at random from the other blocks (control)
  - "none":   no change (identity, for checks)
"""

import torch
from torch import Tensor

MODES = ("none", "all", "dense", "sparse")


def phi_order_density(phi_sorted: Tensor, eta_sorted: Tensor, dphi: float, deta: float, reach: int) -> Tensor:
    """Per-hit count of other hits within |dphi| and |deta|, looking at most ``reach`` places either side in phi order.

    Inputs are 1-D, already in phi order. Circular in phi.
    """
    n = phi_sorted.numel()
    count = torch.zeros(n, dtype=torch.int32, device=phi_sorted.device)
    two_pi = 2 * torch.pi
    # at most (n - 1) // 2 places each side, so no neighbour is counted twice on a short circular list
    for s in range(1, min(reach, (n - 1) // 2) + 1):
        for sh in (s, -s):
            p = torch.roll(phi_sorted, sh)
            e = torch.roll(eta_sorted, sh)
            d = torch.remainder(phi_sorted - p + torch.pi, two_pi) - torch.pi
            count += ((d.abs() < dphi) & ((eta_sorted - e).abs() < deta)).int()
    return count


def shuffled_sort_key(
    key: Tensor,
    eta: Tensor | None = None,
    mode: str = "all",
    block: int = 16,
    dense_frac: float = 1 / 3,
    dphi: float = 0.01,
    deta: float = 0.05,
    reach: int = 64,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Return a key (same shape as ``key``: (B, N) or (N,)) whose stable argsort is the locally shuffled phi order.

    Padding is not handled: use with batch size 1 and all hits valid (our eval setting).

    Raises:
        ValueError: unknown mode, or dense/sparse mode without eta.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode}")
    squeeze = key.dim() == 1
    k2 = key.unsqueeze(0) if squeeze else key
    e2 = None if eta is None else (eta.unsqueeze(0) if squeeze else eta)
    out = torch.empty(k2.shape, dtype=torch.float32, device=key.device)
    for b in range(k2.shape[0]):
        out[b] = _one(k2[b], None if e2 is None else e2[b], mode, block, dense_frac, dphi, deta, reach, generator)
    return out.squeeze(0) if squeeze else out


def _one(key, eta, mode, block, dense_frac, dphi, deta, reach, gen) -> Tensor:
    n = key.numel()
    dev = key.device
    order = torch.argsort(key.float(), stable=True)  # same rule as the encoders
    nblk = (n + block - 1) // block
    blk_of_pos = torch.arange(n, device=dev) // block

    if mode == "none":
        chosen = torch.zeros(nblk, dtype=torch.bool, device=dev)
    elif mode == "all":
        chosen = torch.ones(nblk, dtype=torch.bool, device=dev)
    else:
        if eta is None:
            raise ValueError("eta is needed for dense/sparse modes")
        dens = phi_order_density(key.float()[order], eta.float()[order], dphi, deta, reach).float()
        blk_dens = torch.zeros(nblk, device=dev).index_add_(0, blk_of_pos, dens)
        blk_size = torch.bincount(blk_of_pos, minlength=nblk).float()
        blk_dens /= blk_size
        n_dense = max(1, round(dense_frac * nblk))
        rank = torch.argsort(blk_dens, descending=True, stable=True)
        dense = torch.zeros(nblk, dtype=torch.bool, device=dev)
        dense[rank[:n_dense]] = True
        if mode == "dense":
            chosen = dense
        else:
            others = torch.nonzero(~dense).squeeze(1)
            pick = others[torch.randperm(others.numel(), generator=gen, device="cpu")[:n_dense].to(dev)]
            chosen = torch.zeros(nblk, dtype=torch.bool, device=dev)
            chosen[pick] = True

    # position p in phi order -> new position: blocks keep their place, chosen blocks get a random inner permutation
    # float64 so that block index + inner fraction never ties (fp32 cannot resolve 1/n at block ~1000)
    r = torch.rand(n, generator=gen, device="cpu", dtype=torch.float64).to(dev)
    inner = torch.where(chosen[blk_of_pos], r, torch.arange(n, device=dev, dtype=torch.float64) / n)
    order_key = blk_of_pos.double() * 2.0 + inner  # inner in [0, 1): block order kept
    new_pos = torch.empty(n, dtype=torch.long, device=dev)
    new_pos[torch.argsort(order_key, stable=True)] = torch.arange(n, device=dev)
    # the returned key is the integer new position (exact in fp32 up to 2**24 hits)
    newkey = torch.empty(n, dtype=torch.float32, device=dev)
    newkey[order] = new_pos.float()
    return newkey


def displacement(key: Tensor, newkey: Tensor) -> Tensor:
    """|position change| of each hit between the phi order and the shuffled order (for logging)."""
    n = key.numel()
    p0 = torch.empty(n, dtype=torch.long)
    p1 = torch.empty(n, dtype=torch.long)
    p0[torch.argsort(key.float(), stable=True)] = torch.arange(n)
    p1[torch.argsort(newkey.float(), stable=True)] = torch.arange(n)
    return (p0 - p1).abs()
