"""Space-filling-curve (SFC) sort keys for hit serialisation.

All functions take float tensors of per-hit coordinates and return an int64 key
(or a float key for the simple orders). Sorting hits by the key gives the
serialisation. Keys are vectorised and work on CPU or GPU, any leading batch dims.

Coordinates used: eta in [-eta_max, eta_max], phi in [-pi, pi). phi is periodic.
"""

import math

import torch
from torch import Tensor


def _quantise(x: Tensor, lo: float, hi: float, n: int) -> Tensor:
    """Map x in [lo, hi] to integer cells 0..n-1."""
    q = ((x - lo) / (hi - lo) * n).floor().long()
    return q.clamp_(0, n - 1)


def hilbert_index(ix: Tensor, iy: Tensor, bits: int) -> Tensor:
    """Hilbert index of integer cell coords (ix, iy) in a 2^bits x 2^bits grid.

    Curve starts at (0, 0) and ends at (n-1, 0): with x = phi the two ends sit on
    either side of the phi seam, so a cyclic (wrapped) sequence closes there.
    """
    n = 1 << bits
    x, y = ix.clone(), iy.clone()
    d = torch.zeros_like(x)
    s = n >> 1
    while s > 0:
        rx = ((x & s) > 0).long()
        ry = ((y & s) > 0).long()
        d += s * s * ((3 * rx) ^ ry)
        # rotate quadrant
        flip = (ry == 0) & (rx == 1)
        x = torch.where(flip, n - 1 - x, x)
        y = torch.where(flip, n - 1 - y, y)
        swap = ry == 0
        x, y = torch.where(swap, y, x), torch.where(swap, x, y)
        s >>= 1
    return d


def zorder_index(ix: Tensor, iy: Tensor, bits: int) -> Tensor:
    """Morton (Z-order) index: interleave bits of ix (even) and iy (odd)."""
    d = torch.zeros_like(ix)
    for b in range(bits):
        d |= ((ix >> b) & 1) << (2 * b)
        d |= ((iy >> b) & 1) << (2 * b + 1)
    return d


def sfc_key(
    eta: Tensor,
    phi: Tensor,
    curve: str = "hilbert",
    bits: int = 7,
    eta_max: float = 4.0,
    n_strips: int = 1,
    phi_shift: float = 0.0,
    transpose: bool = False,
    r: Tensor | None = None,
) -> Tensor:
    """Sort key from a 2D curve over (eta, phi).

    n_strips: split eta into this many strips, each its own square curve (anisotropic
        resolution: finer in eta than phi). Strips are visited in eta order.
    phi_shift: rotate phi before binning (moves the curve seams, for multi-order use).
    transpose: swap the roles of eta and phi inside each square.
    r: optional tie-break inside a cell (sort inner to outer). Adds 12 low bits.
    """
    phi = torch.remainder(phi + phi_shift + math.pi, 2 * math.pi) - math.pi
    n = 1 << bits
    strip_w = 2 * eta_max / n_strips
    strip = _quantise(eta, -eta_max, eta_max, n_strips)
    eta_in = eta - (-eta_max + strip * strip_w)  # position inside strip, [0, strip_w)
    ix = _quantise(phi, -math.pi, math.pi, n)
    iy = _quantise(eta_in, 0.0, strip_w, n)
    if transpose:
        ix, iy = iy, ix
    if curve == "hilbert":
        d = hilbert_index(ix, iy, bits)
    elif curve == "zorder":
        d = zorder_index(ix, iy, bits)
    elif curve == "raster":  # phi-major inside the strip: eta band then phi
        d = iy * n + ix
    else:
        raise ValueError(curve)
    key = strip * (n * n) + d
    if r is not None:
        rq = _quantise(r, 0.0, float(r.max().item()) + 1e-6, 4096)
        key = key * 4096 + rq
    return key


def curvature_phi(phi: Tensor, r: Tensor, qopt: float, b_field: float = 2.0) -> Tensor:
    """phi at the origin of a helix through (r, phi) with charge/pT = qopt [1/GeV], r in m."""
    arg = (0.15 * b_field * r * qopt).clamp(-1.0, 1.0)
    return torch.remainder(phi + torch.asin(arg) + math.pi, 2 * math.pi) - math.pi


def band_key(
    eta: Tensor, phi: Tensor, width: float = 0.5, shift: float = 0.0, eta_max: float = 4.0, snake: bool = True, phi_rot: float = 0.0
) -> Tensor:
    """Eta-band ("anisotropic raster") key: hits are grouped into eta bands of `width`, and
    ordered by phi inside each band. `shift` (in units of the band width) offsets the band
    edges, so two orders with shift 0 and 0.5 cover each other's band edges. With `snake`,
    odd bands run in -phi so consecutive bands join. `phi_rot` rotates phi first, which moves the
    phi = +-pi seam inside each band (use pi for the shifted partner order). Returns a float64 key.

    Motivation (study in studies/sfc): pixel tracks are short in phi but smeared in hit eta by the
    vertex z spread, so a curve that is fine in eta and long in phi keeps a track's hits together.
    """
    eta = eta.double() + shift * width + eta_max
    phi = torch.remainder(phi.double() + phi_rot + math.pi, 2 * math.pi) - math.pi
    band = torch.floor(eta / width)
    p = (phi + math.pi) / (2 * math.pi)
    if snake:
        p = torch.where(torch.remainder(band, 2) == 1, 1 - p, p)
    return band * 2 + p


def sfc_field(name: str, eta: Tensor, phi: Tensor, r: Tensor | None = None) -> Tensor:
    """Compute a named SFC sort field. Names (as used in data configs):
    sfc_band<W>[_sh]   eta-band key, band width W with 'p' for the decimal point (sfc_band0p5),
                       _sh = half-band eta shift and phi rotated by pi (pair it with the unshifted one
                       in a multi-order encoder: the pair covers both band edges and the phi seam)
                       _cp1 / _cm1 / _cp0p5 ...: phi corrected to the origin for a q/pT hypothesis of
                       +1 / -1 / +0.5 per GeV (needs r in metres). Useful for the full detector (strips),
                       where low-pT tracks drift ~0.3/pT rad in phi.
    sfc_hilbert<B>     isotropic Hilbert curve over (eta, phi) with 2^B cells per side
    sfc_zorder<B>      Z-order curve over (eta, phi)
    """
    body = name.removeprefix("sfc_")
    if body.startswith("band"):
        w, *opts = body[4:].split("_")
        is_sh = "sh" in opts
        curv = [o for o in opts if o.startswith("c")]
        if curv:  # curvature-corrected phi for a q/pT hypothesis, e.g. _cp1 (+1/GeV), _cm0p5 (-0.5/GeV)
            assert r is not None, "curvature-corrected SFC keys need r (in metres)"
            c = curv[0][1:]
            qopt = (-1 if c[0] == "m" else 1) * float(c[1:].replace("p", "."))
            phi = curvature_phi(phi, r, qopt)
        return band_key(eta, phi, float(w.replace("p", ".")), shift=0.5 if is_sh else 0.0, phi_rot=math.pi if is_sh else 0.0)
    if body.startswith("hilbert"):
        return sfc_key(eta, phi, curve="hilbert", bits=int(body[7:] or 7)).double()
    if body.startswith("zorder"):
        return sfc_key(eta, phi, curve="zorder", bits=int(body[6:] or 7)).double()
    raise ValueError(f"Unknown SFC field {name}")


ORDERINGS = ("phi", "eta", "hilbert", "zorder", "raster")


def hit_sort_key(eta: Tensor, phi: Tensor, r: Tensor | None, ordering: str, **kw) -> Tensor:
    """Single entry point used by the data loader. Returns a float key safe for argsort."""
    if ordering == "phi":
        return phi
    if ordering == "eta":
        return eta
    return sfc_key(eta, phi, curve=ordering, r=r, **kw).double()
