import math

import pytest
import torch

from hepattn.models import Encoder
from hepattn.utils.sfc import band_key, hilbert_index, sfc_field, sfc_key, zorder_index


@pytest.mark.parametrize("bits", [1, 3, 5])
def test_hilbert_is_bijective_and_adjacent(bits):
    n = 1 << bits
    ix, iy = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    ix, iy = ix.flatten(), iy.flatten()
    d = hilbert_index(ix, iy, bits)
    assert len(d.unique()) == n * n
    o = torch.argsort(d)
    # consecutive cells along the curve are grid neighbours
    assert ((ix[o].diff().abs() + iy[o].diff().abs()) == 1).all()
    # ends sit at the two phi edges (x = phi), so a wrapped sequence closes across the phi seam
    assert (ix[o[0]].item(), iy[o[0]].item()) == (0, 0)
    assert (ix[o[-1]].item(), iy[o[-1]].item()) == (n - 1, 0)


def test_zorder_is_bijective():
    bits = 4
    n = 1 << bits
    ix, iy = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    assert len(zorder_index(ix.flatten(), iy.flatten(), bits).unique()) == n * n


def test_band_key_groups_eta_and_orders_phi():
    eta = torch.tensor([0.1, 0.2, 0.7, 0.6])
    phi = torch.tensor([1.0, -1.0, 0.5, -0.5])
    k = band_key(eta, phi, width=0.5, snake=False)
    o = torch.argsort(k).tolist()
    assert o == [1, 0, 3, 2]  # band 0 by phi, then band 1 by phi
    # snake reverses phi direction in odd bands
    k = band_key(eta, phi, width=0.5, snake=True)
    assert torch.argsort(k).tolist() == [1, 0, 2, 3]
    # shift moves band edges by half a band
    ks = band_key(torch.tensor([0.2, 0.3]), torch.zeros(2), width=0.5, shift=0.5)
    assert torch.floor(ks[0] / 2) != torch.floor(ks[1] / 2)


def test_sfc_field_names():
    eta, phi = torch.rand(100) * 8 - 4, torch.rand(100) * 2 * math.pi - math.pi
    for name in ["sfc_band0p5", "sfc_band0p5_sh", "sfc_band1p0", "sfc_hilbert7", "sfc_zorder6"]:
        k = sfc_field(name, eta, phi)
        assert k.shape == (100,)
        assert k.dtype == torch.float64
    assert torch.equal(sfc_field("sfc_hilbert7", eta, phi), sfc_key(eta, phi, bits=7).double())
    with pytest.raises(ValueError):
        sfc_field("sfc_peano", eta, phi)
    r = torch.rand(100)
    k0 = sfc_field("sfc_band0p5", eta, phi, r=r)
    kc = sfc_field("sfc_band0p5_cp1", eta, phi, r=r)
    km = sfc_field("sfc_band0p5_sh_cm0p5", eta, phi, r=r)
    assert not torch.equal(k0, kc)
    assert km.shape == (100,)


def test_curvature_phi_lines_up_a_helix():
    """Hits of a q/pT = +1 helix all map to the same phi0 under the matching hypothesis."""
    from hepattn.utils.sfc import curvature_phi

    r = torch.linspace(0.03, 1.0, 10, dtype=torch.float64)
    phi0, qopt = 0.3, 1.0
    phi = phi0 - torch.asin(0.15 * 2.0 * r * qopt)
    torch.testing.assert_close(curvature_phi(phi, r, qopt), torch.full_like(r, phi0))


HAS_GPU = torch.cuda.is_available()


def _enc(windowed, wrap=True):
    if windowed:
        return Encoder(num_layers=2, dim=64, attn_type="flash", window_size=4, window_wrap=wrap).cuda().half().eval()
    return Encoder(num_layers=2, dim=16, attn_type="torch").eval()


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_GPU, reason="needs GPU")
def test_multi_order_flash_no_wrap_matches_single_order():
    """Flash sliding window without wrap (the setting of the band / Hilbert runs): multi-order with two identical
    orders must equal the single-order path at every token."""
    torch.manual_seed(0)
    enc = _enc(True, wrap=False)
    x = torch.randn(1, 32, enc.dim, device="cuda", dtype=torch.half)
    key = torch.rand(1, 32, device="cuda")
    with torch.no_grad():
        y1 = enc(x, x_sort_value=key)
        y2 = enc(x, x_sort_value=torch.stack([key, key], -1))
    torch.testing.assert_close(y1, y2, rtol=2e-3, atol=2e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_GPU, reason="needs GPU")
def test_multi_order_flash_wrap_differs_only_at_the_seam():
    """With window_wrap the two paths differ by design near the sequence ends: the single-order path pads the wrapped
    copies once before all layers (the copies are then updated as separate tokens with truncated context), while the
    multi-order path re-wraps from the real tokens in every layer (an exact circular window). Layer 1 is identical, so
    with 2 layers only tokens within window/2 of either end (in sorted order) can differ."""
    torch.manual_seed(0)
    enc = _enc(True, wrap=True)
    n, h = 32, enc.window_size // 2
    x = torch.randn(1, n, enc.dim, device="cuda", dtype=torch.half)
    key = torch.rand(1, n, device="cuda")
    with torch.no_grad():
        y1 = enc(x, x_sort_value=key)
        y2 = enc(x, x_sort_value=torch.stack([key, key], -1))
    rank = torch.argsort(torch.argsort(key, dim=-1, stable=True), dim=-1)[0]  # position of each token in sorted order
    interior = (rank >= h) & (rank < n - h)
    torch.testing.assert_close(y1[:, interior], y2[:, interior], rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("windowed", [False])  # flash: see the two tests above (wrap changes the seam semantics)
def test_multi_order_encoder_matches_single_order(windowed):
    """With two identical orders, the multi-order path must equal the single-order path."""
    torch.manual_seed(0)
    enc = _enc(windowed)
    dev, dt = ("cuda", torch.half) if windowed else ("cpu", torch.float)
    x = torch.randn(1, 32, enc.dim, device=dev, dtype=dt)
    key = torch.rand(1, 32, device=dev)
    with torch.no_grad():
        y1 = enc(x, x_sort_value=key)
        y2 = enc(x, x_sort_value=torch.stack([key, key], -1))
    torch.testing.assert_close(y1, y2, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("windowed", [False, pytest.param(True, marks=[pytest.mark.gpu, pytest.mark.skipif(not HAS_GPU, reason="needs GPU")])])
def test_multi_order_encoder_is_permutation_equivariant(windowed):
    torch.manual_seed(0)
    enc = _enc(windowed)
    dev, dt = ("cuda", torch.half) if windowed else ("cpu", torch.float)
    x = torch.randn(1, 32, enc.dim, device=dev, dtype=dt)
    keys = torch.rand(1, 32, 2, device=dev)
    perm = torch.randperm(32, device=dev)
    with torch.no_grad():
        y = enc(x, x_sort_value=keys)
        yp = enc(x[:, perm], x_sort_value=keys[:, perm])
    torch.testing.assert_close(y[:, perm], yp, rtol=2e-3, atol=2e-3)


def _mamba_enc(wrap):
    pytest.importorskip("mamba_ssm")
    from hepattn.models.mamba_encoder import MambaEncoder

    return MambaEncoder(num_layers=2, dim=64, d_state=16, headdim=32, wrap=wrap, bidir_mode="split").cuda().eval()


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_GPU, reason="needs GPU")
@pytest.mark.parametrize("wrap", [0, 8])
def test_mamba_multi_order_matches_single_order(wrap):
    """MambaEncoder: two identical orders must give the single-order result."""
    torch.manual_seed(0)
    enc = _mamba_enc(wrap)
    x = torch.randn(1, 40, 64, device="cuda")
    key = torch.rand(1, 40, device="cuda")
    with torch.no_grad():
        y1 = enc(x, x_sort_value=key)
        y2 = enc(x, x_sort_value=torch.stack([key, key], -1))
        y3 = enc(x, x_sort_value=key.unsqueeze(-1))  # (B, N, 1) -> single-order path
    torch.testing.assert_close(y1, y2, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(y1, y3, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_GPU, reason="needs GPU")
def test_mamba_multi_order_is_permutation_equivariant_and_uses_both_orders():
    torch.manual_seed(0)
    enc = _mamba_enc(0)
    x = torch.randn(1, 40, 64, device="cuda")
    keys = torch.rand(1, 40, 2, device="cuda")
    perm = torch.randperm(40, device="cuda")
    with torch.no_grad():
        y = enc(x, x_sort_value=keys)
        yp = enc(x[:, perm], x_sort_value=keys[:, perm])
        y0 = enc(x, x_sort_value=keys[..., 0])
    torch.testing.assert_close(y[:, perm], yp, rtol=1e-4, atol=1e-4)
    assert not torch.allclose(y, y0, atol=1e-3)  # layer 1 really used the second order
