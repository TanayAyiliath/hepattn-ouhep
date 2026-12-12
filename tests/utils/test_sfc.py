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


def _enc(windowed):
    if windowed:
        return Encoder(num_layers=2, dim=64, attn_type="flash", window_size=4, window_wrap=True).cuda().half().eval()
    return Encoder(num_layers=2, dim=16, attn_type="torch").eval()


@pytest.mark.parametrize("windowed", [False, pytest.param(True, marks=[pytest.mark.gpu, pytest.mark.skipif(not HAS_GPU, reason="needs GPU")])])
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
