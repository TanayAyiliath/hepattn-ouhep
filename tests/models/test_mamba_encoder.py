"""GPU tests for MambaEncoder. Run: pytest tests/models/test_mamba_encoder.py -v (needs CUDA + mamba_ssm)."""

import pytest
import torch

mamba_ssm = pytest.importorskip("mamba_ssm")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]

from hepattn.models.mamba_encoder import MambaEncoder, causal_conv1d_available  # noqa: E402

DIM = 256
DEV = "cuda"


# (bidir_mode, use_mem_eff_path). The fused path needs causal_conv1d; without it those variants are skipped.
NEEDS_CC1D = pytest.mark.skipif(not causal_conv1d_available(), reason="use_mem_eff_path=True needs causal_conv1d (not installed)")
VARIANTS = [
    pytest.param(("full", False), id="full-memeff0"),
    pytest.param(("full", True), id="full-memeff1", marks=NEEDS_CC1D),
    pytest.param(("split", False), id="split-memeff0"),
    pytest.param(("split", True), id="split-memeff1", marks=NEEDS_CC1D),
]


def make(num_layers=2, wrap=256, bidir_mode="full", use_mem_eff_path=False):
    torch.manual_seed(0)
    enc = MambaEncoder(num_layers=num_layers, dim=DIM, dense_kwargs={"activation": "SwiGLU"}, d_state=64, headdim=64, wrap=wrap,
                       bidir_mode=bidir_mode, use_mem_eff_path=use_mem_eff_path)
    return enc.to(DEV).eval()


def inputs(n=5000, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(1, n, DIM, generator=g).to(DEV)
    phi = (torch.rand(1, n, generator=g) * 2 * torch.pi - torch.pi).to(DEV)
    return x, phi


def test_unsort_sort_identity():
    """With zero layers the encoder is sort -> unsort, which must return the input exactly."""
    enc = make(num_layers=0)
    x, phi = inputs()
    assert torch.equal(enc(x, x_sort_value=phi), x)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("n", [100, 5000, 60000])
def test_shape_finite_backward(n, variant):
    enc = make(bidir_mode=variant[0], use_mem_eff_path=variant[1]).train()
    x, phi = inputs(n)
    x.requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = enc(x, x_sort_value=phi)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    y.float().pow(2).mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in enc.parameters() if p.grad is not None)


@pytest.mark.parametrize("variant", VARIANTS)
def test_permutation_equivariance(variant):
    """Shuffling hits (unique phi) must shuffle the output the same way: output depends only on phi order."""
    enc = make(bidir_mode=variant[0], use_mem_eff_path=variant[1])
    x, phi = inputs()
    perm = torch.randperm(x.shape[1], device=DEV)
    with torch.no_grad():
        y = enc(x, x_sort_value=phi)
        y_perm = enc(x[:, perm], x_sort_value=phi[:, perm])
    torch.testing.assert_close(y_perm, y[:, perm], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("variant", VARIANTS)
def test_all_true_mask_matches_no_mask(variant):
    enc = make(bidir_mode=variant[0], use_mem_eff_path=variant[1])
    x, phi = inputs()
    mask = torch.ones(x.shape[:2], dtype=torch.bool, device=DEV)
    with torch.no_grad():
        torch.testing.assert_close(enc(x, x_sort_value=phi, kv_mask=mask), enc(x, x_sort_value=phi))


def test_fp16_phi_tie_sensitivity():
    """Report (not assert) how much the output changes when tied hits arrive in a different order.
    fp32 phi has ~no ties; fp16 phi has many. Large changes here are why fp32 inputs are required."""
    enc = make()
    x, phi = inputs(20000)
    perm = torch.randperm(x.shape[1], device=DEV)
    with torch.no_grad():
        for key in (phi, phi.half()):
            n_ties = key.shape[1] - torch.unique(key).numel()
            y = enc(x, x_sort_value=key)
            y_perm = enc(x[:, perm], x_sort_value=key[:, perm])
            diff = (y_perm - y[:, perm]).abs().max().item()
            print(f"key {key.dtype}: ties={n_ties}, max|diff|={diff:.3e}")
    assert True


@pytest.mark.parametrize("variant", VARIANTS)
def test_mixed_lengths_one_process(variant):
    """Regression: lengths whose padded size has different divisibility by 16 in one process (as in training, where
    every event has a different hit count). Before the LEN_MULTIPLE padding, a Triton config autotuned for one
    integer specialization was reused for the other and failed with OutOfResources (shared memory) at 60000 hits."""
    enc = make(bidir_mode=variant[0], use_mem_eff_path=variant[1]).train()
    for n in (5000, 60000, 13331, 56789):
        x, phi = inputs(n, seed=n)
        x.requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = enc(x, x_sort_value=phi)
        y.float().pow(2).mean().backward()
        assert torch.isfinite(y).all()
        assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("use_mem_eff_path", [False, pytest.param(True, marks=NEEDS_CC1D)])
def test_split_channel_halves(use_mem_eff_path):
    """bidir_mode='split': output channels [:d/2] come only from the forward scan of input channels [:d/2], and
    [d/2:] only from the backward scan of [d/2:]. Perturbing one input half must leave the other output half unchanged."""
    from hepattn.models.mamba_encoder import BiMamba2

    torch.manual_seed(0)
    m = BiMamba2(DIM, d_state=64, headdim=64, wrap=256, bidir_mode="split", use_mem_eff_path=use_mem_eff_path).to(DEV).eval()
    x, _ = inputs(3000)
    h = DIM // 2
    with torch.no_grad():
        y = m(x)
        x_hi = x.clone(); x_hi[..., h:] += torch.randn_like(x_hi[..., h:])
        x_lo = x.clone(); x_lo[..., :h] += torch.randn_like(x_lo[..., :h])
        y_hi, y_lo = m(x_hi), m(x_lo)
    assert y.shape == x.shape
    assert torch.equal(y_hi[..., :h], y[..., :h]) and not torch.equal(y_hi[..., h:], y[..., h:])
    assert torch.equal(y_lo[..., h:], y[..., h:]) and not torch.equal(y_lo[..., :h], y[..., :h])


@pytest.mark.parametrize("use_mem_eff_path", [pytest.param(False, id="split-memeff0"), pytest.param(True, id="split-memeff1", marks=NEEDS_CC1D)])
def test_wrap0_no_wraparound(use_mem_eff_path):
    """wrap=0 (non-periodic key): the backward half at the last hit must not see the first hit (no wrap-around padding)."""
    from hepattn.models.mamba_encoder import BiMamba2

    torch.manual_seed(0)
    mix = BiMamba2(DIM, wrap=0, bidir_mode="split", use_mem_eff_path=use_mem_eff_path).to(DEV).eval()
    x = torch.randn(1, 37, DIM, device=DEV)  # 37 -> 11 hits of length padding
    x2 = x.clone()
    x2[:, 0] += 1.0
    with torch.no_grad():
        y, y2 = mix(x), mix(x2)
    half = DIM // 2
    assert y.shape == x.shape
    assert torch.equal(y[:, -1, half:], y2[:, -1, half:])  # backward scan: last hit sees only itself (+ zero padding)
    assert not torch.equal(y[:, -1, :half], y2[:, -1, :half])  # forward scan: last hit sees the first one


def test_bad_options_raise():
    from hepattn.models.mamba_encoder import BiMamba2

    with pytest.raises(ValueError, match="bidir_mode"):
        BiMamba2(DIM, bidir_mode="sum")
    with pytest.raises(ValueError, match="headdim"):
        BiMamba2(DIM, headdim=96, bidir_mode="split")
    if not causal_conv1d_available():
        with pytest.raises(ImportError, match="causal_conv1d"):
            BiMamba2(DIM, use_mem_eff_path=True)
