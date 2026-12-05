"""GPU tests for MambaEncoder. Run: pytest tests/models/test_mamba_encoder.py -v (needs CUDA + mamba_ssm)."""

import pytest
import torch

mamba_ssm = pytest.importorskip("mamba_ssm")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]

from hepattn.models.mamba_encoder import MambaEncoder  # noqa: E402

DIM = 256
DEV = "cuda"


def make(num_layers=2, wrap=256):
    torch.manual_seed(0)
    enc = MambaEncoder(num_layers=num_layers, dim=DIM, dense_kwargs={"activation": "SwiGLU"}, d_state=64, headdim=64, wrap=wrap)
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


@pytest.mark.parametrize("n", [100, 5000, 60000])
def test_shape_finite_backward(n):
    enc = make().train()
    x, phi = inputs(n)
    x.requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = enc(x, x_sort_value=phi)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    y.float().pow(2).mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in enc.parameters() if p.grad is not None)


def test_permutation_equivariance():
    """Shuffling hits (unique phi) must shuffle the output the same way: output depends only on phi order."""
    enc = make()
    x, phi = inputs()
    perm = torch.randperm(x.shape[1], device=DEV)
    with torch.no_grad():
        y = enc(x, x_sort_value=phi)
        y_perm = enc(x[:, perm], x_sort_value=phi[:, perm])
    torch.testing.assert_close(y_perm, y[:, perm], atol=1e-4, rtol=1e-4)


def test_all_true_mask_matches_no_mask():
    enc = make()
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


def test_mixed_lengths_one_process():
    """Regression: lengths whose padded size has different divisibility by 16 in one process (as in training, where
    every event has a different hit count). Before the LEN_MULTIPLE padding, a Triton config autotuned for one
    integer specialization was reused for the other and failed with OutOfResources (shared memory) at 60000 hits."""
    enc = make().train()
    for n in (5000, 60000, 13331, 56789):
        x, phi = inputs(n, seed=n)
        x.requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = enc(x, x_sort_value=phi)
        y.float().pow(2).mean().backward()
        assert torch.isfinite(y).all()
        assert torch.isfinite(x.grad).all()
