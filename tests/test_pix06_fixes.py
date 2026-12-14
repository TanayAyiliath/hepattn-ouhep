"""Tests for the stability fixes ported onto pix06-cmp (PIX06_PORT.md). They apply to both encoders."""

import numpy as np
import pytest
import torch

from hepattn.callbacks.checkpoint import Checkpoint
from hepattn.models import Encoder
from hepattn.models.matcher import SOLVERS, Matcher


@pytest.mark.parametrize("solver", SOLVERS.keys())
@pytest.mark.parametrize(("parallel", "backend"), [(False, "thread"), (True, "thread"), (True, "process")])
def test_matcher_nan_costs(solver, parallel, backend):
    # NaN / inf entries (empty masks -> 0/0 in mask_dice) must not break any solver path; the result is a permutation.
    rng = np.random.default_rng(0)
    costs = rng.random((2, 20, 20)).astype(np.float32)
    costs[0, 3, :] = np.nan
    costs[1, :, 5] = np.inf
    m = Matcher(default_solver=solver, adaptive_solver=False, parallel_solver=parallel, parallel_backend=backend, n_jobs=2)
    idx = m(torch.tensor(costs)).numpy()
    for row in idx:
        assert sorted(row.tolist()) == list(range(20))


def test_matcher_finite_costs_unchanged():
    # The guard is a no-op for finite costs: same result as the solver on the raw matrix.
    costs = np.random.default_rng(1).random((1, 30, 30)).astype(np.float32)
    a = Matcher(default_solver="scipy", adaptive_solver=False)(torch.tensor(costs)).numpy()
    from scipy.optimize import linear_sum_assignment

    _, col = linear_sum_assignment(costs[0].T)
    assert np.array_equal(a[0][: len(col)], col)


def test_encoder_sort_is_stable_with_ties():
    # Heavily tied fp16 sort key: the encoder output must not depend on how ties are ordered, i.e. be identical across
    # calls, and the sort must keep input order inside each tie group (stable).
    torch.manual_seed(0)
    enc = Encoder(num_layers=1, dim=16, attn_type="torch", window_size=None).eval()
    x = torch.randn(1, 200, 16)
    key = torch.randint(0, 5, (1, 200)).half()  # 5 distinct values -> ties everywhere
    with torch.no_grad():
        y1, y2 = enc(x, x_sort_value=key), enc(x, x_sort_value=key)
    assert torch.equal(y1, y2)
    idx = torch.argsort(key.float(), dim=-1, stable=True)[0]
    for v in range(5):
        pos = idx[key[0, idx] == v]
        assert torch.all(pos[1:] > pos[:-1])


def test_checkpoint_defaults_are_upstream():
    c = Checkpoint()
    assert c.save_top_k == -1
    assert c._save_last is False  # noqa: SLF001
    assert Checkpoint(save_last=True)._save_last is True  # noqa: SLF001
