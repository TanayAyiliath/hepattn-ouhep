import torch
from tests.models.test_maskformer_sorting import MockInputNet, MockMatcher, MockTask
from torch import nn

from hepattn.callbacks.sort_key_shuffle import SortKeyShuffle
from hepattn.models import Encoder
from hepattn.models.decoder import MaskFormerDecoder
from hepattn.models.maskformer import MaskFormer
from hepattn.utils.sort_key_shuffle import displacement, phi_order_density, shuffled_sort_key


def _event(n=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    phi = torch.rand(n, generator=g) * 2 * torch.pi - torch.pi
    eta = torch.randn(n, generator=g) * 1.5
    # a dense cluster: 300 hits in a small eta-phi patch
    phi[:300] = 0.5 + 0.01 * torch.randn(300, generator=g)
    eta[:300] = 1.0 + 0.02 * torch.randn(300, generator=g)
    return phi, eta


def _pos(key):
    p = torch.empty(key.numel(), dtype=torch.long)
    p[torch.argsort(key.float(), stable=True)] = torch.arange(key.numel())
    return p


def test_none_is_identity():
    # large n: an fp32 key of block + fraction used to tie here and silently reorder hits
    phi, eta = _event(n=40000)
    new = shuffled_sort_key(phi, eta, mode="none")
    assert torch.equal(_pos(phi), _pos(new))


def test_all_keeps_blocks_and_moves_hits():
    phi, eta = _event()
    block = 16
    new = shuffled_sort_key(phi, eta, mode="all", block=block, generator=torch.Generator().manual_seed(1))
    p0, p1 = _pos(phi), _pos(new)
    assert torch.equal(p0 // block, p1 // block)  # every hit stays in its block
    d = displacement(phi, new)
    assert d.max() < block
    assert (d > 0).float().mean() > 0.8  # most hits move


def test_batched_shape_and_tail_block():
    phi, eta = _event(n=1003)
    new = shuffled_sort_key(phi.unsqueeze(0), eta.unsqueeze(0), mode="all", block=16)
    assert new.shape == (1, 1003)
    assert torch.equal(_pos(phi) // 16, _pos(new[0]) // 16)


def test_dense_targets_cluster_and_sparse_is_disjoint_control():
    phi, eta = _event()
    block = 16
    g = torch.Generator().manual_seed(2)
    nd = shuffled_sort_key(phi, eta, mode="dense", block=block, dense_frac=0.1, generator=g)
    ns = shuffled_sort_key(phi, eta, mode="sparse", block=block, dense_frac=0.1, generator=g)
    dd, ds = displacement(phi, nd), displacement(phi, ns)
    p0 = _pos(phi)
    moved_d = torch.unique(p0[dd > 0] // block)
    moved_s = torch.unique(p0[ds > 0] // block)
    nblk = (phi.numel() + block - 1) // block
    n_dense = round(0.1 * nblk)
    assert moved_d.numel() <= n_dense
    assert moved_s.numel() <= n_dense
    assert len(set(moved_d.tolist()) & set(moved_s.tolist())) == 0
    # the cluster hits (first 300) are mostly in shuffled blocks under "dense", rarely under "sparse"
    assert (dd[:300] > 0).float().mean() > 0.5
    assert (ds[:300] > 0).float().mean() < 0.2


def test_density_counts_neighbours():
    phi = torch.tensor([0.0, 0.001, 0.002, 1.0, 2.0])
    eta = torch.tensor([0.0, 0.0, 0.01, 0.0, 0.0])
    o = torch.argsort(phi)
    c = phi_order_density(phi[o], eta[o], dphi=0.01, deta=0.05, reach=4)
    assert c.tolist() == [2, 2, 2, 0, 0]


def test_maskformer_hook_changes_encoder_key_only_when_set():
    seen = []

    class RecEncoder(Encoder):
        def forward(self, x, x_sort_value=None, kv_mask=None, **kwargs):
            seen.append(None if x_sort_value is None else x_sort_value.clone())
            return super().forward(x, x_sort_value=x_sort_value, kv_mask=kv_mask, **kwargs)

    dec = MaskFormerDecoder(
        num_queries=5,
        decoder_layer_config={"dim": 64, "norm": "LayerNorm", "dense_kwargs": {}, "attn_kwargs": {}, "bidirectional_ca": True},
        num_decoder_layers=1,
        mask_attention=False,
    )
    model = MaskFormer(
        input_nets=nn.ModuleList([MockInputNet("input1", dim=64)]),
        encoder=RecEncoder(num_layers=1, dim=64),
        decoder=dec,
        tasks=nn.ModuleList([MockTask("t")]),
        dim=64,
        matcher=MockMatcher(),
        input_sort_field="phi",
    )
    phi = torch.tensor([[3.0, 1.0, 4.0, 2.0, 5.0, 0.0, 6.0, 7.0, 8.0, 9.0]])
    inputs = {"input1_x": torch.randn(1, 10), "input1_y": torch.randn(1, 10), "input1_valid": torch.ones(1, 10, dtype=torch.bool), "input1_phi": phi}
    model.eval()
    with torch.no_grad():
        model(inputs)
        assert torch.equal(seen[-1], phi)  # default: unchanged
        model.sort_key_transform = lambda key, _inp: -key
        model(inputs)
        assert torch.equal(seen[-1], -phi)


def test_callback_sets_and_clears_hook(tmp_path):
    class PL(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.input_sort_field = "phi"
            self.model.sort_key_transform = None

    class T:
        global_rank = 0
        is_global_zero = True
        log_dir = None

    pl = PL()
    cb = SortKeyShuffle(mode="all", block=8, out_dir=str(tmp_path))
    cb.on_test_start(T(), pl)
    phi, eta = _event(n=500)
    new = pl.model.sort_key_transform(phi.unsqueeze(0), {"hit_eta": eta.unsqueeze(0)})
    assert new.shape == (1, 500)
    cb.on_test_end(T(), pl)
    assert pl.model.sort_key_transform is None
    assert (tmp_path / "sort_key_shuffle.json").exists()
