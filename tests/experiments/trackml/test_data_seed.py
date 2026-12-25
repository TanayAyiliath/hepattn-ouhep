# ruff: noqa: PLC2701
"""data_seed (TrackMLDataModule): train order seeded independently of seed_everything; data_seed == seed reproduces the
sampler Lightning injects by default (DistributedSampler seeded from PL_GLOBAL_SEED).
"""

import torch
from lightning.pytorch.trainer.connectors.data_connector import _get_distributed_sampler
from torch.utils.data import DataLoader, DistributedSampler

from hepattn.experiments.trackml.data import TrackMLDataModule


def _dm(data_seed):
    dm = TrackMLDataModule(train_dir="x", val_dir="x", num_workers=0, num_train=-1, num_val=-1, num_test=-1, pin_memory=False, data_seed=data_seed)
    dm.train_dataset = list(range(64))
    return dm


def _order(dl):
    return list(dl)


def test_data_seed_none_unchanged():
    dl = _dm(None).train_dataloader()
    assert isinstance(dl.sampler, torch.utils.data.RandomSampler)
    assert dl.generator is None


def test_data_seed_fixed_order():
    a, b, c = (_order(_dm(s).train_dataloader()) for s in (2, 2, 3))
    assert a == b
    assert a != c
    assert sorted(a) == list(range(64))


def test_data_seed_matches_lightning_default(monkeypatch):
    # what Lightning injects for a shuffled loader under DDP, with seed_everything = 2
    monkeypatch.setenv("PL_GLOBAL_SEED", "2")
    ds = list(range(101))
    plain = DataLoader(ds, batch_size=None, shuffle=True)
    for rank in (0, 1):
        ref = _get_distributed_sampler(plain, shuffle=True, overfit_batches=0, num_replicas=2, rank=rank)
        ours = DistributedSampler(ds, shuffle=True, seed=2, num_replicas=2, rank=rank)  # as train_dataloader builds it
        other = DistributedSampler(ds, shuffle=True, seed=3, num_replicas=2, rank=rank)
        for ep in (0, 1, 9):
            ref.set_epoch(ep)
            ours.set_epoch(ep)
            other.set_epoch(ep)
            assert list(ref) == list(ours)
            assert list(ours) != list(other)
