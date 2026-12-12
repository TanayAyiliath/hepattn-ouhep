# ruff: noqa: SLF001, PLC2801  (tests the private param-group helper on a bare wrapper)
import torch
from torch import nn

from hepattn.models.wrapper import ModelWrapper


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.norm = nn.LayerNorm(4)
        self.A_log = nn.Parameter(torch.zeros(3))
        self.D = nn.Parameter(torch.ones(3))
        self.D._no_weight_decay = True
        self.flagged = nn.Parameter(torch.zeros(2, 2))
        self.flagged._no_weight_decay = True


def _wrap(lrs):
    w = ModelWrapper.__new__(ModelWrapper)
    nn.Module.__init__(w)
    w.model, w.lrs_config = Tiny(), lrs
    return w


def test_default_single_group():
    w = _wrap({"weight_decay": 0.05})
    assert len(list(w._param_groups(0.05))) == 7  # plain parameters() iterator: one group, as before


def test_wd_exclude_groups():
    w = _wrap({"weight_decay": 0.05, "wd_exclude": True})
    decay, no_decay = w._param_groups(0.05)
    assert decay["weight_decay"] == 0.05 and no_decay["weight_decay"] == 0.0
    ids = lambda g: {id(p) for p in g["params"]}  # noqa: E731
    m = w.model
    assert ids(decay) == {id(m.lin.weight)}
    assert ids(no_decay) == {id(m.lin.bias), id(m.norm.weight), id(m.norm.bias), id(m.A_log), id(m.D), id(m.flagged)}
    opt = torch.optim.AdamW(w._param_groups(0.05), lr=1e-3, weight_decay=0.05, betas=(0.9, 0.95))
    assert [g["weight_decay"] for g in opt.param_groups] == [0.05, 0.0] and opt.param_groups[0]["betas"] == (0.9, 0.95)
