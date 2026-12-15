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


def _sched(lrs, opt_name="adamw"):
    w = _wrap(lrs)
    w.optimizer = opt_name
    opts, schs = w.configure_optimizers()
    return opts[0], schs[0]["scheduler"]


A2 = {"initial": 6e-5, "max": 1.5e-3, "end": 6e-9, "pct_start": 0.1, "weight_decay": 0.05, "total_steps": 100}


def test_adamw_a2_recipe_no_momentum_cycling():  # pix06-cmp port (T 2026-12-15): A2 recipe as in mamba-tune
    opt, sch = _sched({**A2, "wd_exclude": True, "betas": [0.9, 0.95], "cycle_momentum": False})
    assert isinstance(opt, torch.optim.AdamW) and [g["weight_decay"] for g in opt.param_groups] == [0.05, 0.0]
    lrs, b1 = [], set()
    for _ in range(99):
        opt.step(); sch.step()
        lrs.append(opt.param_groups[0]["lr"]); b1.add(opt.param_groups[0]["betas"])
    assert b1 == {(0.9, 0.95)}  # betas fixed (no momentum cycling)
    assert abs(max(lrs) - 1.5e-3) < 1e-6 and abs(lrs[-1] - 6e-9) < 1e-9  # div 25, final_div 1e4


def test_default_cycles_momentum():  # upstream default unchanged: OneCycle cycles beta1
    opt, sch = _sched(dict(A2))
    b1 = set()
    for _ in range(50):
        opt.step(); sch.step(); b1.add(opt.param_groups[0]["betas"][0])
    assert len(b1) > 10 and len(opt.param_groups) == 1
