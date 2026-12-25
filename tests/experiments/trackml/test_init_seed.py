"""init_seed (hepattn CLI): model init seeded independently of seed_everything; init_seed == seed_everything gives the
same weights as the default (no init_seed). Builds the cmp-B tracking model on CPU through the CLI; the run step is stubbed.
"""

from itertools import starmap
from pathlib import Path

import torch

from hepattn.experiments.trackml.run_tracking import TrackMLDataModule, TrackMLTracker
from hepattn.utils.cli import CLI

CFG = Path(__file__).parents[3] / "src/hepattn/experiments/trackml/configs/tracking-cmp-B.yaml"


class _NoRunCLI(CLI):
    def _run_subcommand(self, subcommand):  # build everything, train nothing
        pass


def _weights(tmp_path, monkeypatch, *extra):
    monkeypatch.setattr("sys.argv", ["test"])
    args = [
        "fit",
        "--config",
        str(CFG),
        "--seed_everything=2",
        "--trainer.logger=false",
        "--trainer.accelerator=cpu",
        "--trainer.devices=1",
        f"--trainer.default_root_dir={tmp_path}",
        *extra,
    ]
    cli = _NoRunCLI(model_class=TrackMLTracker, datamodule_class=TrackMLDataModule, args=args)
    return [p.detach().clone() for p in cli.model.parameters()], torch.rand(1).item()


def _same(a, b):
    return len(a) == len(b) and all(starmap(torch.equal, zip(a, b, strict=True)))


def test_init_seed(tmp_path, monkeypatch):
    w_default, _r_default = _weights(tmp_path, monkeypatch)
    w2, r2 = _weights(tmp_path, monkeypatch, "--init_seed=2")
    w3, r3 = _weights(tmp_path, monkeypatch, "--init_seed=3")
    assert _same(w_default, w2)  # init_seed == seed_everything -> default weights
    assert not _same(w2, w3)  # a different init_seed -> different weights
    assert r2 == r3  # after init the RNG is back on seed_everything (same stream whatever init_seed is)
