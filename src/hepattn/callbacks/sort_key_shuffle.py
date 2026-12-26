import json
from pathlib import Path

import torch
from lightning import Callback

from hepattn.utils.sort_key_shuffle import displacement, shuffled_sort_key


class SortKeyShuffle(Callback):
    """Crowd-shuffle test (test stage only): scramble the encoder hit order locally, see utils/sort_key_shuffle.py.

    Requires input_sort_field (phi) and batch size 1. Writes <out_dir>/sort_key_shuffle.json with the settings and the
    mean / max position change, so every eval records exactly what was shuffled.
    """

    def __init__(
        self,
        mode: str = "all",
        block: int = 16,
        dense_frac: float = 1 / 3,
        dphi: float = 0.01,
        deta: float = 0.05,
        reach: int = 64,
        seed: int = 12345,
        eta_input: str = "hit_eta",
        out_dir: str | None = None,
    ):
        super().__init__()
        self.cfg = {"mode": mode, "block": block, "dense_frac": dense_frac, "dphi": dphi, "deta": deta, "reach": reach, "seed": seed}
        self.eta_input = eta_input
        self.out_dir = out_dir
        self.stats = []

    def on_test_start(self, trainer, pl_module):
        model = pl_module.model
        if not getattr(model, "input_sort_field", None):
            raise ValueError("SortKeyShuffle needs a model with input_sort_field set")
        gen = torch.Generator().manual_seed(self.cfg["seed"] + trainer.global_rank)
        c = self.cfg

        def transform(key, inputs):
            if key.shape[0] != 1:
                raise ValueError("SortKeyShuffle supports batch size 1 only")
            eta = inputs.get(self.eta_input)
            new = shuffled_sort_key(key, eta, c["mode"], c["block"], c["dense_frac"], c["dphi"], c["deta"], c["reach"], gen)
            d = displacement(key[0].cpu(), new[0].cpu()).float()
            self.stats.append((key.shape[1], float(d.mean()), float(d.max()), float((d > 0).float().mean())))
            return new

        model.sort_key_transform = transform

    def on_test_end(self, trainer, pl_module):
        pl_module.model.sort_key_transform = None
        if not trainer.is_global_zero:
            return
        out = Path(self.out_dir or trainer.log_dir or ".")
        out.mkdir(parents=True, exist_ok=True)
        s = torch.tensor(self.stats) if self.stats else torch.zeros(0, 4)
        res = dict(self.cfg)
        res.update({
            "events": len(self.stats),
            "mean_hits": float(s[:, 0].mean()) if len(s) else 0.0,
            "mean_abs_shift": float(s[:, 1].mean()) if len(s) else 0.0,
            "max_abs_shift": float(s[:, 2].max()) if len(s) else 0.0,
            "frac_hits_moved": float(s[:, 3].mean()) if len(s) else 0.0,
        })
        (out / "sort_key_shuffle.json").write_text(json.dumps(res, indent=1))
        print("SortKeyShuffle:", res)
