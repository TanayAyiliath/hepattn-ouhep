"""Generic per-step diagnostics for any hepattn LightningModule (tracking included). Loaded via PYTHONPATH.

    --trainer.callbacks+=mdiag.TrackDiag      HEPDIAG_OUT=<dir>  -> steps.csv, epochs.csv
steps.csv: global_step, epoch, batch_idx, lr, loss, grad_norm (before clipping, after AMP unscale), grad_finite, t_s
epochs.csv: every val/* metric per validation epoch.
"""

import csv
import math
import os
import time
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback


class TrackDiag(Callback):
    def __init__(self) -> None:
        super().__init__()
        self.out = Path(os.environ["HEPDIAG_OUT"])
        self._row = {}
        self._steps_f = self._epochs_f = None
        self._epoch_keys = None
        self._t0 = time.time()

    def setup(self, trainer, pl_module, stage):
        if stage != "fit" or not trainer.is_global_zero:
            return
        self.out.mkdir(parents=True, exist_ok=True)
        self._steps_f = open(self.out / "steps.csv", "w", newline="")  # noqa: SIM115
        self._steps_w = csv.writer(self._steps_f)
        self._steps_w.writerow(["global_step", "epoch", "batch_idx", "lr", "loss", "grad_norm", "grad_finite", "t_s"])
        self._epochs_f = open(self.out / "epochs.csv", "w", newline="")  # noqa: SIM115
        print(f"[mdiag] writing {self.out}/steps.csv,epochs.csv", flush=True)

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        if not trainer.is_global_zero:
            return
        sq = 0.0
        for p in pl_module.parameters():
            if p.grad is not None:
                sq += float(p.grad.detach().float().pow(2).sum())
        gn = math.sqrt(sq) if math.isfinite(sq) else float("inf")
        self._row = {"lr": optimizer.param_groups[0]["lr"], "grad_norm": gn, "grad_finite": int(math.isfinite(gn))}

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero or self._steps_f is None:
            return
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        loss = float(loss.detach()) if torch.is_tensor(loss) else float("nan")
        r = self._row
        self._steps_w.writerow([trainer.global_step, trainer.current_epoch, batch_idx, r.get("lr"), loss, r.get("grad_norm"),
                                r.get("grad_finite"), round(time.time() - self._t0, 1)])
        self._row = {}
        if trainer.global_step % 50 == 0:
            self._steps_f.flush()

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or not trainer.is_global_zero or self._epochs_f is None:
            return
        m = {k: float(v) for k, v in trainer.callback_metrics.items() if k.startswith("val/")}
        if self._epoch_keys is None:
            self._epoch_keys = sorted(m)
            self._epochs_w = csv.writer(self._epochs_f)
            self._epochs_w.writerow(["epoch", "global_step", *self._epoch_keys])
        self._epochs_w.writerow([trainer.current_epoch, trainer.global_step, *[m.get(k) for k in self._epoch_keys]])
        self._epochs_f.flush()
        self._steps_f.flush()
        print(f"[mdiag] epoch {trainer.current_epoch} step {trainer.global_step}: val/loss={m.get('val/loss')}", flush=True)

    def teardown(self, trainer, pl_module, stage):
        for f in (self._steps_f, self._epochs_f):
            if f is not None and not f.closed:
                f.flush()
                f.close()
