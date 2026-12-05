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


class MemProbe(Callback):
    """Per-batch torch.cuda.max_memory_allocated / max_memory_reserved (peak since the batch started), train and val.
    Writes $MEMPROBE_OUT/mem.csv (phase, epoch, batch_idx, n_hits, peak_alloc_MiB, peak_reserved_MiB) and prints the maxima."""

    def __init__(self):
        super().__init__()
        self.out = os.environ.get("MEMPROBE_OUT")
        self.rows = []

    @staticmethod
    def _n_hits(batch):
        inp = batch[0] if isinstance(batch, (list, tuple)) else batch
        if isinstance(inp, dict) and torch.is_tensor(inp.get("hit_valid")):
            return int(inp["hit_valid"].shape[-1])
        return -1

    def _start(self):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()

    def _end(self, phase, trainer, batch, batch_idx):
        torch.cuda.synchronize()
        self.rows.append((phase, trainer.current_epoch, batch_idx, self._n_hits(batch),
                          torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20))

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx): self._start()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx): self._end("train", trainer, batch, batch_idx)
    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0): self._start()
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0): self._end("val", trainer, batch, batch_idx)
    def on_test_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0): self._start()
    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0): self._end("test", trainer, batch, batch_idx)

    def _dump(self, trainer):
        if not trainer.is_global_zero or not self.rows:
            return
        if self.out:
            os.makedirs(self.out, exist_ok=True)
            with open(f"{self.out}/mem_rank0.csv", "w") as f:
                f.write("phase,epoch,batch_idx,n_hits,peak_alloc_MiB,peak_reserved_MiB\n")
                f.writelines(f"{p},{e},{b},{n},{a:.1f},{r:.1f}\n" for p, e, b, n, a, r in self.rows)
        for ph in ("train", "val", "test"):
            rs = [r for r in self.rows if r[0] == ph]
            if rs:
                top = max(rs, key=lambda r: r[4])
                print(f"[memprobe] {ph}: batches={len(rs)} max_memory_allocated={top[4]:.0f} MiB (n_hits={top[3]}) "
                      f"max_memory_reserved={max(r[5] for r in rs):.0f} MiB", flush=True)

    def on_fit_end(self, trainer, pl_module): self._dump(trainer)
    def on_test_end(self, trainer, pl_module): self._dump(trainer)
