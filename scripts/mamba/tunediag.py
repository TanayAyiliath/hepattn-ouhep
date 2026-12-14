"""Track S loss logging (mamba-tune). Loaded via PYTHONPATH: --trainer.callbacks+=tunediag.LossCSV

Every TUNE_LOSS_EVERY (default 50) optimizer steps, rank 0 appends one row per logged train/* value to losses.csv:
    global_step, epoch, lr, key, value
Keys are those the model logs with self.log each step (ModelWrapper.aggregate_losses): every loss term per decoder
layer `train/<layer>_<task>_<loss>`, the per-layer sums `train/<layer>_loss`, `train/loss`; plus `train/loss_mean50`
(mean of the total train loss over the steps since the previous row, rank 0). Values are the per-step values Lightning
reduced over ranks (sync_dist=True). `lr` is the LR the optimizer step used (captured before the step).
Gradient norm (T phase 2): `grad/norm_preclip` (total L2 norm of all grads at the logging step, before Lightning's
clipping; bf16-mixed has no grad scaler), `grad/clip_val` (trainer.gradient_clip_val), `grad/clipped_frac50` (fraction of
the steps since the previous row with norm > clip_val, i.e. clipping active) and `grad/norm_max50` (max over those steps).
After each validation epoch one row per val/* metric is appended (key val/..., same columns).
File: next to the checkpoint dir (<ckpt dir>/../losses.csv); TUNE_LOSS_CSV overrides the path.
"""

import csv
import os
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback


class LossCSV(Callback):
    def __init__(self) -> None:
        super().__init__()
        self.every = int(os.environ.get("TUNE_LOSS_EVERY", "50"))
        self._f = self._w = None
        self._lr = None
        self._acc = []
        self._gn = []
        self._gn_last = None

    def _open(self, trainer):
        if self._f is not None:
            return
        p = os.environ.get("TUNE_LOSS_CSV")
        if not p:
            ck = getattr(trainer.checkpoint_callback, "dirpath", None)
            p = str(Path(ck).parent / "losses.csv") if ck else str(Path(trainer.default_root_dir) / "losses.csv")
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        new = not Path(p).exists()
        self._f = open(p, "a", newline="")  # noqa: SIM115  (append: a resume continues the same file)
        self._w = csv.writer(self._f)
        if new:
            self._w.writerow(["global_step", "epoch", "lr", "key", "value"])
        print(f"[tunediag] losses -> {p} every {self.every} steps", flush=True)

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        self._lr = optimizer.param_groups[0]["lr"]
        if trainer.is_global_zero:  # called before Lightning clips (precision plugin: hooks, then _clip_gradients)
            g = [p.grad.detach().float().norm() for p in pl_module.parameters() if p.grad is not None]
            self._gn_last = float(torch.linalg.vector_norm(torch.stack(g))) if g else float("nan")
            self._gn.append(self._gn_last)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero:
            return
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        if torch.is_tensor(loss):
            self._acc.append(float(loss.detach()))
        s = trainer.global_step  # already incremented by this batch's optimizer step
        if s % self.every != 0 and s != 1:
            return
        self._open(trainer)
        ep = trainer.current_epoch
        for k, v in sorted(trainer.callback_metrics.items()):
            if k.startswith("train/"):
                self._w.writerow([s, ep, self._lr, k, float(v)])
        if self._acc:
            self._w.writerow([s, ep, self._lr, "train/loss_mean50", sum(self._acc) / len(self._acc)])
        if self._gn:
            cv = trainer.gradient_clip_val
            self._w.writerow([s, ep, self._lr, "grad/norm_preclip", self._gn_last])
            self._w.writerow([s, ep, self._lr, "grad/clip_val", float(cv) if cv is not None else float("nan")])
            if cv is not None:
                self._w.writerow([s, ep, self._lr, "grad/clipped_frac50", sum(x > float(cv) for x in self._gn) / len(self._gn)])
            self._w.writerow([s, ep, self._lr, "grad/norm_max50", max(self._gn)])
        self._acc = []
        self._gn = []
        self._f.flush()

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        self._open(trainer)
        for k, v in sorted(trainer.callback_metrics.items()):
            if k.startswith("val/"):
                self._w.writerow([trainer.global_step, trainer.current_epoch, self._lr, k, float(v)])
        self._f.flush()

    def teardown(self, trainer, pl_module, stage):
        if self._f is not None and not self._f.closed:
            self._f.close()
