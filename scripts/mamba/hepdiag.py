"""Phase B diagnostics callback (outside the repo; loaded via PYTHONPATH=/scratch/tanay/run00/phaseB).

Added to a run with:  --trainer.callbacks+=hepdiag.StepDiag
Settings come from environment variables so no dict/list has to go through the CLI:
  HEPDIAG_OUT          directory for steps.csv / epochs.csv (required)
  HEPDIAG_STOP_EPOCHS  stop after this many completed epochs (validation of the last one included)
  HEPDIAG_STOP_STEPS   stop after this many optimizer steps (pre-flight; does NOT touch max_steps,
                       so the OneCycle schedule length is the real one)

Per optimizer step (steps.csv): global_step, epoch, lr used for the step, loss, grad-norm before clipping
(after AMP unscale), whether the grad was finite, hit-logit mean/std across hits, fraction predicted
valid (sigmoid >= threshold), true valid fraction of the event.
Per validation epoch (epochs.csv): every val/* metric in trainer.callback_metrics.
"""

import csv
import math
import os
import time
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback


class StepDiag(Callback):
    def __init__(self) -> None:
        super().__init__()
        self.out = Path(os.environ["HEPDIAG_OUT"])
        self.stop_epochs = int(os.environ["HEPDIAG_STOP_EPOCHS"]) if os.environ.get("HEPDIAG_STOP_EPOCHS") else None
        self.stop_steps = int(os.environ["HEPDIAG_STOP_STEPS"]) if os.environ.get("HEPDIAG_STOP_STEPS") else None
        self._logits = None
        self._row = {}
        self._steps_f = self._epochs_f = None
        self._t0 = time.time()

    # ---------- setup ----------
    def setup(self, trainer, pl_module, stage):
        if stage != "fit" or not trainer.is_global_zero:
            return
        self.out.mkdir(parents=True, exist_ok=True)
        self._steps_f = open(self.out / "steps.csv", "w", newline="")  # noqa: SIM115
        self._steps_w = csv.writer(self._steps_f)
        self._steps_w.writerow(["global_step", "epoch", "batch_idx", "lr", "loss", "grad_norm", "grad_finite",
                                "logit_mean", "logit_std", "frac_pred_valid", "frac_true_valid", "n_hits", "t_s"])
        self._epochs_f = open(self.out / "epochs.csv", "w", newline="")  # noqa: SIM115
        self._epoch_keys = None
        tasks = [t for t in pl_module.model.tasks if hasattr(t, "target_field")]
        self._task = tasks[0]
        self._thr = getattr(self._task, "threshold", 0.1)
        self._task.register_forward_hook(self._hook)
        print(f"[hepdiag] writing {self.out}/steps.csv,epochs.csv  stop_epochs={self.stop_epochs} stop_steps={self.stop_steps} "
              f"task={self._task.name} threshold={self._thr}", flush=True)

    def _hook(self, module, args, output):
        if module.training:
            self._logits = output[f"{module.input_object}_logit"].detach()

    # ---------- per step ----------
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
        lm = ls = fpv = float("nan")
        n = 0
        if self._logits is not None:
            lg = self._logits.float().flatten()
            n = lg.numel()
            lm, ls = float(lg.mean()), float(lg.std())
            fpv = float((lg.sigmoid() >= self._thr).float().mean())
        _, targets = batch
        tkey = f"{self._task.input_object}_{self._task.target_field}"
        ftv = float(targets[tkey].float().mean()) if tkey in targets else float("nan")
        r = self._row
        self._steps_w.writerow([trainer.global_step, trainer.current_epoch, batch_idx, r.get("lr"), loss, r.get("grad_norm"),
                                r.get("grad_finite"), lm, ls, fpv, ftv, n, round(time.time() - self._t0, 1)])
        if trainer.global_step % 50 == 0:
            self._steps_f.flush()
        if self.stop_steps and trainer.global_step >= self.stop_steps:
            print(f"[hepdiag] stop_steps={self.stop_steps} reached at global_step={trainer.global_step}", flush=True)
            trainer.should_stop = True

    # ---------- per epoch ----------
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
        print(f"[hepdiag] epoch {trainer.current_epoch}: val/loss={m.get('val/loss')} "
              f"val/noise_recall={m.get('val/noise_recall')} val/valid_recall={m.get('val/valid_recall')}", flush=True)
        if self.stop_epochs and trainer.current_epoch + 1 >= self.stop_epochs:
            print(f"[hepdiag] stop_epochs={self.stop_epochs} reached after epoch {trainer.current_epoch}", flush=True)
            trainer.should_stop = True

    def teardown(self, trainer, pl_module, stage):
        for f in (self._steps_f, self._epochs_f):
            if f is not None and not f.closed:
                f.flush()
                f.close()
