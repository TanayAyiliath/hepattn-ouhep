"""Timestamped stage markers for cmp jobs (on PYTHONPATH via cmp_job.sbatch; not part of the pinned src).

Each rank prints: import done (callback built => hepattn imported), DDP init done (setup hook runs after
init_process_group), first train batch start and end. Lines go to stdout with flush, prefixed "[ts] STAGE".
"""

import os
import time

FLUSH_EVERY = int(os.environ.get("CMP_DIAG_FLUSH", "10"))

import hepattn
from lightning.pytorch.callbacks import Callback


def _ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _rank() -> str:
    return os.environ.get("SLURM_PROCID", os.environ.get("RANK", "?"))


class StageLog(Callback):
    def __init__(self) -> None:
        super().__init__()
        self._first = True
        print(f"[{_ts()}] STAGE rank {_rank()} import done, hepattn from {os.path.dirname(hepattn.__file__)}", flush=True)

    def setup(self, trainer, pl_module, stage):
        print(f"[{_ts()}] STAGE rank {trainer.global_rank}/{trainer.world_size} ready (DDP init done, stage={stage}), "
              f"hepattn from {os.path.dirname(hepattn.__file__)}", flush=True)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self._first:
            print(f"[{_ts()}] STAGE rank {trainer.global_rank} first train batch start (epoch {trainer.current_epoch}, "
                  f"batch {batch_idx}, global_step {trainer.global_step})", flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # SPEC 2026-12-07 17:40: the diag progress row (mdiag.TrackDiag steps.csv, flushed by mdiag every 50 steps) is
        # flushed every FLUSH_EVERY (10) steps. StageLog is after TrackDiag in the callback list, so the row is written.
        if trainer.is_global_zero and FLUSH_EVERY > 0 and trainer.global_step % FLUSH_EVERY == 0:
            for cb in trainer.callbacks:
                f = getattr(cb, "_steps_f", None)
                if type(cb).__name__ in ("TrackDiag", "StepDiag") and f is not None and not f.closed:
                    f.flush()
        if self._first:
            self._first = False
            print(f"[{_ts()}] STAGE rank {trainer.global_rank} first train batch done", flush=True)
