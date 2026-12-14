from pathlib import Path

from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint


class Checkpoint(ModelCheckpoint):
    def __init__(
        self, monitor: str = "val/loss", log_model: bool = True, save_top_k: int = -1, save_last: bool = False, **kwargs
    ) -> None:
        # save_top_k / save_last ported from mamba-tune 915dd01; defaults -1 / False = upstream behaviour.
        filename = "epoch={epoch:03d}-" + monitor.replace("/", "_") + "={" + monitor + ":.5f}"
        super().__init__(save_top_k=save_top_k, monitor=monitor, filename=filename, auto_insert_metric_name=False, **kwargs)
        self.log_model = log_model
        self._save_last = save_last

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        super().setup(trainer=trainer, pl_module=pl_module, stage=stage)
        self.save_last = self._save_last
        self.name = pl_module.name
        if stage == "fit":
            if trainer.fast_dev_run:
                return
            log_dir = Path(trainer.log_dir)
            self.dirpath = str(log_dir / "ckpts")

    def _save_checkpoint(self, trainer: Trainer, filepath: str) -> None:
        super()._save_checkpoint(trainer, filepath)
        metadata = {"epoch": trainer.current_epoch, "dirpath": self.dirpath}
        if self.log_model and trainer.logger:
            trainer.logger.experiment.log_model(name=self.name, file_or_folder=filepath, metadata=metadata)


class StepCheckpoint(ModelCheckpoint):
    """Overwrite <log_dir>/ckpts/last.ckpt every `every_n_train_steps` optimizer steps (pix06-cmp, T 2026-12-13).

    Lets a run on shared nodes be stopped at short notice and resumed with at most `every_n_train_steps` steps lost.
    Saves nothing else (no top-k, no epoch checkpoints, no logger upload); the epoch-end checkpoints stay with
    `Checkpoint`, which also writes last.ckpt at each validation end (save_last). Resuming from a mid-epoch last.ckpt
    keeps Lightning's batch counter, so steps per epoch and the LR schedule are unchanged; the loader is not
    resumable, so that epoch re-draws its remaining batches from the start of the epoch's sampler order.
    """

    def __init__(self, every_n_train_steps: int = 500) -> None:
        super().__init__(monitor=None, save_top_k=0, save_last=True, every_n_train_steps=every_n_train_steps, save_on_train_epoch_end=False)

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        super().setup(trainer=trainer, pl_module=pl_module, stage=stage)
        if stage == "fit" and not trainer.fast_dev_run:
            self.dirpath = str(Path(trainer.log_dir) / "ckpts")
