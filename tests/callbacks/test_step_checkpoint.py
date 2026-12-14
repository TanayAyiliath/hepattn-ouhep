"""StepCheckpoint (pix06-cmp): last.ckpt every N steps; a mid-epoch resume keeps the step / batch counters."""
import csv

import lightning as L
import torch
from torch.utils.data import DataLoader, TensorDataset

from hepattn.callbacks import StepCheckpoint


class Tiny(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 1)
        self.rows = []

    def training_step(self, batch, batch_idx):
        self.rows.append((self.trainer.global_step, self.current_epoch, batch_idx))
        return self.lin(batch[0]).pow(2).mean()

    def configure_optimizers(self):
        opt = torch.optim.SGD(self.parameters(), lr=0.1)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=2 * 30)  # raises if stepped past 60
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}


def _trainer(tmp_path, max_steps=-1):
    return L.Trainer(default_root_dir=tmp_path, max_epochs=2, max_steps=max_steps, logger=L.pytorch.loggers.CSVLogger(tmp_path),
                     callbacks=[StepCheckpoint(every_n_train_steps=10)], enable_progress_bar=False, accelerator="cpu")


def _data():
    return DataLoader(TensorDataset(torch.randn(30, 4)), batch_size=1)


def test_step_checkpoint_mid_epoch_resume(tmp_path):
    t = _trainer(tmp_path, max_steps=25)
    t.fit(Tiny(), _data())
    ck = list(tmp_path.rglob("ckpts/last.ckpt"))
    assert len(ck) == 1 and not [p for p in tmp_path.rglob("*.ckpt") if p.name != "last.ckpt"]
    c = torch.load(ck[0], map_location="cpu", weights_only=False)
    assert c["global_step"] == 20  # saved at step 20 (epoch 0 batch 19 ... epoch 1 batch ...)
    m = Tiny()
    t2 = _trainer(tmp_path / "r")
    t2.fit(m, _data(), ckpt_path=str(ck[0]))
    gs, ep, bi = m.rows[0]
    assert (gs, ep, bi) == (20, 0, 20)  # continues at step 21 (0-based 20) in epoch 0, batch 20
    assert t2.global_step == 60  # 2 epochs x 30 steps in total, no extra steps (OneCycle would raise)
    assert sum(1 for r in m.rows if r[1] == 0) == 10
