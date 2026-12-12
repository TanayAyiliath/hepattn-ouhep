from typing import Literal

import torch
from lightning import LightningModule
from lion_pytorch import Lion
from torch import Tensor, nn
from torch._functorch import config as functorch_config  # noqa: PLC2701
from torch.optim import AdamW
from torchjd import mtl_backward
from torchjd.aggregation import UPGrad


class ModelWrapper(LightningModule):
    def __init__(
        self,
        name: str,
        model: nn.Module,
        lrs_config: dict,
        optimizer: Literal["AdamW", "Lion"] = "AdamW",
        mtl: bool = False,
    ):
        super().__init__()

        self.save_hyperparameters(logger=False)

        self.name = name
        self.model = model
        self.optimizer = optimizer
        self.lrs_config = lrs_config
        self.mtl = mtl

        if mtl:
            # Donated buffers can cause issues with graph retention needed for MTL
            functorch_config.donated_buffer = False
            # If we are doing multi-task-learning, optimisation step must be done manually
            self.automatic_optimization = False
            # MTL does not currently support intermediate losses
            assert all(task.has_intermediate_loss is False for task in self.model.tasks)

    def forward(self, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        return self.model(inputs)

    def predict(self, outputs: dict[str, Tensor]) -> dict[str, Tensor]:
        return self.model.predict(outputs)

    def aggregate_losses(self, losses: dict[str, dict[str, dict[str, Tensor]]], stage: str | None = None) -> Tensor:
        device = next(self.model.parameters()).device
        total_loss = torch.tensor(0.0, device=device)

        for layer_name, layer_losses in losses.items():
            layer_loss = 0
            for task_name, task_losses in layer_losses.items():
                for loss_name, loss_value in task_losses.items():
                    self.log(f"{stage}/{layer_name}_{task_name}_{loss_name}", loss_value, sync_dist=True)
                    total_loss += loss_value
                    layer_loss += loss_value

            # Log the total loss from the layer
            self.log(f"{stage}/{layer_name}_loss", layer_loss, sync_dist=True)

        # Log the total loss
        self.log(f"{stage}/loss", total_loss, sync_dist=True)
        return total_loss

    def log_task_metrics(self, preds: dict[str, Tensor], targets: dict[str, Tensor], stage: str) -> None:
        # Log any task specific metrics
        for layer_name in preds:
            # Determine which task list to use based on layer name
            tasks = self.model.encoder_tasks if layer_name == "encoder" else self.model.tasks
            for task in tasks:
                if task.name not in preds[layer_name]:
                    continue

                task_metrics = task.metrics(preds[layer_name][task.name], targets)
                if task_metrics:
                    self.log_dict({f"{stage}/{layer_name}_{task.name}_{k}": v for k, v in task_metrics.items()}, sync_dist=True)

    def log_metrics(self, preds: dict[str, Tensor], targets: dict[str, Tensor], stage: str) -> None:
        self.log_task_metrics(preds, targets, stage)

        if hasattr(self, "log_custom_metrics"):
            self.log_custom_metrics(preds, targets, stage)

    def training_step(self, batch: tuple[dict[str, Tensor], dict[str, Tensor]], batch_idx: int) -> dict[str, Tensor] | None:
        inputs, targets = batch

        # Get the model outputs
        outputs = self.model(inputs)

        # Compute and log losses
        outputs, targets, losses = self.model.loss(outputs, targets)

        # Get the predictions from the model, avoid calling predict if possible
        if batch_idx % self.trainer.log_every_n_steps == 0:
            preds = self.predict(outputs)
            self.log_metrics(preds, targets, "train")

        if self.mtl:
            self.mlt_opt(losses, outputs)
            return None
        total_loss = self.aggregate_losses(losses, stage="train")

        return {"loss": total_loss}

    def validation_step(self, batch: tuple[dict[str, Tensor], dict[str, Tensor]]) -> dict[str, Tensor]:
        inputs, targets = batch

        # Get the raw model outputs
        outputs = self.model(inputs)

        # Compute losses then aggregate and log them
        outputs, targets, losses = self.model.loss(outputs, targets)
        total_loss = self.aggregate_losses(losses, stage="val")

        # Get the predictions from the model
        preds = self.model.predict(outputs)
        self.log_metrics(preds, targets, "val")

        return {"loss": total_loss}

    def test_step(self, batch: tuple[dict[str, Tensor], dict[str, Tensor]]) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
        inputs, targets = batch
        outputs = self.model(inputs)

        # Calculate loss to also run matching
        outputs, targets, losses = self.model.loss(outputs, targets)

        # Get the predictions from the model
        preds = self.model.predict(outputs)

        return outputs, preds, losses

    def on_train_start(self) -> None:
        # Manually overwride the learning rate in case we are starting
        # from a checkpoint that had a LRS and now we want a flat LR
        if self.lrs_config.get("skip_scheduler"):
            for optimizer in self.trainer.optimizers:
                for param_group in optimizer.param_groups:
                    param_group["lr"] = self.lrs_config["initial"]

    def _warmup_plateau(self) -> bool:
        return self.lrs_config.get("schedule", "onecycle") == "warmup_plateau"

    def _warmup_steps(self) -> int:
        total = int(self.lrs_config.get("total_steps") or self.trainer.estimated_stepping_batches)
        return max(1, round(float(self.lrs_config["pct_start"]) * total))

    def on_train_batch_start(self, batch, batch_idx) -> None:
        # lrs_config.schedule == "warmup_plateau" (mamba-tune T2): linear warm-up from `initial` to `max` over
        # round(pct_start * total_steps) steps (the OneCycle warm-up length), Lion beta1 0.95 -> 0.85 as OneCycle's
        # momentum cycle does during its warm-up; afterwards the LR is left alone (held at `max`) except for
        # ReduceLROnPlateau, which multiplies it by `plateau_factor` per plateau (see configure_optimizers).
        if not self._warmup_plateau():
            return
        w, s = self._warmup_steps(), self.trainer.global_step
        if s > w:
            return
        f = s / w
        lr = float(self.lrs_config["initial"]) + (float(self.lrs_config["max"]) - float(self.lrs_config["initial"])) * f
        for opt in self.trainer.optimizers:
            for g in opt.param_groups:
                g["lr"] = lr
                if "betas" in g:
                    g["betas"] = (0.95 - 0.10 * f, g["betas"][1])

    def on_validation_epoch_end(self) -> None:
        # lrs_config.stop_after_epochs (optional): stop after N completed epochs (validation of the last one included)
        # while the LR schedule keeps the length of the full max_epochs run, so epoch k matches a full run's epoch k.
        n = self.lrs_config.get("stop_after_epochs")
        if n and not self.trainer.sanity_checking and self.trainer.current_epoch + 1 >= int(n):
            self.trainer.should_stop = True  # every rank

    def _param_groups(self, weight_decay: float):
        if not self.lrs_config.get("wd_exclude"):
            return self.model.parameters()
        decay, no_decay, names = [], [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if getattr(p, "_no_weight_decay", False) or n.rsplit(".", 1)[-1] in {"A_log", "D", "dt_bias"} or p.ndim < 2:
                no_decay.append(p)
                names.append(n)
            else:
                decay.append(p)
        print(
            f"wd_exclude: {len(decay)} tensors ({sum(p.numel() for p in decay)} params) with weight_decay {weight_decay}, "
            f"{len(no_decay)} tensors ({sum(p.numel() for p in no_decay)} params) with 0; "
            f"_no_weight_decay-flagged in no-decay: {sum(getattr(p, '_no_weight_decay', False) for p in no_decay)}; e.g. {names[:6]}"
        )
        return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]

    def configure_optimizers(self):
        if self.optimizer.lower() == "adamw":
            optimizer = AdamW
        elif self.optimizer.lower() == "lion":
            optimizer = Lion
        else:
            raise ValueError(f"Unknown optimizer: {self.opt_config['opt']}")

        # Default (all runs up to round 2 / Lion cells): ONE parameter group; weight_decay applies to every parameter,
        # including mamba_ssm's A_log / D / dt_bias (flagged `_no_weight_decay`, which this code never read), norms, biases.
        # lrs_config.wd_exclude (mamba-tune AdamW cells A1-A3): second group with weight_decay 0 for parameters flagged
        # `_no_weight_decay`, named A_log / D / dt_bias, or with ndim < 2 (norm weights, biases).
        # lrs_config.betas (optional): optimizer betas. lrs_config.cycle_momentum (optional, default True as before).
        kw = {"lr": self.lrs_config["initial"], "weight_decay": self.lrs_config["weight_decay"]}
        if "betas" in self.lrs_config:
            kw["betas"] = tuple(float(b) for b in self.lrs_config["betas"])
        opt = optimizer(self._param_groups(float(self.lrs_config["weight_decay"])), **kw)

        if self._warmup_plateau():
            sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt,
                mode="min",
                factor=float(self.lrs_config.get("plateau_factor", 0.5)),
                patience=int(self.lrs_config.get("plateau_patience", 2)),
                min_lr=float(self.lrs_config.get("plateau_min_lr", 1e-6)),
            )
            return [opt], [{"scheduler": sch, "interval": "epoch", "monitor": "val/loss", "strict": True}]

        if not self.lrs_config.get("skip_scheduler"):
            # Configure the learning rate scheduler
            sch = torch.optim.lr_scheduler.OneCycleLR(
                opt,
                max_lr=self.lrs_config["max"],
                # lrs_config.total_steps (optional): fixed schedule length, e.g. a pre-flight with limit_train_batches
                # that must follow the full run's LR at its first steps. Default: the trainer's estimate.
                total_steps=int(self.lrs_config.get("total_steps") or self.trainer.estimated_stepping_batches),
                div_factor=self.lrs_config["max"] / self.lrs_config["initial"],
                final_div_factor=self.lrs_config["initial"] / self.lrs_config["end"],
                pct_start=float(self.lrs_config["pct_start"]),
                cycle_momentum=bool(self.lrs_config.get("cycle_momentum", True)),
            )
            sch = {"scheduler": sch, "interval": "step"}
            return [opt], [sch]

        print("Skipping learning rate scheduler.")
        return opt

    def mlt_opt(self, losses: dict[str, Tensor], outputs: dict[str, Tensor]) -> None:
        opt = self.optimizers()
        opt.zero_grad()

        # TODO: Make this not hard coded?
        feature_names = ["query_embed", "key_embed"]

        # Remove any duplicate features that are used by multiple tasks
        features = [outputs["final"][feature_name] for feature_name in feature_names]

        # TODO: Figure out if we can set retain_graph to false somehow, since it uses a lot of memory
        task_losses = [sum(losses["final"][task.name].values()) for task in self.model.tasks]
        mtl_backward(losses=task_losses, features=features, aggregator=UPGrad(), retain_graph=True)

        # Manually perform the optimizer step
        opt.step()
