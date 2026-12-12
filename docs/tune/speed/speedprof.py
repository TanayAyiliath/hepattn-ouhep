"""Per-step time breakdown (SPEEDUP investigation). --trainer.callbacks+=speedprof.StepProf ; SPEEDPROF_OUT=<csv>.
Times (cuda-synchronised, rank 0) per optimizer step: data (prev batch end -> batch start), forward (MaskFormer.forward:
encoder + decoder), loss (MaskFormer.loss incl. matching), matcher (Matcher.forward: cost -> LAP, part of loss),
other_step (rest of training_step: predict/log every 50, aggregation), backward, optim (clip + Lion step + schedulers,
from on_before_optimizer_step to batch end), total; plus n_hits (encoder input) and n_valid_queries.
"""
import csv, os, time
import torch
from lightning.pytorch.callbacks import Callback


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class StepProf(Callback):
    def __init__(self):
        super().__init__()
        self.t = {}; self.acc = {}; self.f = None; self.prev_end = None

    def _wrap(self, obj, name, key):
        fn = getattr(obj, name)
        def w(*a, **k):
            _sync(); t0 = time.perf_counter()
            out = fn(*a, **k)
            _sync(); self.acc[key] = self.acc.get(key, 0.0) + time.perf_counter() - t0
            return out
        setattr(obj, name, w)

    def on_train_start(self, trainer, pl_module):
        m = pl_module.model
        self._wrap(m, "forward", "forward"); self._wrap(m, "loss", "loss"); self._wrap(m.matcher, "forward", "matcher")
        dec = getattr(m, "decoder", None)
        if dec is not None and getattr(dec, "dynamic_queries", False):
            fn = dec.initialize_dynamic_queries
            def iq(x, _fn=fn):
                emb, valid = _fn(x)
                self.acc["n_queries"] = int(valid.sum())
                return emb, valid
            dec.initialize_dynamic_queries = iq
        mf = m.matcher.forward
        def mshape(costs, *a, _f=mf, **k):
            self.acc["cost_shape"] = "x".join(str(d) for d in costs.shape)
            obj = a[0] if a else k.get("object_valid_mask")
            if obj is not None:
                self.acc["n_targets"] = int(obj[0].sum())
            return _f(costs, *a, **k)
        m.matcher.forward = mshape
        if trainer.is_global_zero:
            p = os.environ.get("SPEEDPROF_OUT", "speedprof.csv")
            self.f = open(p, "w", newline=""); self.w = csv.writer(self.f)
            self.w.writerow(["global_step", "data", "forward", "loss", "matcher", "other_step", "backward", "optim", "total", "n_hits", "n_queries", "n_targets", "cost_shape", "solver"])

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        _sync(); now = time.perf_counter()
        self.t = {"start": now, "data": (now - self.prev_end) if self.prev_end else float("nan")}
        self.acc = {}
        try:
            inputs = batch[0]; k = [x for x in inputs if x.endswith("_valid")]
            self.t["n_hits"] = int(inputs[k[0]].sum()) if k else -1
        except Exception:
            self.t["n_hits"] = -1

    def on_before_backward(self, trainer, pl_module, loss):
        _sync(); self.t["bb"] = time.perf_counter()

    def on_after_backward(self, trainer, pl_module):
        _sync(); self.t["ab"] = time.perf_counter()

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        _sync(); self.t["bo"] = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        _sync(); end = time.perf_counter(); self.prev_end = end
        if self.f is None:
            return
        t = self.t; fwd = self.acc.get("forward", 0); los = self.acc.get("loss", 0)
        step = t.get("bb", end) - t["start"]
        self.w.writerow([trainer.global_step, round(t["data"], 4), round(fwd, 4), round(los, 4), round(self.acc.get("matcher", 0), 4),
                         round(step - fwd - los, 4), round(t.get("ab", 0) - t.get("bb", 0), 4), round(end - t.get("bo", end), 4),
                         round(end - t["start"], 4), t.get("n_hits", -1), self.acc.get("n_queries", -1), self.acc.get("n_targets", -1),
                         self.acc.get("cost_shape", ""), getattr(pl_module.model.matcher, "solver", "")])
        self.f.flush()

    def teardown(self, trainer, pl_module, stage):
        if self.f:
            self.f.close()
