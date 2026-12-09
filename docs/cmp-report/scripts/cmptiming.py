"""cmp timing (SPEC/T: one 1-GPU job, best checkpoint of each s42 run). Used by ~/research-log/cmp/timing.sh.

Callback CmpTiming, registered AFTER mdiag.EncDecTimer (which times encoder / decoder / whole forward per real val event):
  * per real event: peak GPU memory (torch.cuda.max_memory_allocated, reset at batch start) -> CMPT_OUT_MEM (csv)
  * at test end: scaling sweep on synthetic events of N hits, N in CMPT_SIZES (default 13000 20000 40000 60000).
    Each synthetic event = the first real val event's hits resampled with replacement (torch.randint, seed 0) to N hits
    (every per-hit input tensor gathered with the same index), so the feature distribution is real; real F3-filtered
    events have 7.8k-16.9k hits, so 20k-60k are extrapolations of the input size only.
    CMPT_WARM (3) untimed calls, then CMPT_REPS (10) timed calls; median encoder / decoder / forward ms and peak memory.
    Same autocast (bf16) and compiled modules as the test loop.
    -> CMPT_OUT_SWEEP (csv)
"""

import csv
import os
import statistics

import torch
from lightning import Callback


class CmpTiming(Callback):
    def __init__(self) -> None:
        super().__init__()
        self.sizes = [int(s) for s in os.environ.get("CMPT_SIZES", "13000 20000 40000 60000").split()]
        self.warm = int(os.environ.get("CMPT_WARM", "3"))
        self.reps = int(os.environ.get("CMPT_REPS", "10"))
        self.mem_rows, self.first_inputs = [], None

    def on_test_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        torch.cuda.synchronize()
        inputs = batch[0]
        n = int(inputs["hit_valid"].shape[1]) if "hit_valid" in inputs else -1
        self.mem_rows.append((batch_idx, n, torch.cuda.max_memory_allocated() / 2**20))
        if self.first_inputs is None:
            self.first_inputs = {k: v.detach().clone() for k, v in inputs.items() if torch.is_tensor(v)}

    def _timed(self, store, key, fn):
        def run(*args, **kwargs):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            out = fn(*args, **kwargs)
            e.record()
            store.setdefault(key, []).append((s, e))
            return out
        return run

    def on_test_end(self, trainer, pl_module):
        warm_ev = int(os.environ.get("ENCDEC_WARM", "10"))
        out = os.environ.get("CMPT_OUT_MEM")
        if out:
            with open(out, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["batch_idx", "n_hits", "peak_mem_MiB"])
                w.writerows(self.mem_rows[warm_ev:])
        rows = self.mem_rows[warm_ev:]
        if rows:
            print(f"[cmpt] real events={len(rows)} peak mem MiB median {statistics.median(r[2] for r in rows):.0f} "
                  f"max {max(r[2] for r in rows):.0f}", flush=True)
        if self.first_inputs is None:
            return
        model = pl_module.model
        model.eval()
        ev = {}
        orig = {}
        for name in ("encoder", "decoder"):
            m = getattr(model, name)
            orig[name] = m._compiled_call_impl  # noqa: SLF001
            inner = m._compiled_call_impl if m._compiled_call_impl is not None else m._call_impl  # noqa: SLF001
            m._compiled_call_impl = self._timed(ev, name, inner)  # noqa: SLF001
        fwd = self._timed(ev, "forward", model.forward)
        real = self.first_inputs
        n_real = int(real["hit_valid"].shape[1])
        g = torch.Generator(device="cpu").manual_seed(0)
        res = []
        try:
            for n in self.sizes:
                idx = torch.randint(0, n_real, (n,), generator=g).to(real["hit_valid"].device)
                x = {k: (v.index_select(1, idx) if v.dim() >= 2 and v.shape[1] == n_real else v) for k, v in real.items()}
                times = {"encoder": [], "decoder": [], "forward": []}
                peaks = []
                try:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        for i in range(self.warm + self.reps):
                            ev.clear()
                            torch.cuda.synchronize()
                            torch.cuda.reset_peak_memory_stats()
                            fwd(x)
                            torch.cuda.synchronize()
                            if i >= self.warm:
                                for k in times:
                                    times[k].append(sum(s.elapsed_time(e) for s, e in ev.get(k, [])))
                                peaks.append(torch.cuda.max_memory_allocated() / 2**20)
                    r = {"n_hits": n, **{f"{k}_ms": statistics.median(v) for k, v in times.items()}, "peak_mem_MiB": max(peaks), "error": ""}
                except torch.OutOfMemoryError as e:  # report, keep going with the other sizes
                    torch.cuda.empty_cache()
                    r = {"n_hits": n, "encoder_ms": float("nan"), "decoder_ms": float("nan"), "forward_ms": float("nan"),
                         "peak_mem_MiB": float("nan"), "error": f"OOM: {str(e)[:120]}"}
                res.append(r)
                print(f"[cmpt] sweep {r}", flush=True)
        finally:
            for name in ("encoder", "decoder"):
                getattr(model, name)._compiled_call_impl = orig[name]  # noqa: SLF001
        out = os.environ.get("CMPT_OUT_SWEEP")
        if out:
            with open(out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
                w.writeheader()
                w.writerows(res)
