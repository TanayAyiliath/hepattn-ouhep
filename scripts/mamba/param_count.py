"""Encoder parameter counts (CPU): Mamba full/split vs the attention encoders of tracking.yaml and filtering.yaml, plus
split variants with other expand / num_layers for matching ~5.3 M."""
import yaml
from hepattn.models import Encoder
from hepattn.models.mamba_encoder import MambaEncoder

EXP = "src/hepattn/experiments/trackml/configs"
n = lambda m: sum(p.numel() for p in m.parameters())
TARGET = 5.27e6
rows = []
for y in ("tracking.yaml", "filtering.yaml"):
    ia = dict(yaml.safe_load(open(f"{EXP}/{y}"))["model"]["model"]["init_args"]["encoder"]["init_args"]); ia["dim"] = 256
    rows.append((f"attention ({y})", n(Encoder(**ia))))
base = dict(dim=256, dense_kwargs={"activation": "SwiGLU"}, d_state=64, headdim=64, wrap=256)
for mode in ("full", "split"):
    for memeff in (False, True):
        rows.append((f"mamba {mode} memeff={memeff} L8 expand2", n(MambaEncoder(num_layers=8, bidir_mode=mode, use_mem_eff_path=memeff, **base))))
for L in (8, 9, 10):
    for e in (2, 3, 4):
        if L == 8 and e == 2: continue
        rows.append((f"mamba split L{L} expand{e}", n(MambaEncoder(num_layers=L, bidir_mode="split", expand=e, **base))))
m = MambaEncoder(num_layers=1, bidir_mode="split", **base)
print("per-layer split breakdown:", {k: n(v) for k, v in m.layers[0].mixer.fn.named_children()} if hasattr(m.layers[0].mixer, "fn") else
      {k: n(v) for k, v in m.layers[0].named_children()})
print(f"{'encoder':45s} {'params':>11s} {'vs 5.27M':>9s}")
for k, v in rows:
    print(f"{k:45s} {v:11,d} {100 * (v / TARGET - 1):+8.1f}%")
