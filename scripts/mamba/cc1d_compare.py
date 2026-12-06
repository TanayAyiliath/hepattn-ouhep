"""Item 1: causal_conv1d output check. Split MambaEncoder with the trained M4-pre-split encoder weights.

--mode ref  (pre-install: run WITHOUT the causal_conv1d overlay): saves fp32 and bf16-autocast outputs + input grads.
--mode post (WITH the overlay on PYTHONPATH): runs use_mem_eff_path False and True in bf16 autocast and compares with ref.
PASS for a setting if its relative L2 error vs the pre-install fp32 output (and input grad) is at most
2x the pre-install bf16 error vs fp32 (the bf16 noise floor), and also within 2x that floor of the pre-install bf16 output.
"""

import argparse
import json
import re
import sys

import torch
import yaml

from hepattn.models.mamba_encoder import MambaEncoder, causal_conv1d_available

CK = "/scratch/tanay/mamba/M4pre_split/fit/mamba-split_TRK-v8-3l-fast-fix-vec_20261205-T220434/ckpts/epoch=009-val_loss=1.56478.ckpt"
SIZES = (13000, 40000)


def build(memeff):
    cfg = yaml.safe_load(open(re.sub(r"/ckpts/.*", "/config.yaml", CK)))
    ia = dict(cfg["model"]["model"]["init_args"]["encoder"]["init_args"])
    ia["use_mem_eff_path"] = memeff
    ia.setdefault("dim", 256)
    enc = MambaEncoder(**ia)
    sd = torch.load(CK, map_location="cpu", weights_only=False)["state_dict"]
    esd = {}
    for k, v in sd.items():
        k = k.replace("_orig_mod.", "")
        if ".encoder." in k and k.startswith("model."):
            esd[k.split(".encoder.", 1)[1]] = v
    enc.load_state_dict(esd, strict=True)
    print(f"loaded {len(esd)} encoder tensors from ckpt; encoder init_args {ia}", flush=True)
    return enc.cuda().train()


def run(enc, n, bf16):
    g = torch.Generator(device="cuda").manual_seed(1000 + n)
    x = torch.randn(1, n, enc.dim, device="cuda", generator=g).requires_grad_(True)
    phi = torch.rand(1, n, device="cuda", generator=g) * 2 * torch.pi - torch.pi
    w = torch.randn(1, n, enc.dim, device="cuda", generator=g)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        y = enc(x, x_sort_value=phi)
    (y.float() * w).sum().backward()
    return y.detach().float().cpu(), x.grad.detach().float().cpu()


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["ref", "post"], required=True)
    p.add_argument("--dir", default="/scratch/tanay/mamba/cc1d")
    a = p.parse_args()
    print("causal_conv1d available:", causal_conv1d_available(), flush=True)
    if a.mode == "ref":
        if causal_conv1d_available():
            sys.exit("ref mode must run without causal_conv1d")
        enc = build(False)
        out = {}
        for n in SIZES:
            out[n] = {"fp32": run(enc, n, False), "bf16": run(enc, n, True)}
            enc.zero_grad(set_to_none=True)
        torch.save(out, f"{a.dir}/ref.pt")
        print("ref saved", flush=True)
        return
    if not causal_conv1d_available():
        sys.exit("post mode needs causal_conv1d on the path (overlay)")
    ref = torch.load(f"{a.dir}/ref.pt")
    res, ok_all = {}, {}
    for memeff in (False, True):
        enc = build(memeff)
        ok_all[memeff] = True
        for n in SIZES:
            y, gx = run(enc, n, True)
            enc.zero_grad(set_to_none=True)
            r32, r16 = ref[n]["fp32"], ref[n]["bf16"]
            floor_y, floor_g = rel(r16[0], r32[0]), rel(r16[1], r32[1])
            row = {"n": n, "memeff": memeff, "bf16_floor_y": floor_y, "bf16_floor_grad": floor_g,
                   "vs_fp32_y": rel(y, r32[0]), "vs_fp32_grad": rel(gx, r32[1]), "vs_prebf16_y": rel(y, r16[0]), "vs_prebf16_grad": rel(gx, r16[1])}
            row["pass"] = (row["vs_fp32_y"] <= 2 * floor_y and row["vs_fp32_grad"] <= 2 * floor_g
                           and row["vs_prebf16_y"] <= 2 * floor_y and row["vs_prebf16_grad"] <= 2 * floor_g)
            ok_all[memeff] &= row["pass"]
            print(json.dumps(row), flush=True)
            res[f"{n}_{memeff}"] = row
        del enc
        torch.cuda.empty_cache()
    json.dump({"rows": res, "pass": {str(k): v for k, v in ok_all.items()}}, open(f"{a.dir}/compare.json", "w"), indent=2)
    print("OUTPUT COMPARISON:", {f"use_mem_eff_path={k}": ("PASS" if v else "FAIL") for k, v in ok_all.items()}, flush=True)


if __name__ == "__main__":
    main()
