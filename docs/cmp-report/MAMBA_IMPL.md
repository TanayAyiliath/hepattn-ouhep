# Mamba encoder implementation (models B and C)

## Files added
- `src/hepattn/models/mamba_encoder.py`: `BiMamba2` (mixer), `MambaEncoderLayer`, `MambaEncoder`.
- `tests/models/test_mamba_encoder.py`: unit tests (run as a GPU gate at the start of every B/C pre-flight).
- `src/hepattn/experiments/trackml/configs/tracking-cmp-B.yaml`, `tracking-cmp-C.yaml` (and the earlier tracking-/filtering-mamba*.yaml).
- `pyproject.toml` / `pixi.lock`: pixi env `mamba` = default env + `mamba-ssm 2.3.2.post1` (cu12, torch 2.9). torch 2.9.1+cu128, flash-attn 2.8.3, lightning 2.5.2, triton 3.5.1 are the same as the default env. causal_conv1d is not installed, so `use_mem_eff_path` is false.
- No other model file changed for Mamba: MaskFormer only needs `encoder.attn_type`, which MambaEncoder sets to "mamba".

## Architecture (B and C, as configured)
| item | value |
|---|---|
| layers | 8 x `MambaEncoderLayer` = Residual(BiMamba2) then Residual(Dense SwiGLU); pre-norm CustomLayerNorm, same Residual/Dense as the attention Encoder |
| dim | 256 |
| bidir_mode | split: forward Mamba2 scans channels [:128] in hit order, backward Mamba2 scans channels [128:] in reversed order; outputs concatenated back to 256 |
| per-direction Mamba2 | d_model 128, d_state 64, headdim 64, expand 2 (d_inner 256, 4 heads), d_conv 4, mem-eff path off |
| parameters | encoder 5,042,368 (attention encoder of A: 5,270,016; "full" mode would be 10,072,448) |
| sort | `argsort(x_sort_value.float(), stable=True)` on the hit sort key (B: phi, C: eta); gather embeddings and kv_mask; padded hits zeroed |
| wrap (B) | 256: the scanned sequence is [last 256 hits, all hits, first 256 + extra hits] (circular in phi); padding sliced off after the scan |
| wrap (C) | 0: no circular context (eta is not periodic); only zero padding at the end |
| length padding | scanned length padded to a multiple of 16 (Triton seqlen specialization vs mamba_ssm's autotune key; fixed OutOfResources at 60k hits) |
| unsort | `argsort(x_sort_idx)`, gather back, so the decoder sees hits in the original input order, as with the attention encoder |
| compile | `MambaEncoder.forward` is `@torch.compiler.disable`; Mamba's Triton kernels run eagerly, the decoder is compiled as for A |

Model A (reference): `hepattn.models.Encoder`, 8 layers, dim 256, flash attention, sliding window 512 with wrap, hybrid_norm, hits sorted by phi (stable argsort).

## Config keys (tracking-cmp-B.yaml, `model.model.init_args.encoder`)
```yaml
encoder:
  class_path: hepattn.models.mamba_encoder.MambaEncoder
  init_args: {num_layers: 8, dim: 256, norm: CustomLayerNorm, dense_kwargs: {activation: SwiGLU},
              d_state: 64, headdim: 64, bidirectional: true, wrap: 256, bidir_mode: split, use_mem_eff_path: false}
```
C: `wrap: 0` and `model.model.init_args.input_sort_field: eta` (A/B: phi). Defaults not written in the yaml: expand 2, d_conv 4.

## Call path
1. `run_tracking.py fit --config tracking-cmp-B.yaml` -> `hepattn.utils.cli.CLI` (LightningCLI, jsonargparse) resolves `class_path`s.
2. Model build: `TrackMLTracker(model=MaskFormer(input_nets, encoder=MambaEncoder(...), decoder=MaskFormerDecoder(...), tasks, input_sort_field=phi))`. `MambaEncoder.__init__` builds 8 layers; each `BiMamba2.__init__` lazily imports `mamba_ssm.Mamba2` and builds fwd/bwd Mamba2(d_model=128, ...).
3. Forward (`MaskFormer.forward`): input nets embed hits -> `x["key_embed"]` [1, N, 256]; with batch size 1 and all hits valid, kv_mask is None; `x_sort_value = x["key_phi"]` (C: key_eta).
4. `MambaEncoder.forward(x, x_sort_value, kv_mask)`: stable sort -> 8 x [norm -> BiMamba2 (wrap/pad -> fwd scan on [:128], flipped bwd scan on [128:] -> concat -> slice) + residual -> norm -> SwiGLU Dense + residual] -> unsort.
5. Decoder: `MaskFormerDecoder` (2200 queries, cross-attention to the encoder output, mask/class heads), identical for A, B and C; loss, Hungarian matching (serial scipy) and metrics unchanged.
