# PIX06_DIFF: pix06-cmp configs (attention vs Mamba, paper setup on our data)

Paper: Duckett, Van Stroud et al., arXiv 2606.17631; code `pippa/hepattn-dq-gcp` @ 454d879,
config `src/hepattn/experiments/trackml/configs/tracking-eta4-pt600-epochs.yaml` (Pix0.6, DQ + mask attention).
Ours (branch `pix06-cmp`): `configs/cmp-attn.yaml` and `configs/cmp-mamba.yaml`, generated from the paper file by
`~/research-log/tune/pix06cmp/make_cmp.py` (text edits, each tagged `# [CMP]` in the YAML).
Diffs below are on **resolved** configs (`run_tracking.py fit --print_config`, all defaults filled in):
paper resolved with the unmodified paper code (detached 454d879), ours with pix06-cmp.

| file | sha256 |
|---|---|
| cmp-attn.yaml | 755c1285e63e8f42225332159db352c6928dcfa83c88fb6f7780db27ba2f91f5 (Part A: 9c397dfa...) |
| cmp-mamba.yaml | 8b84328ab38a59e2b7473d60176839ad59c85b7a13ac869b58edd77b8c3e59fc (Part A: be1e3226...) |
| resolved paper / attn / mamba | deec8481... / 27fdba5a... / c0cf9e06... (Part A: cdd6319c... / a277b896..., before StepCheckpoint) (`~/research-log/tune/pix06cmp/resolved_*.yaml`) |

## (i) cmp-attn vs cmp-mamba: encoder block only
All 18 differing resolved keys are under `model.model.init_args.encoder`. The raw YAML files differ only in the
`encoder:` block (`diff cmp-attn.yaml cmp-mamba.yaml`). Per-run values (name, output dir, seed) are set by the job
and are the same for both models.

| key | cmp-attn | cmp-mamba |
|---|---|---|
| `model.model.init_args.encoder.class_path` | hepattn.models.Encoder | hepattn.models.mamba_encoder.MambaEncoder |
| `model.model.init_args.encoder.init_args.attn_kwargs.bias` | False | <absent> |
| `model.model.init_args.encoder.init_args.attn_type` | flash | <absent> |
| `model.model.init_args.encoder.init_args.bidir_mode` | <absent> | split |
| `model.model.init_args.encoder.init_args.bidirectional` | <absent> | True |
| `model.model.init_args.encoder.init_args.d_conv` | <absent> | 4 |
| `model.model.init_args.encoder.init_args.d_state` | <absent> | 64 |
| `model.model.init_args.encoder.init_args.expand` | <absent> | 2 |
| `model.model.init_args.encoder.init_args.headdim` | <absent> | 64 |
| `model.model.init_args.encoder.init_args.hybrid_norm` | True | <absent> |
| `model.model.init_args.encoder.init_args.num_register_tokens` | None | <absent> |
| `model.model.init_args.encoder.init_args.qkv_norm` | False | <absent> |
| `model.model.init_args.encoder.init_args.score_mod` | None | <absent> |
| `model.model.init_args.encoder.init_args.use_mem_eff_path` | <absent> | False |
| `model.model.init_args.encoder.init_args.value_residual` | False | <absent> |
| `model.model.init_args.encoder.init_args.window_size` | 512 | <absent> |
| `model.model.init_args.encoder.init_args.window_wrap` | True | <absent> |
| `model.model.init_args.encoder.init_args.wrap` | <absent> | 256 |

Encoder parameters (built from the resolved configs, CPU):
| encoder | parameters |
|---|---|
| attention (paper): 8 layers, dim 256, flash, window 512 wrap, hybrid norm, SwiGLU | **5,270,016** |
| Mamba: BiMamba2 split (fwd scans channels 0-127, bwd 128-255), 8 layers, dim 256, d_state 64, expand 2, headdim 64, wrap 256, SwiGLU | **5,042,368** (-4.3%) |

Everything outside the encoder (input net, posenc, decoder, tasks) is the same module tree in both models.

## (ii) cmp-attn vs the paper config
35 differing resolved keys (all apply identically to cmp-mamba; 33 at Part A, +2 for StepCheckpoint on 2026-12-13):

| key(s) | paper | cmp-attn | reason |
|---|---|---|---|
| `data.train_dir / val_dir / test_dir` | /share/rcif2/pduckett/data/prepped/{train,val,test}/ | /ourdisk/.../tune/data_pix_ext/{train,val,test}/ | our data and split: Kaggle train_1-5, 7080 / 885 / 885 events |
| `data.hit_eval_train / val / test` | paper filter HF-pix-600MeV-eta4, epoch 70 | our filter F4x (epoch 19) eval h5 for the same three splits | our filter (retrained on data_pix_ext) |
| `data.hit_filter_threshold` | 0.1 | 0.1 (unchanged) | F4x at 0.10 keeps 99.06% of reco particles on val_ext, 21.2k hits/event (paper 20.3k) |
| `data.num_workers` | 10 | 0 | fix: forked DataLoader workers + matcher process pool deadlocked (SPEEDUP.md) |
| `data.input_dtype` (new key) | (hard-coded fp16) | float32 | fix: fp32 inputs, so phi has far fewer ties for the stable sort; also needed for Mamba's recurrent state |
| `data.feature_clip.charge_frac` (new key) | (none) | 1.0 | fix: 2 hits with raw charge_frac 5.6e5 / 7.2e5 (inf in fp16) |
| `data.strict_finite_inputs` (new key) | (none) | false (default) | fix: warns on non-finite inputs after the cast |
| `trainer.devices` | 1 | 2 | **known deviation, T decision 2026-12-13**: see Training setup |
| `trainer.strategy` | auto | ddp | with 2 devices |
| `trainer.callbacks[Checkpoint].save_last` | (forced off) | true | last.ckpt for the resume slots (48 h limit); save_top_k -1 as upstream |
| `trainer.callbacks[StepCheckpoint]` (added, 2 keys) | - | every_n_train_steps 500 | T 2026-12-13: overwrite last.ckpt every 500 steps so a run on shared ouhep_gpu nodes can be stopped at short notice (loses <= 500 steps); saves nothing else. A mid-epoch resume keeps step / batch counters (LR schedule unchanged); that epoch re-draws its remaining batches from the start of its sampler order (loader not resumable) |
| `trainer.callbacks[EarlyStopping]` (added) | - | monitor val/loss, check_finite true, patience 1000 | NaN guard: stops on a non-finite val loss, never on a plateau |
| `trainer.callbacks[TrackDiag / MemProbe / StageLog / LossCSV]` (added) | - | logging only | steps.csv heartbeat (stall watchdog), per-step loss / LR / grad norm, peak memory |
| `trainer.default_root_dir`, `trainer.logger.init_args.offline_directory` | ./logs/, - | /ourdisk/.../pix06cmp/ | outputs; Comet offline (no API key on the nodes); per run set by the job |
| `name` | TRK-v8-eta4-pt600-epochs30 | pix06-cmp | label; per run set by the job |

Unchanged from the paper (checked in the resolved diff): seed_everything 42 (s3 runs: 3), Pix0.6 cuts (pT > 0.6,
|eta| < 4, >= 3 hits), pixel volumes [7, 8, 9], N_max 4000, inputs and InputNet / posenc, dim 256, the decoder
(3 layers, dynamic queries from hits, mask attention, unmask_all_false true, CustomLayerNorm, hybrid norm, SwiGLU),
first-hit task (threshold 0.3), task losses and weights, Lion with OneCycle 1e-5 -> 5e-5 -> 1e-5, pct_start 0.02,
weight decay 1e-5, gradient_clip_val 0.1, bf16-mixed, 30 epochs, Compile callback, matcher scipy + adaptive (lap1015),
parallel process pool, n_jobs 3, the PredictionWriter / InferenceTimer / MemoryStats callbacks.

Code-level fixes (not visible as config keys) are listed in PIX06_PORT.md. They are the same code for both models.

## Training setup (T decision 2026-12-13)
| | paper | pix06-cmp (both models) |
|---|---|---|
| devices | 1 GPU | 2 GPUs, DDP, one node |
| batch per GPU | 1 event (DataLoader batch_size=None) | 1 event |
| accumulate_grad_batches | 1 (default) | 1 (default) |
| effective batch | **1 event / optimizer step** | **2 events / optimizer step** |
| optimizer steps per epoch | 7080 (on our train set) | 3540 |
| LR schedule | OneCycle over 30 epochs | same config, not rescaled; OneCycle over 30 x 3540 steps |

**Known deviation from the paper:** effective batch 2 instead of 1, and half the optimizer steps per epoch at the same
LR values. Accumulation can only raise the effective batch, so 2-GPU DDP cannot reproduce batch 1. T chose
2 GPUs, batch 1 per GPU, no accumulation, the paper's LR unchanged, applied identically to attn and Mamba.

**GPUs (T 2026-12-13):** all four fits, their resumes, the test_ext evaluation and the timing run on one GPU type,
RTX Pro 6000 Blackwell (2 per node; `gpu` c1091-c1093, `ouhep_gpu` c1089-c1090). At most one of our jobs on ouhep_gpu
at a time. H100 was the first choice but could not start a 2-GPU job before about 2026-12-16.

**Paper data counts (added 2026-12-15):** the paper config sets num_train / num_val / num_test = -1 (all files in
`/share/rcif2/pduckett/data/prepped/{train,val,test}/`, not accessible); the branch has no event lists or split script.
The paper text gives 8,500 training events; Kaggle train_1-5 holds 8,850 labelled events, so at most ~350 remain for
val + test. Ours: 7,080 / 885 / 885 (all 8,850; seed 20261210). With the paper's own data, its optimizer steps per
epoch would be ~8,500 (not the 7,080 "on our train set" above); our 3,540 x 30 = 106,200 steps are ~42% of its ~255k.
