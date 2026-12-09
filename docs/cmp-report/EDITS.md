# EDITS: cmp-v1 (4f11636, branch mamba-ssm) vs upstream samvanstroud/hepattn 1df05cc

`git diff 1df05cc cmp-v1`: 71 files, +16,249 / -11,553 (pixi.lock is ~22.7k of those lines). 44 commits.
Full diff (pixi.lock excluded): `EDITS_full.diff`; per-file stats: `EDITS_stat.txt`.
One line of rationale per edit. Every edit with a behaviour change is off by default or only active through config, except the stable argsort.

## 1. Fixes needed to train (symptom -> fix)
| file | edit | symptom it fixed (commit) |
|---|---|---|
| models/matcher.py | `solve_scipy`: `np.nan_to_num(cost, nan=1e6, ±inf=±1e6)` | scipy `linear_sum_assignment` raises on NaN costs; empty predicted/true masks give 0/0 in mask_dice (760249d) |
| configs/tracking.yaml | matcher `adaptive_solver false, n_jobs 1, parallel_solver false` (was adaptive, n_jobs = num_dec_layers, process pool) | tracking fit hung near batch 500; the matcher's process-pool solver was one of two suspects (0706f98) |
| configs/tracking.yaml | `num_workers 10 -> 0` | the same hang; the other suspect was the dataloader workers (a benchmark F3 fit also deadlocked in a worker) (0706f98) |
| configs/{tracking,filtering}.yaml | + `EarlyStopping(val/loss, check_finite true, patience 1000)` | Run 0 filter kept training 66 epochs with val/loss NaN; now stops at the first non-finite epoch, otherwise never stops (760249d) |
| utils/cli.py | `get_best_epoch` skips checkpoints whose name has no finite `loss=`; empty `--ckpt_path` raises | filter eval picked nothing from a `val_loss=nan` ckpt and silently fell back to `configs/ckpts` (760249d) |
| callbacks/prediction_writer.py | `_resolve_num_queries` returns 0 for models without a decoder | filter (HitFilter, no decoder) eval crashed in PredictionWriter (760249d) |
| experiments/trackml/data.py | `input_dtype` (default float16 = upstream) | fp16 cast overflowed charge_frac in 2 train events (inf -> NaN loss under 16-mixed) and created phi ties; all cmp runs use float32 (760249d) |
| experiments/trackml/data.py | `feature_clip` (default none), non-finite input check after the cast (`strict_finite_inputs`) | raw charge_frac 5.6e5 / 7.2e5 in events 001266 / 001532; cmp runs clip charge_frac at 1.0 (7cef1ad) |
| callbacks/checkpoint.py | `save_top_k`, `save_last` configurable (defaults = upstream -1 / False) | no last.ckpt to resume from after a hang; top-3 + last for all cmp runs (915dd01) |
| models/encoder.py | `argsort(..., stable=True)` | 17,014 duplicate fp32 phi values in the 354 val events (every event has ties): tie order could differ between runs; makes hit order deterministic for A (Mamba encoder was already stable) (4f11636) |

## 2. Filter changes (F3)
No filter source code changes beyond section 1. F3 = filtering.yaml + bf16-mixed, `input_dtype float32`, `feature_clip {charge_frac: 1.0}`, cuts pT > 0.6 / abs eta < 2.5 (matched to tracking), 80 epochs, top-3 + last, set by CLI/yaml overrides outside the repo. See FILTER.md.
| file | edit | rationale |
|---|---|---|
| configs/filtering.yaml | data paths -> /ourdisk data_all | local dataset (cc6109b) |
| configs/filtering.yaml | + EarlyStopping NaN guard | as section 1 |
| trackml/diag_filter_cpu.py (new) | CPU forward/NaN diagnostics per input dtype | located the 2 overflowing events |

## 3. Mamba encoder
| file | edit | rationale |
|---|---|---|
| models/mamba_encoder.py (new, 176 lines) | `BiMamba2`, `MambaEncoderLayer`, `MambaEncoder` | drop-in for hepattn.models.Encoder (same forward signature, sort/unsort inside); see MAMBA_IMPL.md (d623f6a, d99717c, d033b20) |
| same | scan length padded to a multiple of 16 with circular context | Triton OutOfResources (108,032 > 101,376 B smem) at mixed event sizes on RTX PRO 6000 (be83b11) |
| same | Mamba args explicit, not **kwargs | jsonargparse rejected `d_state` in yaml (baf49b2) |
| same | `bidir_mode` full / split, `use_mem_eff_path` (needs causal_conv1d, absent -> clear ImportError) | split = parameter-matched to attention (5.04 M vs 5.27 M) (d033b20, 8f16ed8) |
| same | `wrap == 0`: zero length padding, no circular context | non-periodic sort keys (eta, model C) (a8c6a20) |
| tests/models/test_mamba_encoder.py (new) | shape/finite/backward at 100-60,000 hits, mixed lengths, sort/unsort round trip, tie handling, variants | GPU unit-test gate run before every B/C pf |
| pyproject.toml | pixi feature + env `mamba` (mamba-ssm 2.3.2.post1 wheel, cu12 torch2.9); platforms linux-64 only | the mamba_ssm wheel is linux-x86_64 only (d623f6a) |
| pixi.lock | relocked for the mamba env | follows pyproject |

## 4. Scripts and configs
| path | edit | rationale |
|---|---|---|
| configs/tracking.yaml | data paths -> /ourdisk data_all | local dataset (cc6109b) |
| configs/tracking-cmp-{A,B,C}.yaml (new) | made by ~/research-log/cmp/make_configs.py from Run 0's config (= a1000 + F3 h5); differ only in encoder block, input_sort_field, wrap, name | the 3 comparison arms; diff gate enforces it (4f11636) |
| configs/tracking-mamba*.yaml, filtering-mamba*.yaml (new) | M2-M4 configs (encoder + name changed from the benchmark yamls) | earlier Mamba studies (a53866e, 8266f8b) |
| trackml/submit/*.sbatch (4 new) | data prep and filter jobs with local paths | cluster jobs (06aa106) |
| trackml/diag_ordering.py (new) | hit-order diagnostics | phi tie / order checks |
| scripts/mamba/* (36 new) | job wrappers, 20-min stall watchdog (lib.sh), step/epoch diag callbacks (mdiag.py, hepdiag.py), LR/finite check (check_steps.py), config diff (cfgdiff.py), encoder bench, enc/dec timing, eval sanity, gates | run infrastructure, no model logic |
