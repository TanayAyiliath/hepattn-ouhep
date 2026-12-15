# PIX06_PORT: what pix06-cmp adds to the paper code

Base: `pippa/hepattn-dq-gcp` @ 454d879 (paper code, unmodified). Branch `pix06-cmp`, worktree `~/hepattn-pix06`.
Rule (T): port only (a) the Mamba encoder and its config hooks and (b) the stability/data fixes. Every fix applies to
both models through the same code. Each new option defaults to upstream behaviour; the configs switch them on.

| commit | what | why | source (mamba-tune) | affects |
|---|---|---|---|---|
| a50b47a | `models/mamba_encoder.py` (MambaEncoder, BiMamba2: split bidirectional scan, circular wrap padding, scan length padded to a multiple of 16, stable fp32 sort, `torch.compiler.disable`), `tests/models/test_mamba_encoder.py`, pixi `mamba` feature/env (mamba-ssm 2.3.2.post1 wheel) | (a) the Mamba encoder; same call signature as `Encoder` (`x_sort_value`, `kv_mask`), so MaskFormer needs no change (no other config hook needed) | d623f6a, d99717c, be83b11, baf49b2, d033b20, 8f16ed8, a8c6a20 | cmp-mamba only |
| c28d24c | `Matcher.forward`: `np.nan_to_num(costs, nan=1e6, posinf=1e6, neginf=-1e6)` | NaN guard: empty masks give 0/0 in mask_dice. On mamba-tune the guard sat in `solve_scipy` only; the paper matcher (adaptive -> lap1015, process pool) bypasses that, so it is applied once before every solver path. No-op for finite costs | 760249d | both |
| c272031 | `Encoder` and `Sorter`: `argsort(key.float(), stable=True)` | stable fp32 phi sort: phi has ties (17k duplicate fp32 values in 4.2M hits; far more in fp16); an unstable sort orders ties differently per run. Same rule as MambaEncoder | d99717c | both (Sorter unused by these configs) |
| 50f01fb | `TrackMLDataset`: `input_dtype` (default float16 = upstream), `feature_clip`, non-finite input check (`strict_finite_inputs`) | fp32 inputs (fewer phi ties); charge_frac clip 1.0 (2 hits overflow fp16); loud warning on inf/NaN inputs | 760249d, 7cef1ad | both |
| 98228d9 | `Checkpoint(save_top_k=-1, save_last=False)` options; CLI: skip nan-loss ckpts when picking the best, reject an empty `--ckpt_path` | last.ckpt for resumes; NaN guard in checkpoint selection | 915dd01, 760249d | both |
| af46d52 | `lrs_config.total_steps` / `stop_after_epochs` (unset = upstream) | 20-step pre-flights that follow the full run's LR; staged stops. Not set in cmp-*.yaml | 50e4407 | both (pre-flight only) |
| cd0ae48 | `scripts/mamba/`: mdiag (TrackDiag, MemProbe, EncDecTimer), tunediag.LossCSV, hepdiag, check_steps, cfgdiff, epoch_diag, lib.sh | loss logging (per-step loss / LR / grad norm), steps.csv heartbeat for the 20-min stall watchdog, memory and encoder/decoder timing. Callbacks only, no model code | 6e9b0a0, 571a0fc, 50e4407, 885f997 | both |
| 102c634 | `tests/test_pix06_fixes.py` | tests for c28d24c (NaN costs on every solver / backend), c272031 (stable sort with ties), 98228d9 (defaults) | new | - |
| 72fd033 | `callbacks.StepCheckpoint` (last.ckpt every N optimizer steps, nothing else), `tests/callbacks/test_step_checkpoint.py`; both cmp configs use N = 500 | T 2026-12-13: stop at short notice on ouhep_gpu loses <= 500 steps; the test checks a mid-epoch resume continues at the saved step / batch with no extra steps | new | both |

Config-level fixes (cmp-attn.yaml = cmp-mamba.yaml outside the encoder): `num_workers: 0` (fork deadlock),
`input_dtype: float32`, `feature_clip: {charge_frac: 1.0}`, EarlyStopping `check_finite` (NaN guard),
Checkpoint `save_last: true`, StepCheckpoint every 500 steps, logging callbacks. See PIX06_DIFF.md.

Outside the code (job scripts, same for both): thread cap (OMP/MKL/OPENBLAS/NUMEXPR = cpus-per-task;
`torch.set_num_threads` in research-log `pyboot/sitecustomize.py`), node load logged at start, 20-min stall watchdog.
`num_workers 0` plus the matcher's spawn pool (upstream `get_context("spawn")`) is the spawn safety. bf16-mixed is the
paper's own setting.

Deliberately not ported: serial matcher (replaced by the paper matcher, T); k-Max-DeepLab and its decoder changes
(upstream main, not in the paper branch); AdamW `wd_exclude` / betas / `warmup_plateau` / `cycle_momentum` (tuning
options); `init_seed` / `data_seed` (mamba-seed); PredictionWriter HitFilter guard (filter-only; F4x is already
trained); our `paper_eval.py` adapter and the verbatim copy `paper_track_evaluate.py` (the paper branch carries its own
`eval/track_evaluate.py` and paper-compatible test output).

Unit tests: the full suite on 454d879 (unmodified) and on pix06-cmp, one GPU job; see RESULT below.

## Unit tests (job 36920085, 1x RTX Pro 6000, c1093, 2026-12-13): PASS
One pytest process per test file, on 454d879 (BASE, unmodified) and pix06-cmp 102c634 (HEAD), same env.
| | test cases | skipped | failing |
|---|---|---|---|
| BASE 454d879 | 899 | 69 | 22 |
| HEAD pix06-cmp | 939 (+40: Mamba encoder + port tests) | 83 (+14: Mamba `use_mem_eff_path` variants, need causal_conv1d, absent) | 22, **all also failing in BASE; 0 new** |
- `tests/models/test_mamba_encoder.py` and `tests/test_pix06_fixes.py` pass.
- The 22 baseline failures are the paper branch's own, the same in both trees:
  - CLD / ITk / TIDE data tests: test data not on OSCER; numba is missing for the optional tide extra.
  - TrackML data / kinematics / event-display tests: they expect `data/trackml/prepped/` with sample events and a gzipped CSV.
  - 3 `test_decoder` tests: local-strided / flex attention mask construction, which this MA config does not use.
  - `tests/matching/test_solvers.py` segfaults at `test_lap1015[150]` inside pytest on the GPU node.
- On the login node, `lap_late` and `lap_early` both solve all the test's square sizes (100-2450) and match scipy. The matcher registers only `lap_late`, which ran the 3000-step Pix0.6 pilot without a crash.
- Logs: /ourdisk/hpc/ouhep/tanay/dont_archive/pix06cmp/unittest/102c634/{BASE,HEAD}/.

## Unit tests after 72fd033 (2026-12-13)
72fd033 adds one class (`StepCheckpoint`, used only through the cmp configs) and its test; no existing code changed.
`tests/callbacks/test_step_checkpoint.py` PASS (login node, CPU). The full suite was not re-run (36920085 covers all other code).

## 33672ce (2026-12-15): opt-in AdamW support for the optimised-Mamba probes
Port of mamba-tune cc5a988: `lrs_config.wd_exclude` (second param group, weight decay 0 for `_no_weight_decay` /
A_log / D / dt_bias / ndim < 2), `lrs_config.betas`, `lrs_config.cycle_momentum` (default True). All default off.
Tests: `tests/models/test_wrapper_param_groups.py` (groups; A2 recipe keeps betas fixed and hits peak / final LR;
default still cycles momentum). The paper config, cmp-attn and cmp-mamba resolve byte-identically before and after
(ff744af9 / 27fdba5a / c0cf9e06).
