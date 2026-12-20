# SFC hit orderings on GPU: shared spec (cc-sfc, started 2026-12-12)

Question: can space-filling-curve (SFC) hit orders let the windowed encoder (attention, then Mamba) keep tracking
efficiency with a much smaller window? A new research line, separate from cc-mamba's tuning (~/research-log/tune).
Pre-authorised by T for 24 h from 2026-12-12 ~11:30 CT: worktrees/branches, commits, jobs (max 2 single-GPU jobs at
once), scripts. NOT allowed: touching ~/hepattn-cmp, ~/hepattn-tune or cc-mamba's jobs, downloading data, deleting
checkpoints, ouhep_gpu (c1089/c1090), full-detector (strip) runs.

## Code
- Branch `sfc-gpu` from tag `cmp-v1` (4f11636: 3x3 recipe + every cmp fix), worktree ~/hepattn-sfc.
  Ported: sfc-ordering 64af92f, b1b720f, 721c69a (conflict in data.py resolved: cmp's input_dtype path + non-finite
  check kept, sfc_* fields always fp32); multi-order argsort made stable on an fp32 key (as the single-order path);
  MambaEncoder multi-order (per layer: sort by key i % K, layer, unsort; padded hits re-zeroed); mamba-tune 50e4407
  (lrs_config.stop_after_epochs / total_steps, tunediag.LossCSV) for the tune S2 protocol. Every job records its commit.
- Env: the mamba pixi env, hepattn forced to ~/hepattn-sfc/src (pyboot/sitecustomize.py; the job asserts
  hepattn.__file__). Unit tests (tests/utils/test_sfc.py + the existing suite, not requiresdata) on a GPU node once per
  code tree: UNITTEST/<commit>.ok.

## Data / recipe (identical for every run)
- cmp data / filter / split: data_all 1416 train / 354 val, F3 outputs at threshold 0.1, pixel volumes 7-9, pT > 0.6,
  |eta| < 2.5, >= 3 hits, 2200 queries; bf16-mixed, fp32 inputs, feature_clip charge_frac 1.0, serial matcher,
  num_workers 0, EarlyStopping NaN guard (all from tracking-cmp-A/B.yaml at cmp-v1).
- Recipe = tune cell S2 (PHASE1_REPORT.md / S_SUMMARY.md): Lion, OneCycle 4e-7 -> 2e-4 -> 4e-5 (cmp LR x4),
  pct_start 0.02, wd 1e-5, grad clip 0.1 norm; the OneCycle spans 30 epochs and the fit stops after 10
  (lrs_config.stop_after_epochs 10). Why S2: it is the only cell with multi-seed evidence of a reliable val-loss drop
  (2/3 seeds at epoch 2, monotone val loss in all seeds). Round-2 cells (T6, A1-A3) have one finished seed each
  (s2/s3 still running on 2026-12-12) and A1-A3 need AdamW code that is not in cmp-v1; S6/T6 (LR x8) showed val-loss
  spikes in phase 1.
- 1 GPU (trainer.devices 1, 1416 steps/epoch, schedule 42,480 steps), batch 1, seeds 42 and 2.
  Note: tune S2 ran 2-GPU DDP (708 steps/epoch); here the same LR values at 1 GPU (as cmpR0 did for cmp's LR).
- GPU: any of A100 / H100 / L40S / Ada / RTX Pro 6000 in `gpu,sooner_gpu_test` (env-compatible); the GPU type is
  recorded per job (JOBS file, STATUS.md, results json). s/epoch is therefore only comparable within one GPU type.

## Runs (sfc<ID>_s<seed>)
| id | encoder | input_sort_field | window | wrap |
|---|---|---|---|---|
| E0 | attention (cmpA) | phi | 512 | window_wrap true (baseline at this recipe) |
| E1 | attention | phi | 64 | true |
| E2 | attention | [sfc_band0p5, sfc_band0p5_sh] | 64 | false |
| E3 | attention | [sfc_band0p5, sfc_band0p5_sh] | 32 | false |
| E4 | attention | sfc_hilbert7 | 64 | false |
| M0 | Mamba (cmpB) | phi | - | wrap 256 (baseline at this recipe) |
| M1 | Mamba | [sfc_band0p5, sfc_band0p5_sh] | - | wrap 0 |
- Band/Hilbert keys are not periodic in eta, so their encoders do not wrap (window_wrap false / wrap 0). phi orders keep
  cmp's wrap. The decoder is unchanged (its window settings are unused: local_strided_attn false).
- Multi-order: layer i uses key i % 2 (8 layers: band, shifted band, band, ...).
- Priority: E0, E2, E1, M0, M1, E3, E4 at seed 42, then the same at seed 2. Two lanes, one job at a time per lane.

## Work practices
1. source ~/.bashrc before every sbatch; never export CC/CXX/CFLAGS-style variables (label CMP_CC=cc-sfc); unset CC CXX.
2. Gate on the login node before submission (submit_run.sh -> run.sh gate): resolved fit config vs the matching cmp run
   (cmpA_s<seed> / cmpB_s<seed> merged_fit.yaml) may differ only in the recipe keys above (devices, LR x4,
   stop_after_epochs), order/window keys (input_sort_field, encoder window_size/window_wrap or wrap, data.inputs.hit with
   sfc_* appended), run name, paths and the LossCSV logging callback; and vs the arch baseline (E0 / M0, same seed)
   only order/window/name/paths. Full 42,480-step LR schedule rebuilt and checked.
3. Saved configs: configs/<run>.yaml (fit) and configs/<run>_eval.yaml (eval) before submission, sha256 in STATUS.md;
   the job aborts if its resolved config differs.
4. Pre-flight before every fit, in the same allocation (pffit): 20 train / 5 val steps on the real schedule
   (total_steps 42480), finite loss, logged LR == schedule, stop key works, ckpt + losses.csv written.
5. Stall watchdog: 45 min until the first epoch ends, then 20 min; HANGS.md; max 2 resumes (r1, r2) with restore
   checks; same node hangs twice -> EXCLUDE_NODES.
6. STATUS.md line after every job event: time | CMP_CC | job | run | event | node / GPU.
7. Obsidian note per run in obsidian/ (T's format; written at submission, rewritten after the eval); obsidian.tgz.
8. Eval: epoch-9 checkpoint (after 10 epochs), 354 val events, cmp pinned metrics.py / metrics_pt.py / eval_extra.py
   (eff_dm, fake_dm, eff_lhc, dup, pT and eta tables, val/p0.5_eff) -> results/<run>.json. Grep for "Sorter" before
   evaluating. Checkpoint chosen and scored on val (no separate test split).
9. Ckpts / logs: /ourdisk/hpc/ouhep/tanay/dont_archive/sfc/<run>/ (logs in .../sfc/logs/). No staging.

## Stop point
REPORT.md (runs x metrics, timing table, eff vs pT for E0 / E2 / E3, recommendation), commit, push if a PAT works,
then wait for T. No strip runs.

## Pinned / deviations (appended as they happen)
- 2026-12-12 12:00 tests/utils/test_sfc.py (commit 3480bed): the cherry-picked test `test_multi_order_encoder_matches_single_order[windowed=True]` failed on GPU (175/2048 tokens differ). Cause is by design: the single-order path wraps (pads) once before all layers, the multi-order path re-wraps per layer, so with window_wrap=True outputs differ near the seam. Split into: no-wrap multi-order == single-order (exact), and wrap differs only at the seam (tokens with rank in [w/2, n-w/2) match). All 15 test_sfc tests pass (L40S). No model code changed for this.
- Band/Hilbert attention runs E2-E4 use window_wrap=false (band keys are not cyclic); phi runs E0/E1 keep cmp's window_wrap=true. Mamba M1 uses wrap 0, M0 wrap 256 (cmp B).
- Full suite: per-file on sfc-gpu vs cmp-v1 base, no new failures. Pre-existing at cmp-v1 too: test_trackml_data.py / test_trackml_kinematics.py (need data/trackml/prepped), test_solvers.py::test_lap1015 (segfault), tide/test_roi_charge.py (numba missing; ignored).
- Recipe: tune cell S2 values on 1 GPU (Lion, OneCycle 4e-7 -> 2e-4 -> 4e-5, pct 0.02, wd 1e-5, clip 0.1, schedule of 30 epochs = 42,480 steps, stopped after 10 epochs via stop_after_epochs). This is the S2 LR/shape; the 10-epoch cut means the runs end at LR ~1.6e-4, not annealed.
- Eval uses the epoch=009 checkpoint (end of epoch 10), not best-val.
- Wall budget: first epoch includes the slow pre-drop phase (~10-18 s/step for the first several hundred steps, as cmpA_s42). Expect ~5-7 h per run; 7 runs per lane will not all fit in the 24 h window: seed 42 first by priority; whatever seed-2 runs finish are reported.
- 2026-12-12 15:14 (T): queue trimmed. Seed 42: all 7 runs. Seed 2: E0, E2, M0, M1 only (E1/E3/E4 s2 cancelled). REPORT.md is written once the 7 seed-42 runs are evaluated and updated when seed 2 finishes.
- 2026-12-12 20:29 (T): chain change. E0_s42 runs as its own chain; lane 1 (E1 -> M1 -> E4 s42) started without waiting; max 3 single-GPU jobs while E0 runs. Every run keeps a ckpt per epoch (<run>/keep/, wrapper copy of last.ckpt; Checkpoint top_k 3 unchanged). If a run has not reached epoch 10 when its last resume (r2) ends, its eval uses the best (lowest val loss) epoch, recorded in EVAL_EPOCH / results json eval_epoch. REPORT compares runs at matched epochs (val loss and val/p0.5_eff per epoch for all; eff_dm at the same epoch where a ckpt exists, via SFC_EVAL_EPOCH).
- 2026-12-13 20:46 Epoch convention: REPORT.md and results tables count epochs 1..10 (epoch k = after k epochs, step 1416k). Checkpoint names (epoch=NNN), EVAL_EPOCH, SFC_EVAL_EPOCH and STATUS '0-based' lines count from 0. The keeper test's 'best epoch 5' for E2 = epoch=005.ckpt = epoch 6 (val 4.34), consistent.
- 2026-12-19 21:08 (T) Eval gate fixed (sfc_job.sbatch SFC_SKIP_UNLESS list; eval gets FIT_DONE:diag_r2). Disk cleanup: eval h5 -> sfc/evals/<run>/, keep/ trimmed to epochs 3,5,10 + best val. E2_s2: no rerun, no eval.
