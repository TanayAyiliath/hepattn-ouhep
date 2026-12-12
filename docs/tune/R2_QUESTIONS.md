# Phase 2-B answers (2026-12-12)

## 3. Gradient clipping: ON everywhere (norm, 0.1)
- cmpB_s42 `merged_fit.yaml:97-98`: `gradient_clip_val: 0.1`, `gradient_clip_algorithm: null` -> Lightning's default
  `"norm"` (lightning/pytorch/core/module.py:1213: `self.trainer.gradient_clip_algorithm or "norm"`). Same in every
  Track S run (e.g. tuneS2_s42 `merged_fit.yaml:98-99`; the gate allows no difference here).
- Paper branch 454d879 `tracking-eta4-pt600-epochs.yaml:77`: `gradient_clip_val: 0.1`, no algorithm -> norm.
- It is active on every step: pre-clip total grad norm (steps.csv, all 7,080 steps) tuneS2_s42 min 2.05, median 4.6,
  max 1.0e4; tuneS6_s42 median 10, max 1.0e13; tuneS6_s2 min 1.07. So 100% of steps are clipped to norm 0.1.
- => T3 (S2 + clip 1.0) and T4 (S6 + clip 1.0) skipped as instructed. Note: clip 1.0 would be LOOSER than what runs now.
  With Lion (sign update) a uniform rescale of the gradient changes only the momentum mix, not the sign of a single
  step, which may be why clipping did not stop S6's val blow-ups.

## 4. OneCycle settings (torch OneCycleLR, built in ModelWrapper.configure_optimizers; same code in both branches)
div_factor = max/initial, final_div_factor = initial/end (so the final LR = initial/final_div_factor = `end`),
anneal_strategy cos (default), three_phase false, cycle_momentum true (Lion beta1 0.95 -> 0.85 -> 0.95),
total_steps = trainer.estimated_stepping_batches (30 epochs x steps/epoch), interval step. Lion wd 1e-5, clip 0.1.

| | initial | peak | final | div_factor | final_div_factor | pct_start | warm-up steps | total steps |
|---|---|---|---|---|---|---|---|---|
| cmpB | 1e-7 | 5e-5 | 1e-5 | 500 | 0.01 | 0.02 | 425 | 21,240 (708 x 30, 2 GPU) |
| S2 (x4) | 4e-7 | 2e-4 | 4e-5 | 500 | 0.01 | 0.02 | 425 | 21,240 |
| T1 | 4e-5 | 2e-4 | 4e-5 | 5 | 1 | 0.02 | 425 | 21,240 |
| paper | 1e-5 | 5e-5 | 1e-5 | 5 | 1 | 0.02 | ~5,100 (if 8,500 events) | 30 x N_train (1 GPU, batch 1) |

## 5. Paper branch data
- `data.train_dir/val_dir/test_dir: /share/rcif2/pduckett/data/prepped/{train,val,test}/` (Isambard, not accessible),
  `num_train/num_val/num_test: -1` (= every file in those dirs). Filter outputs: `HF-pix-600MeV-eta4_20260214-T195401/
  epoch=070-val_loss=0.20153_{train,val,test}_eval.h5`.
- No event lists or split script in the branch (searched configs, README, submit scripts): the counts are not
  recoverable from the repo. The paper text gives 8,500 training events; Kaggle has 8,850 labelled events in total, so
  at most ~350 were left for val + test (our extended split: 7080/885/885).

## 6. Does our optimizer honour mamba_ssm's `_no_weight_decay`? No (before cc5a988)
- `ModelWrapper.configure_optimizers` built `optimizer(self.model.parameters(), lr=initial, weight_decay=wd)`: one group,
  weight decay on every tensor. cmpB/S cells: Lion, weight_decay 1e-5 (decoupled, x LR), so the effect was tiny but present.
- mamba_ssm flags 48 tensors (`A_log`, `D`, `dt_bias` of the 16 Mamba2 mixers: 8 layers x fwd/bwd) with `_no_weight_decay`;
  nothing in hepattn reads the flag.
- cc5a988 adds opt-in `lrs_config.wd_exclude`: no decay for flagged tensors, names A_log/D/dt_bias, and ndim < 2 (norms,
  biases): 190 of 282 tensors (47k of 8.44M params) without decay. Used only by A1-A3; default unchanged.
