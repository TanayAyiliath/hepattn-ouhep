# Hit filter: F1 -> F2 -> F3 (the filter every cmp run uses)

All numbers: 354 val events, threshold 0.1. "Tracking targets" = particles with pT > 0.6 GeV, |eta| < 2.5, >= 3 hits in volumes 7/8/9 before filtering. Filter checkpoints were selected on val loss, on the same val events (no separate test split).

## History
| step | what | outcome |
|---|---|---|
| Run 0 baseline (2026-12-02) | upstream filtering.yaml unchanged: 2 GPUs, 16-mixed, fp16 inputs, Lion 5e-5, cuts pT > 0.9, abs eta < 4 | val/loss best 1.129 (ep 3), NaN from ep 14; filter eval crashed on the `val_loss=nan` ckpt name. No tracking. |
| Diagnosis (12-03/04) | Phase A/B arms, NaN-event scan | 2 train events (event000001266, event000001532) have raw charge_frac 5.6e5 / 7.2e5 > fp16 max 65,504 -> inf at the first input Linear under 16-mixed. bf16 represents them. Also: phi sort ties in fp16. |
| F1 (12-04) | Phase B arm A: 1 GPU, 80 epochs, 16-mixed, fp16 inputs, Lion | diverged after the LR peak: best val/loss 0.457 (ep 5), NaN at ep 9, stopped by EarlyStopping(check_finite). Not used. |
| F2 (12-04) | arm D: bf16-mixed, fp32 inputs, 1 GPU, 80 epochs, top-3 + last | trained; best ep 40 (val/loss 0.16836), overfit after. Own-definition recall 0.990, rejection 0.910. But it was trained with cut pT > 0.9, so it treats 0.6-0.9 GeV hits as noise: only 23.8% of 0.6-0.9 GeV target particles stay reconstructable (Run 2 tracking end-to-end eff_dm 0.455). |
| F3 (12-05) | F2 recipe + feature_clip charge_frac 1.0 + filter cuts matched to tracking (pT > 0.6, abs eta < 2.5), name HF-600MeV-eta2p5 | best ep 50, val/loss 0.10989. Gate (valid recall >= 0.98 at 0.1) PASS. Used by Run 0, M4 and all 9 cmp runs. |

## Fixes that made the filter trainable
- bf16-mixed + fp32 inputs (`data.input_dtype`): removes the fp16 overflow of the 2 events and the fp16 phi ties.
- `feature_clip: {charge_frac: 1.0}` (F3): clips the 2 outliers at load time anyway (bf16 tolerates them, but they dominate the first Linear).
- NaN guards: EarlyStopping(val/loss, check_finite) stops at the first non-finite epoch; `cli.get_best_epoch` skips `val_loss=nan` checkpoints; matcher nan_to_num.
- Checkpoint top-3 + last (configurable save_top_k / save_last).

## F3 numbers (val, thr 0.1)
- Own definition (= tracking targets): valid-hit recall 0.9928, noise rejection 0.9362, purity 0.742; hits per event 56,627 -> 11,818 (20.9%, min/max 7,768 / 16,906).
- Train split: recall 0.9963, rejection 0.9373, purity 0.746, 56,585 -> 11,788 per event.
- Checkpoint `/ourdisk/hpc/ouhep/tanay/dont_archive/F3/epoch=050-val_loss=0.10989.ckpt`; eval h5 `..._{train,val}_eval.h5`.

| pT bin [GeV] | F2 hit recall | F2 particles kept (>= 3 hits) | F3 hit recall | F3 particles kept (>= 3 hits) |
|---|---|---|---|---|
| 0.6-0.9 | 0.2519 | 0.2378 | 0.9893 | 0.9863 |
| 0.9-1.5 | 0.9877 | 0.9853 | 0.9958 | 0.9945 |
| 1.5-3 | 0.9944 | 0.9926 | 0.9971 | 0.9962 |
| 3-10 | 0.9914 | 0.9897 | 0.9940 | 0.9933 |
| >10 | 0.9687 | 0.9676 | 0.9797 | 0.9792 |
| all | 0.6394 | 0.6315 | 0.9928 | 0.9908 |
| kept hit fraction | 0.234 | | 0.209 | |

Source: `filter/filter_eff_F2_F3_val_thr0.1.csv` (CPU job 36722614, alignment PASS). Plot: `plots/filter_eff_F2_F3_vs_pt.{png,pdf}`.
Notes: research-log 2026-12-02 baseline-filter-nan, 2026-12-04 nan-events-diagnostic, filter-fits-F1-F2, oct26-reference-and-F3-proposal, run0_handoff.md.
