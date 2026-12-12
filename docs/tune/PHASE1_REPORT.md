# Phase 1 report: Mamba tuning (cc-mamba, 2026-12-11)

Branch `mamba-tune` (~/hepattn-tune); logs, scripts and per-run JSON in ~/research-log/tune/. Details: S_SUMMARY.md, N_NOTES.md, STATUS.md.

## Track S: LR / bootstrap screen (cmpB setup, 10 of 30 OneCycle epochs, 2-GPU DDP, 3 seeds; 18 fits)
| cell | change vs cmpB | drops (of 3) | eff_dm | fake_dm | dup |
|---|---|---|---|---|---|
| cmpB | - | 1 (ep 9) | - | - | - |
| S1 | LR x2 | 1 (ep 3) | 0.765 | 0.236 | 0.012 |
| **S2** | **LR x4** | **2 (ep 2)** | **0.821** | **0.206** | **0.006** |
| S3 | unmask_all_false true | 0 | 0.674 | 0.347 | 0.026 |
| S4 | LR x2 + unmask | 1 (ep 3) | 0.777 | 0.229 | 0.012 |
| S5 | pct_start halved | 1 (ep 9) | 0.696 | 0.344 | 0.028 |
| S6 | LR x8 | 2 (ep 3, 5) | 0.835 | 0.173 | 0.008 |

Epoch-10 checkpoint, old metric, 354 val events. Dropped runs reach eff_dm 0.85-0.89 / fake 0.10-0.19; undropped 0.66-0.75 / 0.3.
- **LR is the lever**: higher LR brings the loss drop earlier and in more seeds. unmask_all_false and pct_start do nothing.
- **Recommended cell: S2 (LR x4: 4e-7 -> 2e-4 -> 4e-5).** S6 (x8) is slightly better on means but unstable: val loss spikes
  to 6.9e8 (s42) and 8.7 (s2), with slow validation that triggered 2 watchdog kills. x4 has monotone val loss in all seeds.
- Process: 0 real hangs, 0 node exclusions; 15 evals failed once on a missing env var (fixed, rerun). ~2.3-2.9 h per fit.

## Track N: new benchmark setup
- **Data (6)**: 1770 labelled events (Kaggle train_1). jburzyns has train_2..5 (4 x 16 GB zip, 7,080 events, same CSV format).
  T approved prep: running one zip at a time on CPU (unzip to /scratch, unmodified prep.py, verify, delete CSV), ~10 min and
  20 GB parquet per zip (data_ext/ on /ourdisk). Split extended 80/10/10 with the same seed -> 7080/885/885, original
  assignments unchanged. No training on new data yet.
- **Split (7)**: 1416/177/177, seed 20261210, lists read-only. KS fine except val-test eta (p 0.004, D 0.004: negligible).
- **Pix0.6 cuts (8)**: pT > 0.6, |eta| < 4, >= 3 pixel hits, event_max_num_particles 4000, in F4's labels/targets
  (F4/merged_fit.yaml:234-237). Up to 3,625 reco particles/event, so the tracker needs >= 3,900-4,000 queries.
- **Paper metric (9)**: upstream track_evaluate.py verbatim, 6 unit tests. Counts filter losses: a1000 93.2 -> 76.5% eff_DM
  (its filter kept 82.7%), M4 91.5 -> 90.7% (fake 1.9%); paper DQ+MA 98.0 / 0.3 (different eta, data, filter).
- **F4 filter (10)**: 80 epochs, best epoch 45 (overfits after). Threshold 0.07 -> retention 99.03%, 23.5k hits/event
  (paper 20.3k; we reach 20.3k only at thr 0.3 with 97.8%). Retention 0.983-0.997 across pT bins.
- **DQ / LSCA (11)**: cmpB already is Mamba + DQ + MA; our DQ code is byte-identical to the paper branch. vs paper Table 2:
  same depth (8 enc / 3 dec) and first-hit head; **N_max 2200 vs 3900, threshold 0.05 vs 0.3**. LSCA needs paper-branch
  changes in ~8 files (1-2 days); nothing merged.

## Proposed phase 2 (not started; T decides)
1. Confirm S2 on the full 30 epochs (3 seeds) on the old setup, vs cmpB: does the early drop hold up to a better plateau?
2. Move tracking to Pix0.6: F4 at thr 0.07, N_max 3900-4000, threshold 0.3 (paper), S2 LR; one change at a time vs the
   2200/0.05 baseline; report with the paper metric.
3. Train with the extended data (7080 train events) once prep is verified; retrain F4 on it (overfitting at 1416 events
   is the likely reason for 23.5k vs 20.3k hits/event).
4. Optional: port LSCA from the paper branch (1-2 days) for a Mamba vs DQ+LSCA comparison.
