# cc-sfc REPORT — space-filling-curve hit orderings for the windowed encoder (pixel, 1 GPU, 10 epochs)

Branch `sfc-gpu` (cmp-v1 + sfc-ordering cherry-picks + multi-order MambaEncoder), code tree a3dd7bb983412f8d.
Data/filter/split as cmp (F3 at 0.1, data_all 1416 train / 354 val). Recipe = tune cell **S2** (Lion, OneCycle
4e-7 -> 2e-4 -> 4e-5, pct 0.02, wd 1e-5, clip 0.1; 42,480-step schedule stopped after 10 epochs). Eval = cmp pinned
metrics on the epoch-10 checkpoint, 354 val events. **Epochs are 1-based here** (epoch k = after k epochs; checkpoint
files `epoch=NNN` are 0-based). Full tables: `results/report_tables.md`; per-run JSON: `results/sfc*.json`;
logs and deviations: `STATUS.md`, `SPEC.md`.

## Runs x metrics (epoch 10)

| run | encoder / order / window | chain@w | seed | eff_dm | fake_dm | dup | val/p0.5_eff | eff_dm pT 0.6-0.9 | val loss ep10 | drop (epoch) |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 | attn, phi, w512 | 0.997 | 42 | 0.120 | 0.864 | 0.015 | 0.466 | 0.107 | 6.30 | no |
| E0 | attn, phi, w512 | 0.997 | 2 | 0.456 | 0.615 | 0.027 | 0.759 | 0.442 | 4.93 | no |
| E1 | attn, phi, w64 | 0.482 | 42 | 0.673 | 0.343 | 0.051 | 0.746 | 0.590 | 3.92 | no |
| E2 | attn, band pair, w64 | 0.997 | 42 | 0.410 | 0.627 | 0.018 | 0.676 | 0.372 | 5.33 | no |
| E2 | attn, band pair, w64 | 0.997 | 2 | – | – | – | – | – | 140 (ep6) | **diverged**, not evaluated |
| E3 | attn, band pair, w32 | 0.994 | 42 | **0.907** | 0.157 | 0.003 | 0.909 | 0.885 | 1.12 | yes (4) |
| E4 | attn, hilbert7, w64 | 0.761 | 42 | 0.396 | 0.643 | 0.015 | 0.651 | 0.374 | 5.26 | no |
| M0 | Mamba, phi, wrap 256 | – | 42 | 0.918 | 0.062 | 0.001 | 0.919 | 0.878 | 0.80 | yes (3) |
| M0 | Mamba, phi, wrap 256 | – | 2 | 0.920 | 0.051 | 0.001 | 0.919 | 0.879 | 0.76 | yes (3) |
| M1 | Mamba, band pair, wrap 0 | – | 42 | **0.939** | 0.048 | 0.001 | 0.937 | 0.899 | 0.50 | yes (4) |
| M1 | Mamba, band pair, wrap 0 | – | 2 | **0.932** | 0.067 | 0.002 | 0.930 | 0.897 | 0.62 | yes (8) |

chain@w = fraction of tracks whose consecutive-in-r hits are within w/2 sequence positions (CPU check on the 354 val
events, `results/locality_354.md`; reproduces the CPU study within 0.012). Not run (queue trim, T): E1/E3/E4 seed 2.
eff vs pT and eta for every run: `results/report_tables.md`; figures `plots/eff_pt_E0_E2_E3.png`,
`plots/eff_pt_all.png`, `plots/eff_eta_all.png`, `plots/valloss_all.png`.

![eff vs pT, E0 vs E2 vs E3](plots/eff_pt_E0_E2_E3.png)

## Matched epochs (same step and LR in every run)

val/p0.5_eff (Lightning val metric) per epoch; the epoch-10 eval above is the only pinned-metric eval per run so far.

| run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 s42 phi w512 | 0.00 | 0.09 | 0.23 | 0.29 | 0.37 | 0.43 | 0.43 | 0.47 | 0.50 | 0.47 |
| E0 s2 phi w512 | 0.13 | 0.51 | 0.68 | 0.69 | 0.70 | 0.72 | 0.71 | 0.69 | 0.77 | 0.76 |
| E1 s42 phi w64 | 0.49 | 0.73 | 0.75 | 0.72 | 0.72 | 0.71 | 0.72 | 0.73 | 0.73 | 0.75 |
| E2 s42 band w64 | 0.26 | 0.49 | 0.62 | 0.77 | 0.77 | 0.79 | 0.79 | 0.74 | 0.77 | 0.68 |
| E2 s2 band w64 | 0.02 | 0.18 | 0.32 | 0.08 | 0.07 | 0.00 | – | – | – | – |
| E3 s42 band w32 | 0.41 | 0.70 | 0.80 | 0.89 | 0.87 | 0.90 | 0.90 | 0.90 | 0.92 | 0.91 |
| E4 s42 hilbert w64 | 0.24 | 0.63 | 0.69 | 0.43 | 0.49 | 0.51 | 0.64 | 0.64 | 0.69 | 0.65 |
| M0 s42 phi | 0.61 | 0.72 | 0.86 | 0.87 | 0.87 | 0.89 | 0.89 | 0.91 | 0.91 | 0.92 |
| M0 s2 phi | 0.62 | 0.72 | 0.86 | 0.87 | 0.88 | 0.88 | 0.89 | 0.90 | 0.91 | 0.92 |
| M1 s42 band | 0.81 | 0.87 | 0.90 | 0.90 | 0.92 | 0.92 | 0.93 | 0.94 | 0.94 | 0.94 |
| M1 s2 band | 0.60 | 0.77 | 0.77 | 0.77 | 0.78 | 0.78 | 0.79 | 0.90 | 0.92 | 0.93 |

Val loss per epoch for every run: `results/report_tables.md` / `plots/valloss_all.png`. A checkpoint is kept for
every epoch (`<run>/keep/epoch=NNN.ckpt`) for runs started after 2026-12-12 21:00, so pinned-metric evals at any
matched epoch can be added (`SFC_EVAL_EPOCH=N`, not yet run — new jobs held after the 24 h window).

## Timing

**Not run yet.** `timing.sh` (one node, bf16, batch 1, 100 val events after 10 warm-up, encoder / decoder / total ms,
plus the per-layer sort/unsort cost via `sortcost.py`) is ready and all seed-42 epoch-10 checkpoints exist; it was
not submitted because the 24 h window had ended. s/epoch in `results/report_tables.md` mixes GPU types
(L40S, A100, RTX PRO 6000, RTX 6000 Ada) and the slow pre-drop matcher phase, so it is not a speed comparison.

## Recommendation

1. **Attention: not answered yet, because the loss drop decides the result, and it is unreliable here.** The one
   attention run that dropped (E3, band pair **w32**) reached **eff_dm 0.907 / fake 0.157** in 10 epochs. That is
   better than any 1-GPU phi@512 attention result so far: E0 0.12 and 0.46 (no drop in either seed), and cmpR0
   0.766 after 30 epochs with no drop. But E2 (same band pair, w64) did not drop in seed 42 and diverged in seed 2,
   and E3 has only one seed. So "band pair at w32-64 matches phi@512" holds for this sample (E3 > E0 by far), but
   whether a band order makes the drop *more likely* cannot be separated from seed luck with n = 1-2 per cell.
   Before the drop, at matched epochs 2-4, the small-window runs learn at least as fast as phi@512
   (p0.5_eff at epoch 3: E3 0.80, E1 0.75, E4 0.69, E2 0.62 vs E0 0.23 / 0.68), so a 32-64 window costs nothing
   early on.
2. **Mamba: band pair (wrap 0) beats phi (wrap 256) in both seeds**: eff_dm 0.939 / 0.932 vs 0.918 / 0.920
   (+0.012 to +0.021). pT 0.6-0.9 is 0.899 / 0.897 vs 0.878 / 0.879. Fakes are mixed (0.048 / 0.067 vs 0.062 / 0.051).
   All four Mamba runs dropped. This is the cleanest positive result.
3. **Hilbert (E4, chain@64 0.76)** is worse than the band pair at the same window and unstable (val loss 5.1 -> 6.7
   -> 5.3). Drop it.
4. **Next steps, if T wants them:**
   - the timing job (1 job, about 1-2 h);
   - E3 seeds 2 and 3, and E0 seed 3, to see whether w32 band pair drops reliably;
   - pinned-metric evals at matched epochs 3/5/8 from `keep/`.

## Issues and notes

- E2_s2 hung once in r1 (watchdog kill after 20 min stall, rc 124) and then diverged in r2 (val loss 8.98 -> 140 at
  epoch 6). Under the failure rule this is a model/training cause, so the chain stopped there. Its eval was skipped by
  the sbatch-level `SFC_SKIP_UNLESS=FIT_DONE` gate, which runs before run.sh, so the best-epoch fallback added on
  2026-12-12 never got to run. That is a wiring bug in submit_run.sh; it affects only E2_s2 (best epoch 3,
  p0.5_eff 0.32).
- E0_s42 got its own chain on 2026-12-12 (T). It was very slow before the drop (11.6 s/step in epoch 1) but finished
  all 10 epochs in r2 on an RTX PRO 6000.
- run.sh was edited in place once while two jobs were executing it. I restored the original bytes on that inode, and
  both jobs completed normally.
