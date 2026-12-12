# Track S summary: LR / bootstrap screen (10 of 30 OneCycle epochs, 2-GPU DDP, cmpB setup)

Drop = val loss falls by > 1.0 within 2 epochs (windows starting at epoch >= 1, landing below 3.5). Epochs are 0-based (ep 4 = after 5 epochs, ep 9 = after 10). Step = optimizer step (708 per epoch). eff_dm / fake_dm / dup: epoch-9 checkpoint, 354 val events, old metric (cmp pinned metrics.py); checkpoint scored on the events its run was validated on.

| cell | seed | drop by ep 9 | drop epoch (step) | val loss ep 4 | val loss ep 9 | eff_dm | fake_dm | dup |
|---|---|---|---|---|---|---|---|---|
| cmpB (x1, false) | 42 | no | - | 4.901 | 4.083 | - | - | - |
| cmpB (x1, false) | 2 | no | - | 4.825 | 3.990 | - | - | - |
| cmpB (x1, false) | 3 | yes | ep 9 (step 7080) | 4.875 | 2.956 | - | - | - |
| S1 (LR x2, unmask false) | 42 | no | - | 4.225 | 3.659 | 0.7133 | 0.3055 | 0.0167 |
| S1 (LR x2, unmask false) | 2 | no | - | 4.148 | 3.623 | 0.7211 | 0.2978 | 0.0179 |
| S1 (LR x2, unmask false) | 3 | yes | ep 3 (train step 2400) | 2.153 | 1.540 | 0.8614 | 0.1060 | 0.0006 |
| S2 (LR x4, unmask false) | 42 | no | - | 4.028 | 3.357 | 0.7521 | 0.2540 | 0.0139 |
| S2 (LR x4, unmask false) | 2 | yes | ep 2 (train step 1800) | 2.142 | 1.740 | 0.8585 | 0.1760 | 0.0031 |
| S2 (LR x4, unmask false) | 3 | yes | ep 2 (train step 1550) | 2.394 | 1.816 | 0.8522 | 0.1888 | 0.0021 |
| S3 (LR x1, unmask true) | 42 | no | - | 4.778 | 3.969 | 0.6644 | 0.3423 | 0.0240 |
| S3 (LR x1, unmask true) | 2 | no | - | 4.726 | 3.885 | 0.6840 | 0.3408 | 0.0238 |
| S3 (LR x1, unmask true) | 3 | no | - | 4.816 | 3.960 | 0.6731 | 0.3579 | 0.0292 |
| S4 (LR x2, unmask true) | 42 | no | - | 4.137 | 3.584 | 0.7310 | 0.3005 | 0.0178 |
| S4 (LR x2, unmask true) | 2 | no | - | 4.085 | 3.529 | 0.7343 | 0.2822 | 0.0182 |
| S4 (LR x2, unmask true) | 3 | yes | ep 3 (train step 2400) | 2.132 | 1.512 | 0.8649 | 0.1029 | 0.0007 |
| S5 (LR x1, pct_start 0.01, unmask false) | 42 | no | - | 4.889 | 4.084 | 0.6579 | 0.3595 | 0.0267 |
| S5 (LR x1, pct_start 0.01, unmask false) | 2 | no | - | 4.823 | 4.002 | 0.6727 | 0.3549 | 0.0254 |
| S5 (LR x1, pct_start 0.01, unmask false) | 3 | yes | ep 9 (train step 7050) | 4.891 | 2.884 | 0.7579 | 0.3175 | 0.0308 |
| S6 (LR x8, unmask false) | 42 | no | - | 41568.062 | 4.050 | 0.7299 | 0.3100 | 0.0216 |
| S6 (LR x8, unmask false) | 2 | yes | ep 3 (train step 1450) | 2.485 | 1.970 | 0.8846 | 0.1082 | 0.0009 |
| S6 (LR x8, unmask false) | 3 | yes | ep 5 (train step 4150) | 4.526 | 1.843 | 0.8893 | 0.0994 | 0.0009 |

- S1: drops 1/3; mean val loss ep 9 2.941
- S2: drops 2/3; mean val loss ep 9 2.304
- S3: drops 0/3; mean val loss ep 9 3.938
- S4: drops 1/3; mean val loss ep 9 2.875
- S5: drops 1/3; mean val loss ep 9 3.656
- S6: drops 2/3; mean val loss ep 9 2.621
- cmpB (reference, epochs 0-9 of the full 30-epoch runs): drops by ep 9: 1/3 (s3 at ep 9).

## Per-cell means (3 seeds, epoch-10 eval, old metric, 354 val)

| cell | drops | eff_dm | fake_dm | dup | eff_perfect | val-loss spikes |
|---|---|---|---|---|---|---|
| S1 LR x2 | 1/3 | 0.765 | 0.236 | 0.012 | 0.516 | none |
| **S2 LR x4** | **2/3** | **0.821** | **0.206** | **0.006** | **0.615** | **none (monotone in all 3 seeds)** |
| S3 unmask true | 0/3 | 0.674 | 0.347 | 0.026 | 0.345 | none |
| S4 LR x2 + unmask | 1/3 | 0.777 | 0.229 | 0.012 | 0.525 | none |
| S5 pct_start /2 | 1/3 | 0.696 | 0.344 | 0.028 | 0.355 | none |
| S6 LR x8 | 2/3 | 0.835 | 0.173 | 0.008 | 0.659 | s42: 239 (ep2), 4.2e4-6.9e8 (ep4-6); s2: 8.7 (ep2), 8.5 (ep7) |

S6 s42: two watchdog kills during very slow validation (ep1 on c1093, ep3 on c1091; validation at 0.08-0.11 it/s during the
blow-up), finished on r2 (restore checks PASS). Train loss stayed ~4 throughout; only val loss exploded, then recovered.

## Recommendation: S2 (LR x4: 4e-7 -> 2e-4 -> 4e-5, unmask false, pct_start 0.02)
- Best stable cell: highest eff_dm among cells with no instability; drop in 2/3 seeds at epoch 2 (cmpB: 1/3 at epoch 9);
  its non-dropping seed (s42) still has the best non-dropped eff_dm (0.752) and lowest val loss.
- S6 (x8) is marginally better on mean metrics (0.835 vs 0.821) but its val loss spikes by up to 9 orders of magnitude in
  1 seed and 4x in another: too risky for a 30-epoch run. x4 sits below the instability edge.
- unmask_all_false (S3, S4) and pct_start (S5) have no measurable effect; keep cmpB's values.
