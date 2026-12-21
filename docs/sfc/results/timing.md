# sfc inference timing (37119264)

Batch 1, bf16-mixed, Compile as in the eval, epoch-9 checkpoints, median over the timed val events (after 10 warm-up), same GPU.

| run | events | hits/event | encoder ms | decoder ms | total (forward) ms |
|---|---|---|---|---|---|
| sfcE0_s42 | 100 | 11641 | 2.91 | 14.37 | 19.18 |
| sfcE1_s42 | 100 | 11641 | 2.67 | 14.36 | 18.42 |
| sfcE2_s42 | 100 | 11641 | 3.03 | 14.57 | 19.20 |
| sfcE3_s42 | 100 | 11641 | 2.95 | 14.26 | 19.22 |
| sfcE4_s42 | 100 | 11641 | 2.81 | 14.61 | 19.26 |
| sfcM0_s42 | 100 | 11641 | 18.76 | 14.08 | 35.03 |
| sfcM1_s42 | 100 | 11641 | 19.13 | 14.47 | 35.21 |

Sort / unsort ops alone (sortcost.py: dim 256, bf16, 8 layers, K = 2 orders; median of 200 reps)

| hits | single order (1 sort + 1 unsort) ms | multi-order (1 argsort + 8 x gather/scatter) ms | extra ms |
|---|---|---|---|
| 8000 | 0.144 | 0.323 | 0.178 |
| 12000 | 0.148 | 0.325 | 0.176 |
| 17000 | 0.156 | 0.329 | 0.173 |
