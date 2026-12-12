# Split checks (seed 20261210; 1770 events -> {'train': 1416, 'val': 177, 'test': 177})

Overlap with the cmp split: cmp-train events in new train/val/test = {'train': 1126, 'val': 141, 'test': 149}; cmp-val = {'train': 290, 'val': 36, 'test': 28}.

| split | events | pixel hits/event | reco/event (Pix0.6) | max reco/event | reco/event (|eta|<2.5) | hits on reco/event | reco pT median | reco |eta| median |
|---|---|---|---|---|---|---|---|---|
| train | 1416 | 56467 | 2592 | 3625 | 1762 | 17784 | 0.914 | 1.794 |
| val | 177 | 57146 | 2625 | 3434 | 1788 | 17995 | 0.914 | 1.792 |
| test | 177 | 57056 | 2625 | 3608 | 1779 | 18043 | 0.916 | 1.799 |

KS two-sample p-values (per-event quantities over events; pT / eta over all reconstructable particles, where n is large and D is the effect size):

| pair | pixel hits/event | reco/event | reco pT (D) | reco eta (D) |
|---|---|---|---|---|
| train-val | 0.258 | 0.192 | 0.678 (0.0011) | 0.078 (0.0020) |
| train-test | 0.268 | 0.152 | 0.102 (0.0019) | 0.055 (0.0021) |
| val-test | 0.941 | 0.466 | 0.253 (0.0021) | 0.004 (0.0037) |
