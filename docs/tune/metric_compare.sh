#!/bin/bash
# Track N item 9: old (cmp pinned metrics.py / metrics_pt.py) vs new (paper, upstream evaluator) metrics on a1000 and M4
# val predictions (354 val events). New metric at the old cuts (pT > 0.6, |eta| < 2.5, 2200 particles) and, for
# information only, at the Pix0.6 cuts (|eta| < 4, 4000) on models trained with |eta| < 2.5.
set -euo pipefail
O=$HOME/research-log/tune/metric_compare; mkdir -p "$O"
EV=$WT/src/hepattn/experiments/trackml/eval
DATA=/ourdisk/hpc/ouhep/tanay/dont_archive/data_all/val
A=/ourdisk/hpc/ouhep/tanay/dont_archive/a1000/epoch=029-val_loss=0.36061_val_eval.h5
M=/scratch/tanay/mamba/M4/fit/mamba-split_TRK-v8-3l-fast-fix-vec_20261207-T121956/ckpts/epoch=029-val_loss=0.83122_val_eval.h5
F3=/ourdisk/hpc/ouhep/tanay/dont_archive/F3/epoch=050-val_loss=0.10989_val_eval.h5
for n in a1000:$A M4:$M; do
  k=${n%%:*} h=${n#*:}
  [ "$k" = M4 ] && python ~/research-log/cmp/pinned/metrics.py --filter "$F3" --track "$h" > "$O/${k}_old_metrics.txt"
  python ~/research-log/cmp/pinned/metrics_pt.py --track "$h" > "$O/${k}_old_metrics_pt.txt"
  python "$EV/paper_eval.py" --track "$h" --data-dir "$DATA" --pt 0.6 --eta 2.5 --max-particles 2200 --json "$O/${k}_new_eta2p5.json" | tee "$O/${k}_new_eta2p5.txt"
  python "$EV/paper_eval.py" --track "$h" --data-dir "$DATA" --pt 0.6 --eta 4.0 --max-particles 4000 --json "$O/${k}_new_eta4.json" | tee "$O/${k}_new_eta4.txt"
done
echo METRIC_COMPARE_DONE
