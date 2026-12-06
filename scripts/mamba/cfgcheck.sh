#!/bin/bash
# CPU check (no GPU): the M2 filter and M3 tracking configs parse, and differ from the benchmark recipes only in encoder + name.
#   sbatch -J m_cfg_pf -t 00:30:00 scripts/mamba/m_cpu.sbatch bash scripts/mamba/cfgcheck.sh
set -euo pipefail
source "$WT/scripts/mamba/args.sh"
export PYTHONPATH="$WT/scripts/mamba:$PYTHONPATH"
OUT=/scratch/tanay/mamba/cfgcheck_$SLURM_JOB_ID; mkdir -p "$OUT"; FAIL=0
H=/ourdisk/hpc/ouhep/tanay/dont_archive/F2/epoch=040-val_loss=0.16836
HE=(--data.hit_eval_train="${H}_train_eval.h5" --data.hit_eval_val="${H}_val_eval.h5" --data.hit_eval_test="${H}_val_eval.h5")
python "$EXP/run_filtering.py" fit "${M2[@]}" --trainer.default_root_dir=X --trainer.callbacks+=hepdiag.StepDiag --print_config > "$OUT/m2.yaml"
python "$EXP/run_filtering.py" fit "${F3_REF[@]}" --trainer.default_root_dir=X --trainer.callbacks+=hepdiag.StepDiag --print_config > "$OUT/f3.yaml"
python "$WT/scripts/mamba/cfgdiff.py" "$OUT/f3.yaml" "$OUT/m2.yaml" || FAIL=1
python "$EXP/run_tracking.py" fit "${TRK[@]}" "${HE[@]}" --trainer.default_root_dir=X --trainer.callbacks+=mdiag.TrackDiag --print_config > "$OUT/m3.yaml"
python "$EXP/run_tracking.py" fit "${TRK_REF[@]}" "${HE[@]}" --trainer.default_root_dir=X --trainer.callbacks+=mdiag.TrackDiag --print_config > "$OUT/trk.yaml"
python "$WT/scripts/mamba/cfgdiff.py" "$OUT/trk.yaml" "$OUT/m3.yaml" || FAIL=1
echo "== model build on CPU (no forward) from the merged configs"
python - "$OUT/m2.yaml" "$OUT/m3.yaml" <<'PY' || echo "WARN: CPU model build failed (informational; mamba_ssm may need a GPU node)"
import sys, yaml, importlib
for p in sys.argv[1:]:
    enc = yaml.safe_load(open(p))["model"]["model"]["init_args"]["encoder"]
    mod, cls = enc["class_path"].rsplit(".", 1)
    m = getattr(importlib.import_module(mod), cls)(**enc["init_args"])
    print(p, cls, enc["init_args"], f"params={sum(x.numel() for x in m.parameters())/1e6:.2f}M")
PY
[ $FAIL = 0 ] && echo "CFGCHECK PASS" || { echo "CFGCHECK FAIL"; exit 1; }
