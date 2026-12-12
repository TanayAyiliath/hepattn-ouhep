#!/bin/bash
# Pix0.6 speed pre-flights (T 2026-12-12): tracking-mamba-pix06.yaml + 20-step pf overrides + matcher variant, with
# speedprof (time per phase, queries used, cost-matrix shape). 1 GPU (as the paper and pix06_pf 36869967).
#   pixpf.sh save|run <variant>    variant: serial (= pix06_pf) | paper (scipy, adaptive, parallel process x3, spawn)
#                                  | lap (lap1015_late, serial) | thread (lap1015_late, parallel thread x4)
set -euo pipefail
unset CC CXX
MODE=$1 VAR=$2
CMPD=$HOME/research-log/tune WT=${WT:-$HOME/hepattn-tune}; EXP=$WT/src/hepattn/experiments/trackml
O=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/speed/pix_$VAR; mkdir -p "$O"
SAVED=$CMPD/configs/pixpf_$VAR.yaml OV=$CMPD/speed/pixov_$VAR.yaml
export PYTHONPATH="$CMPD/speed:$WT/src:$WT/scripts/mamba:${PYTHONPATH:-}"
sha() { sha256sum < "$1" | cut -c1-64; }
python - "$VAR" "$O" > "$OV" <<'PY'
import sys, yaml
var, o = sys.argv[1:3]
m = {"serial": {"default_solver": "scipy", "adaptive_solver": False, "parallel_solver": False, "n_jobs": 1},
     "paper": {"default_solver": "scipy", "adaptive_solver": True, "adaptive_check_interval": 1000, "parallel_solver": True,
               "parallel_backend": "process", "n_jobs": 3},   # = paper branch config (n_jobs = num_dec_layers)
     "lap": {"default_solver": "lap1015_late", "adaptive_solver": False, "parallel_solver": False, "n_jobs": 1},
     "thread": {"default_solver": "lap1015_late", "adaptive_solver": False, "parallel_solver": True, "parallel_backend": "thread", "n_jobs": 4}}[var]
print(yaml.safe_dump({"name": f"pixpf_{var}", "trainer": {"default_root_dir": o, "logger": {"init_args": {"offline_directory": o}}},
                      "model": {"model": {"init_args": {"matcher": {"init_args": m}}}}}, sort_keys=False))
PY
ARGS=(--config "$CMPD/pix06/tracking-mamba-pix06.yaml" --config "$CMPD/pix06/pf_overrides.yaml" --config "$OV"
      --trainer.callbacks+=mdiag.TrackDiag --trainer.callbacks+=mdiag.MemProbe --trainer.callbacks+=cmpstage.StageLog
      --trainer.callbacks+=tunediag.LossCSV --trainer.callbacks+=speedprof.StepProf)
case $MODE in
save)
  (cd "$EXP" && python run_tracking.py fit "${ARGS[@]}" --print_config) > "$SAVED"
  echo "$(date '+%F %H:%M') | - | pixpf_$VAR | config saved: configs/pixpf_$VAR.yaml sha256 $(sha "$SAVED") | login | -" >> "$CMPD/STATUS.md"
  echo "saved $SAVED $(sha "$SAVED")" ;;
run)
  echo "node $(hostname -s) gpus: $(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | paste -sd';') cpus $(nproc)"
  (cd "$EXP" && python run_tracking.py fit "${ARGS[@]}" --print_config) > "$O/merged.yaml"
  [ "$(sha "$O/merged.yaml")" = "$(sha "$SAVED")" ] || { echo "FATAL: resolved config != $SAVED"; exit 1; }
  source "$WT/scripts/mamba/lib.sh"; gpu_mem_log "$O/gpumem.csv"
  export HEPDIAG_OUT=$O/diag MEMPROBE_OUT=$O/mem SPEEDPROF_OUT=$O/speedprof.csv TUNE_LOSS_CSV=$O/losses.csv
  T0=$(date +%s); rc=0; (cd "$EXP" && python run_tracking.py fit --config "$SAVED") || rc=$?
  echo "exit $rc after $(( $(date +%s) - T0 )) s"
  python - "$O" <<'PY'
import csv, sys, statistics as st
o = sys.argv[1]
p = list(csv.DictReader(open(f"{o}/speedprof.csv")))
keys = ["data", "forward", "loss", "matcher", "other_step", "backward", "optim", "total"]
for lo, hi in ((1, 1), (2, 5), (6, 20)):
    s = [x for x in p if lo <= int(x["global_step"]) <= hi]
    if s:
        print(f"RESULT steps {lo}-{hi}: " + " ".join(f"{k} {st.mean([float(x[k]) for x in s if x[k] not in ('nan', '')] or [float('nan')]):.2f}" for k in keys))
print("RESULT queries used per step:", [int(x["n_queries"]) for x in p], "targets:", sorted({int(x["n_targets"]) for x in p})[:3], "...",
      "cost shapes:", sorted({x["cost_shape"] for x in p})[:2], "solver:", sorted({x["solver"] for x in p}))
r = list(csv.DictReader(open(f"{o}/diag/steps.csv")))
print(f"RESULT loss step1 {float(r[0]['loss']):.3f} step20 {float(r[-1]['loss']):.3f} steps {len(r)} finite {all(x['grad_finite'] == '1' for x in r)}")
print("RESULT peak GPU MiB", max(int(v) for v in open(f"{o}/gpumem.csv").read().split()))
PY
  exit $rc ;;
esac
