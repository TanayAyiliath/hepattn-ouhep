#!/bin/bash
# SPEEDUP investigation (T 2026-12-12): S2 s42 config (tuneS2_s42/merged_fit.yaml, resolved) pre-flights on other GPU
# types, a 300-step profile, and matcher variants. Not fits: no checkpoints are used afterwards.
#   hwpf.sh save <tag> <ngpu> <variant>   login: resolve -> configs/hwpf_<tag>.yaml, sha256 -> STATUS.md
#   hwpf.sh run  <tag> <ngpu> <variant>   in tune_job.sbatch: re-resolve, abort if != saved, run, summarise
# variant: pf (20 steps, 5 val batches) | prof (300 steps from scratch, no val, speedprof) |
#          pf_adaptive (matcher adaptive scipy<->lap1015) | pf_lap (default_solver lap1015_late) | pf_parallel (thread x4)
set -euo pipefail
unset CC CXX
MODE=$1 TAG=$2 NG=$3 VAR=$4
CMPD=$HOME/research-log/tune WT=${WT:-$HOME/hepattn-tune}; EXP=$WT/src/hepattn/experiments/trackml
BASE=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/tuneS2_s42/merged_fit.yaml
O=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/speed/$TAG; mkdir -p "$O"
SAVED=$CMPD/configs/hwpf_$TAG.yaml OV=$CMPD/speed/ov_$TAG.yaml
export PYTHONPATH="$CMPD/speed:$WT/src:$WT/scripts/mamba:${PYTHONPATH:-}"
sha() { sha256sum < "$1" | cut -c1-64; }
python - "$VAR" "$NG" "$O" > "$OV" <<'PY'
import sys, yaml
var, ng, o = sys.argv[1], int(sys.argv[2]), sys.argv[3]
lrs = {"initial": 4.0e-07, "max": 0.0002, "end": 4.0e-05, "pct_start": 0.02, "skip_scheduler": False, "weight_decay": 1.0e-05,
       "stop_after_epochs": 1, "total_steps": 21240}   # = tuneS2_s42 pf (S2 schedule, first 20 steps of the real run)
t = {"devices": ng, "default_root_dir": o, "logger": {"init_args": {"offline_directory": o}}}
if var == "prof":
    t.update({"max_epochs": 1, "limit_train_batches": 300, "limit_val_batches": 0, "num_sanity_val_steps": 0})
else:
    t.update({"max_epochs": 2, "limit_train_batches": 20, "limit_val_batches": 5})
d = {"name": f"hwpf_{o.rsplit('/', 1)[1]}", "trainer": t, "model": {"lrs_config": lrs}}
mi = {"pf_adaptive": {"adaptive_solver": True, "adaptive_check_interval": 20},
      "pf_lap": {"default_solver": "lap1015_late"},
      "pf_parallel": {"parallel_solver": True, "parallel_backend": "thread", "n_jobs": 4}}.get(var)
if mi:
    d["model"]["model"] = {"init_args": {"matcher": {"init_args": mi}}}
print(yaml.safe_dump(d, sort_keys=False))
PY
CB=(); [ "$VAR" = prof ] && CB=(--trainer.callbacks+=speedprof.StepProf)
ARGS=(--config "$BASE" --config "$OV" "${CB[@]}")
case $MODE in
save)
  (cd "$EXP" && python run_tracking.py fit "${ARGS[@]}" --print_config) > "$SAVED"
  echo "$(date '+%F %H:%M') | - | hwpf_$TAG | config saved: configs/hwpf_$TAG.yaml sha256 $(sha "$SAVED") ($VAR, $NG GPU) | login | -" >> "$CMPD/STATUS.md"
  echo "saved $SAVED $(sha "$SAVED")" ;;
run)
  echo "node $(hostname -s) gpus: $(nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader | paste -sd';')"
  (cd "$EXP" && python run_tracking.py fit "${ARGS[@]}" --print_config) > "$O/merged.yaml"
  [ "$(sha "$O/merged.yaml")" = "$(sha "$SAVED")" ] || { echo "FATAL: resolved config != $SAVED"; exit 1; }
  source "$WT/scripts/mamba/lib.sh"; gpu_mem_log "$O/gpumem.csv"
  export HEPDIAG_OUT=$O/diag MEMPROBE_OUT=$O/mem SPEEDPROF_OUT=$O/speedprof.csv TUNE_LOSS_CSV=$O/losses.csv
  T0=$(date +%s); echo "[$(date '+%F %T')] launch $NG-rank $VAR"
  rc=0; srun python "$EXP/run_tracking.py" fit --config "$SAVED" || rc=$?   # absolute path: the OSCER srun wrapper does not keep cwd (l40s_2g 36870902 failed)
  echo "[$(date '+%F %T')] exit $rc after $(( $(date +%s) - T0 )) s"
  python - "$O" "$VAR" <<'PY'
import csv, sys, statistics as st
o, var = sys.argv[1:3]
r = list(csv.DictReader(open(f"{o}/diag/steps.csv")))
t = [float(x["t_s"]) for x in r]; L = [float(x["loss"]) for x in r]
dt = [b - a for a, b in zip(t, t[1:])]
print(f"RESULT steps {len(r)} loss step1 {L[0]:.4f} step20 {L[19] if len(L) > 19 else float('nan'):.4f} "
      f"s/step median(last 2/3) {st.median(dt[len(dt)//3:]) if dt else float('nan'):.3f} first-step {t[0]:.1f} s")
try:
    m = max(int(x) for x in open(f"{o}/gpumem.csv").read().split())
    print(f"RESULT peak GPU mem (nvidia-smi) {m} MiB")
except Exception as e:
    print("no gpumem", e)
if var == "prof":
    p = list(csv.DictReader(open(f"{o}/speedprof.csv")))
    keys = ["data", "forward", "loss", "matcher", "other_step", "backward", "optim", "total"]
    for lo, hi in ((1, 50), (50, 150), (150, 300), (1, 300)):
        s = [x for x in p if lo <= int(x["global_step"]) <= hi]
        if s:
            print(f"RESULT prof steps {lo}-{hi}: " + " ".join(f"{k} {st.mean(float(x[k]) for x in s if x[k] != 'nan'):.3f}" for k in keys))
PY
  exit $rc ;;
esac
