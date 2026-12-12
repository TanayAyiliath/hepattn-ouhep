#!/bin/bash
# F4 hit filter (Track N item 10): F3 recipe (F3's saved config: filtering.yaml + bf16-mixed, fp32 inputs, charge_frac
# clip 1.0, top-3 + last ckpts, EarlyStopping NaN guard, Lion 1e-5 -> 5e-5 -> 1e-6, 80 epochs, 1 GPU), changed only in:
#   cuts pT > 0.6, |eta| < 4 (was 2.5), >= 3 pixel hits (unchanged); new split (tune/splits, train 1416 / val 177;
#   test never read here); event_max_num_particles 4000 (paper; F3 3000) so no reco particle is cut from the targets;
#   num_workers 0 (tune SPEC practice 7; F3 ran with 15); name, paths, diag callbacks.
#   f4_run.sh pf|fit|resume|eval     (inside tune_job.sbatch with --gres=gpu:RTX6000:1 --ntasks=1)
set -euo pipefail
MODE=$1
unset CC CXX
CMPD=$HOME/research-log/tune WT=${WT:-$HOME/hepattn-tune}
EXP=$WT/src/hepattn/experiments/trackml
D=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/F4; mkdir -p "$D"
DP=/ourdisk/hpc/ouhep/tanay/dont_archive/tune/data_pix
F3CFG=/scratch/tanay/logs/run00/filterfit/F3_r1/HF-600MeV-eta2p5_20261205-T162554/config.yaml
export PYTHONPATH="$WT/src:$WT/scripts/mamba:${PYTHONPATH:-}"
source "$WT/scripts/mamba/lib.sh"
source <(sed -n '/^run_watched() {/,/^}/p' "$CMPD/run.sh")  # same watchdog as Track S (45 min first epoch, then 20 min)
export WD_STALL=1200 WD_STALL_FIRST=2700
status() { echo "$(date '+%F %H:%M') | ${SLURM_JOB_ID:-} | F4 | $MODE | $* | node $(hostname -s)" >> "$CMPD/STATUS.md"; }
echo "$(date '+%F %T') $MODE job ${SLURM_JOB_ID:-} node $(hostname -s) gpus ${CUDA_VISIBLE_DEVICES:-none} commit $(git -C "$WT" rev-parse HEAD) dirty $(git -C "$WT" status --porcelain --untracked-files=no | wc -l)" >> "$D/JOBS"
FAIL=0; fail() { echo "CHECK FAIL: $*"; FAIL=1; }
SPE=$(wc -l < "$CMPD/splits/train.txt")  # 1 GPU, batch 1
ARGS=(--config "$F3CFG" --name=HF-pix-600MeV-eta4 --seed_everything=42 --ckpt_path=null
      --data.train_dir="$DP/train/" --data.val_dir="$DP/val/" --data.test_dir="$DP/val/"
      --data.particle_max_abs_eta=4.0 --data.event_max_num_particles=4000 --data.num_workers=0
      --trainer.devices=1 --trainer.max_epochs=80)
# steps.csv / epochs.csv come from hepdiag.StepDiag, already in F3's saved config; adding mdiag.TrackDiag too made two
# callbacks write the same steps.csv (F4 pf 36837131 failed its checks on the interleaved rows).
DIAG=(--trainer.callbacks+=cmpstage.StageLog)
PY=(python "$EXP/run_filtering.py")
lr_check() {  # $1 steps.csv, $2 merged cfg, $3 total steps: logged LR vs torch OneCycleLR rebuilt (as sched_check.py)
  python - "$1" "$2" "$3" <<'PY'
import csv, sys, torch, yaml
from lion_pytorch import Lion
rows = list(csv.DictReader(open(sys.argv[1]))); l = yaml.safe_load(open(sys.argv[2]))["model"]["lrs_config"]; T = int(sys.argv[3])
p = torch.nn.Parameter(torch.zeros(1)); o = Lion([p], lr=l["initial"])
s = torch.optim.lr_scheduler.OneCycleLR(o, max_lr=l["max"], total_steps=T, div_factor=l["max"] / l["initial"], final_div_factor=l["initial"] / l["end"], pct_start=float(l["pct_start"]))
lr = []
for _ in range(T): lr.append(o.param_groups[0]["lr"]); o.step(); s.step()
pk = max(range(T), key=lambda i: lr[i])
bad = [r["global_step"] for r in rows if abs(float(r["lr"]) - lr[int(r["global_step"]) - 1]) > 1e-4 * lr[int(r["global_step"]) - 1]]
print(f"  LR schedule T={T}: step 1 {lr[0]:.3e}, peak {lr[pk]:.3e} at step {pk + 1}, end {lr[-1]:.3e}; logged {len(rows)} steps, mismatches {len(bad)} {bad[:5]}")
sys.exit(1 if bad or not rows else 0)
PY
}
do_pf() {
  status "pf started"; O=$D/pf_$SLURM_JOB_ID; mkdir -p "$O"
  for s in train val; do n=$(ls "$DP/$s" | grep -c parts); echo "split $s: $n events (list $(wc -l < "$CMPD/splits/$s.txt"))"; [ "$n" = "$(wc -l < "$CMPD/splits/$s.txt")" ] || fail "split dir $s"; done
  SHORT=(--trainer.max_epochs=1 --trainer.limit_train_batches=20 --trainer.limit_val_batches=5 --trainer.default_root_dir="$O"
         --trainer.logger.init_args.offline_directory="$O" --config "$O/pf_lrs.yaml")
  # lrs_config.total_steps via a config file: OSCER's srun wrapper re-splits arguments on whitespace (inline JSON broke)
  python -c 'import sys,yaml; l=dict(yaml.safe_load(open(sys.argv[1]))["model"]["lrs_config"]); l["total_steps"]=int(sys.argv[2]); print(yaml.safe_dump({"model": {"lrs_config": l}}))' "$F3CFG" $((80 * SPE)) > "$O/pf_lrs.yaml"
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" --print_config > "$O/merged_fit_cfg.yaml"
  python "$WT/scripts/mamba/cfgdiff.py" "$F3CFG" "$O/merged_fit_cfg.yaml" > "$O/cfgdiff_vs_F3.txt" 2>&1 || true
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" "${SHORT[@]}" --print_config > "$O/pf_merged.yaml" || fail "print_config (lrs_config.total_steps override)"
  export HEPDIAG_OUT=$O/diag
  run_watched srun "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" "${SHORT[@]}" || fail "pf fit exit"
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --epochs "$HEPDIAG_OUT/epochs.csv" --min-steps 20 || fail "finite check"
  lr_check "$HEPDIAG_OUT/steps.csv" "$O/pf_merged.yaml" $((80 * SPE)) || fail "LR check"
  ls "$O"/*/ckpts/*.ckpt || fail "no ckpt"
}
do_fit() {
  [ -e "$D/diag" ] && { echo "FATAL: $D/diag exists"; exit 1; }
  status "fit started"
  F=(--trainer.default_root_dir="$D" --trainer.logger.init_args.offline_directory="$D")
  "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" "${F[@]}" --print_config > "$D/merged_fit.yaml"
  export HEPDIAG_OUT=$D/diag; T0=$(date +%s); rc=0
  run_watched srun "${PY[@]}" fit "${ARGS[@]}" "${DIAG[@]}" "${F[@]}" || rc=$?
  echo "$(( $(date +%s) - T0 )) s fit job $SLURM_JOB_ID exit $rc" > "$D/WALL_fit"
  [ $rc = 124 ] && echo "| $(date '+%F %H:%M') | F4 | fit | job $SLURM_JOB_ID | node $(hostname -s) | $(tail -1 "$HEPDIAG_OUT/steps.csv" | cut -d, -f1-3) |" >> "$CMPD/HANGS.md"
  python "$WT/scripts/mamba/check_steps.py" "$HEPDIAG_OUT/steps.csv" --epochs "$HEPDIAG_OUT/epochs.csv" || fail "finite check"
  lr_check "$HEPDIAG_OUT/steps.csv" "$D/merged_fit.yaml" $((80 * SPE)) || fail "LR check"
  if [ $rc = 0 ] && [ $FAIL = 0 ]; then touch "$D/FIT_DONE"; status "fit done"; else status "fit FAILED rc=$rc"; fi
  [ $rc = 0 ] || exit $rc
}
case $MODE in
pf) do_pf ;;
fit) do_fit ;;
pffit)  # one allocation: pre-flight, and only if it passes, the fit (T 2026-12-10)
  do_pf
  if [ $FAIL != 0 ]; then touch "$D/PF_FAILED"; status "pre-flight FAIL -> no fit"; exit 1; fi
  status "pre-flight PASS -> fit in the same job"; do_fit ;;
resume)
  [ -e "$D/FIT_DONE" ] && { echo "fit already done"; exit 0; }
  if [ ! -e "$D/diag_r1" ]; then SEG=r1; elif [ ! -e "$D/diag_r2" ]; then SEG=r2; else echo "FATAL: 2 resumes used"; exit 1; fi
  CK=$(ls -t "$D"/*/ckpts/last.ckpt | head -1); status "resume $SEG from $CK"
  F=(--trainer.default_root_dir="$D" --trainer.logger.init_args.offline_directory="$D")
  export HEPDIAG_OUT=$D/diag_$SEG; rc=0
  run_watched srun "${PY[@]}" fit "${ARGS[@]/--ckpt_path=null/--ckpt_path=$CK}" "${DIAG[@]}" "${F[@]}" || rc=$?
  [ $rc = 124 ] && echo "| $(date '+%F %H:%M') | F4 | $SEG | job $SLURM_JOB_ID | node $(hostname -s) | $(tail -1 "$HEPDIAG_OUT/steps.csv" | cut -d, -f1-3) |" >> "$CMPD/HANGS.md"
  python "$CMPD/restore_check.py" "$CK" "$HEPDIAG_OUT/steps.csv" "$D/merged_fit.yaml" --spe "$SPE" || fail "restore check"
  if [ $rc = 0 ] && [ $FAIL = 0 ]; then touch "$D/FIT_DONE"; status "resume $SEG done"; else status "resume $SEG FAILED rc=$rc"; fi
  [ $rc = 0 ] || exit $rc
  ;;
eval)  # best val-loss ckpt -> predictions on val (threshold choice) and train (tracking inputs); test NOT produced in phase 1
  [ -e "$D/FIT_DONE" ] || { status "eval skipped: no FIT_DONE"; exit 1; }
  CK=$(best_ckpt "$D"); RD=$(dirname "$(dirname "$CK")"); echo "best ckpt (val loss): $CK"; status "eval started ($CK)"
  export HEPDIAG_OUT=$D/diag_eval  # hepdiag.StepDiag in the saved config needs it at construction (same bug as tune evals)
  for s in val train; do
    (cd "$EXP" && python "$EXP/run_filtering.py" test --config "$RD/config.yaml" --ckpt_path "$CK" --trainer.devices=1 --data.test_dir="$DP/$s/") || fail "test $s"
  done
  python "$CMPD/f4/f4_thr.py" "${CK%.ckpt}_val_eval.h5" --out "$CMPD/f4" || fail "threshold scan"
  python "$WT/scripts/mamba/filter_metrics.py" "${CK%.ckpt}_train_eval.h5" --thr "$(python -c "import json;print(json.load(open('$CMPD/f4/f4_threshold.json'))['chosen_thr'])")" --label F4-train | tee "$CMPD/f4/f4_train_metrics.txt"
  status "eval done: thr $(python -c "import json;d=json.load(open('$CMPD/f4/f4_threshold.json'));print(d['chosen_thr'], 'retention', round(d['chosen']['retention'],4), 'hits/ev', round(d['chosen']['hits_per_event_after']))")"
  ;;
esac
[ $FAIL = 0 ] && { echo "F4 $MODE PASS"; status "$MODE PASS"; exit 0; } || { echo "F4 $MODE FAIL"; status "$MODE FAIL"; exit 1; }
