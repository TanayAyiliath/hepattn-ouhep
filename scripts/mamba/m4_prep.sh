#!/bin/bash
# Item 2 prep, CPU job: build our copy of the Run 0 config with the benchmark's own generator (read-only use of
# ~/research-log/tools/make_run0_config.py; output in our dir), then the M4 config from it, then the CPU config checks.
#   sbatch -J m_m4_prep -t 01:30:00 --export=ALL,F3STEM=... scripts/mamba/m_cpu.sbatch bash scripts/mamba/m4_prep.sh
set -euo pipefail
: "${F3STEM:?}"
D=/scratch/tanay/mamba/M4; mkdir -p "$D"
A1000=/ourdisk/hpc/ouhep/tanay/dont_archive/a1000/config.yaml
MEMEFF=$(grep -o 'memeff=[a-z]*' /scratch/tanay/mamba/cc1d/DECISION | cut -d= -f2)
python - "$F3STEM" <<'PY'
import sys, h5py
for s in ("train", "val"):
    with h5py.File(f"{sys.argv[1]}_{s}_eval.h5", "r") as f:
        k = sorted(f.keys()); print(f"  {s} h5: {len(k)} events, prob present", "preds/final/hit_filter/hit_on_valid_particle_prob" in f[k[0]])
PY
[ -e "$D/r0_ref.yaml" ] || python "$HOME/research-log/tools/make_run0_config.py" --a1000 "$A1000" --stem "$F3STEM" --thr 0.1 --out "$D/r0_ref.yaml"
[ -e "$D/m4_config.yaml" ] || python "$WT/scripts/mamba/make_m4_config.py" --r0 "$D/r0_ref.yaml" --memeff "$MEMEFF" --out "$D/m4_config.yaml"
diff <(sed 1,2d "$D/r0_ref.yaml") <(sed 1,2d "$D/m4_config.yaml") || true
source "$WT/scripts/mamba/args.sh"; export PYTHONPATH="$WT/scripts/mamba:$PYTHONPATH"
RUN=(python "$EXP/run_tracking.py"); DIAG=(--trainer.callbacks+=mdiag.TrackDiag --trainer.callbacks+=mdiag.MemProbe)
"${RUN[@]}" fit --config "$D/m4_config.yaml" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$D/prep_m4.yaml"
"${RUN[@]}" fit --config "$D/r0_ref.yaml" --trainer.default_root_dir=X "${DIAG[@]}" --print_config > "$D/prep_r0.yaml"
python "$WT/scripts/mamba/cfgdiff.py" "$D/prep_r0.yaml" "$D/prep_m4.yaml" --allow data.input_dtype
echo "M4 PREP PASS"
