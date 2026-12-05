# Mamba-arm run recipes. Each array is the benchmark's recipe with only --name changed (prefix mamba_).
# Source of truth: /scratch/tanay/run00/filterfit/args.sh (F3) and the benchmark notes in ~/research-log/.
EXP=$WT/src/hepattn/experiments/trackml
# M2 = F3 recipe: filtering.yaml + ckpt_top3.yaml + devices 1 + F3 overrides (args.sh F3, user-approved 2026-12-04)
M2=(--config $EXP/configs/filtering-mamba.yaml --config $WT/scripts/mamba/ckpt_top3.yaml --trainer.devices=1
    --trainer.max_epochs=80 --trainer.precision=bf16-mixed --data.input_dtype=float32 "--data.feature_clip={charge_frac: 1.0}"
    --data.particle_min_pt=0.6 --data.particle_max_abs_eta=2.5 --name=mamba_HF-600MeV-eta2p5)
# The same recipe with the baseline (attention) encoder, used only by the pre-flight config-diff check.
F3_REF=(--config $EXP/configs/filtering.yaml --config $WT/scripts/mamba/ckpt_top3.yaml --trainer.devices=1
    --trainer.max_epochs=80 --trainer.precision=bf16-mixed --data.input_dtype=float32 "--data.feature_clip={charge_frac: 1.0}"
    --data.particle_min_pt=0.6 --data.particle_max_abs_eta=2.5 --name=HF-600MeV-eta2p5)
# Tracking (Run 0 recipe as defined in the notes: tracking.yaml @ run0-minimal-fixes, 1 GPU x 30 epochs, as a1000,
# bf16-mixed (yaml), fp32 inputs). hit_eval paths are passed per run (F3 h5, or F2 ep40 "plumbing only").
TRK=(--config $EXP/configs/tracking-mamba.yaml --trainer.devices=1 --trainer.max_epochs=30 --data.input_dtype=float32)
TRK_REF=(--config $EXP/configs/tracking.yaml --trainer.devices=1 --trainer.max_epochs=30 --data.input_dtype=float32)
