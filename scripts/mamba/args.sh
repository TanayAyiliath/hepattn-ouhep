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
# M4-pre = Run 2 recipe (user-approved 2026-12-05): trackR2.sbatch run2_fit <repo tracking.yaml> --trainer.max_epochs=10, 2 GPUs,
# F2 epoch-40 filter eval h5. No --data.input_dtype: the dataset default float16 is used, exactly as Run 2 (user chose fp16).
F2H=/ourdisk/hpc/ouhep/tanay/dont_archive/F2/epoch=040-val_loss=0.16836
R2_HE=(--data.hit_eval_train=${F2H}_train_eval.h5 --data.hit_eval_val=${F2H}_val_eval.h5 --data.hit_eval_test=${F2H}_val_eval.h5)
M4PRE=(--config $EXP/configs/tracking-mamba.yaml --trainer.devices=2 "${R2_HE[@]}" --trainer.max_epochs=10)
R2_REF=(--config $EXP/configs/tracking.yaml --trainer.devices=2 "${R2_HE[@]}" --trainer.max_epochs=10)
# M2b (user 2026-12-05): M2 with the split encoder (m_bench2 choice), clip/cuts/dtype from a config file,
# 80-epoch OneCycle unchanged, stopped after epoch 20 by hepdiag (HEPDIAG_STOP_EPOCHS=21, as Phase B).
M2B=(--config $EXP/configs/filtering-mamba-split.yaml --config $WT/scripts/mamba/ckpt_top3.yaml --config $WT/scripts/mamba/f3_data.yaml
     --trainer.devices=1 --trainer.max_epochs=80 --trainer.precision=bf16-mixed --name=mamba-split_HF-600MeV-eta2p5)
# F3's real merged config (benchmark fF_F3 36675198), the reference for M2b's config diff.
F3_CFG=/scratch/tanay/logs/run00/filterfit/F3/HF-600MeV-eta2p5_20261205-T122158/config.yaml
# M4-pre-split (user 2026-12-05): M4-pre exactly, with the split encoder (5.04 M params). m4pre.sh with VARIANT=split.
M4PRE_SPLIT=(--config $EXP/configs/tracking-mamba-split.yaml --trainer.devices=2 "${R2_HE[@]}" --trainer.max_epochs=10)
# Run 2's real saved config (benchmark run2_fit), informational diff target for the Item 3 seed-2 runs.
R2_SAVED=/scratch/tanay/logs/run00/run2/run2_fit/TRK-v8-3l-fast-fix-vec_20261205-T110535/config.yaml
