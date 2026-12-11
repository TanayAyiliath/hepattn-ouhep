# Mamba tuning phase: shared spec (cc-mamba, started 2026-12-10)

Scope: tune the Mamba tracking model. MaskFormer and eta ordering are out of scope.
Pre-authorised for 24 h from 2026-12-10: submit jobs, write scripts, create branches and commit.
NOT without asking T: downloading data, changing the 3x3 code (tag cmp-v1, ~/hepattn-cmp), deleting checkpoints.

- Code: branch `mamba-tune` (from mamba-ssm f427253), worktree ~/hepattn-tune. Every job records the commit it ran.
- Shared dir: ~/research-log/tune/ (SPEC.md, STATUS.md, HANGS.md, results/<run>.json, splits/, S_SUMMARY.md, PHASE1_REPORT.md).
- Checkpoints / logs: /ourdisk/hpc/ouhep/tanay/dont_archive/tune/<run>/ (job logs in .../tune/logs/).

## Work practices (mandatory)
1. Environment: the mamba pixi env. Every job asserts hepattn.__file__ is under ~/hepattn-tune/src (sitecustomize hack
   copied from ~/research-log/cmp/pyboot to ~/research-log/tune/pyboot) and prints the torch / CUDA / mamba_ssm versions,
   the node and the GPUs.
2. Submission: `source ~/.bashrc` before every sbatch (Comet key). Never export a variable named CC, CXX, CFLAGS, LDFLAGS
   or similar (CC is the C compiler; labels use CMP_CC). Partition `-p ouhep_gpu,gpu`, 2-GPU DDP on one node.
   Never cancel other users' jobs. After each sbatch, confirm with squeue that the job is actually queued.
3. Pre-flight before every fit: limit_train_batches 20, limit_val_batches 5, 1 epoch, same GPUs. Check: loss finite;
   LR at step 0 and the peak match the intended multiplier (full-schedule check, see Track S); ckpt and CSV paths written.
   The real fit is chained with --dependency=afterok:<pf>.
4. Config diff gate: before each fit, diff its resolved config against cmpB_s<seed>'s (/ourdisk/.../cmp/cmpB_s<seed>/merged_fit.yaml).
   Only the keys the cell is meant to change (LR, unmask_all_false, pct_start, stop epoch, run name, seed, paths, logging)
   may differ, otherwise abort.
5. Hangs: 20-min stall watchdog on every fit (no new step in the log = stalled; 45 min until the first epoch ends, as cmp).
   On a stall: log node, epoch and step in HANGS.md, kill it, resume from last.ckpt, check epoch, step and LR after resume.
   Max 2 resumes per run. Same node hangs twice -> --exclude it for all later jobs (EXCLUDE_NODES). Wrapper scripts never
   use a bare `wait` (it once hung on the nvidia-smi logger). Input staging stays OFF.
6. Monitoring: a background waiter per job (notification when it ends). A STATUS.md line after every job event
   (time, job id, run, state, node, next). squeue/sacct checked at least hourly.
7. Phase A2 fixes stay on: serial matcher, num_workers 0, nan_to_num in the matcher, EarlyStopping NaN guard; also
   bf16-mixed, fp32 inputs, charge_frac clip 1.0, stable fp32 phi argsort.
8. Change one thing at a time. Every setting per run goes in results/<run>.json (commit, node, GPUs, seed, LR, wall
   time, s/epoch, hangs).
9. GitHub push from OSCER needs a PAT. If the push fails, commit locally and tell T.

## Track S: LR / bootstrap screen on the 3x3 setup
Same data (data_all 1416 train / 354 val), filter (F3 @ 0.1), encoder (B: BiMamba2 split, phi, wrap 256), 2-GPU DDP as
cmpB, so curves are directly comparable to cmpB_s42/s2/s3. Base config = tracking-cmp-B.yaml.
- Logging: every 50 steps each loss term per decoder layer + LR -> <run dir>/losses.csv (next to the ckpt dir); val loss
  per epoch (epochs.csv, as cmp).
- Screening runs keep the 30-epoch OneCycle (total steps 21,240 as cmpB) but stop after epoch 10 (config key
  `model.stop_after_epochs: 10`), so epoch k matches cmpB's epoch k.
  Pre-flight LR check: the whole schedule (21,240 steps) is rebuilt on CPU from the resolved config and compared with cmpB_s<seed>'s
  logged LR (steps.csv) x multiplier at every step (S1-S4), and S5 against OneCycle with pct_start 0.01; plus the 20 pf
  steps run with `model.lrs_config.total_steps=21240` so the GPU-logged LR at steps 1..20 is compared too.
- Grid (seeds 42, 2, 3; x1 / unmask false = cmpB itself, not rerun):
  | cell | LR (initial, peak, end) | unmask_all_false | pct_start |
  |---|---|---|---|
  | S1 | x2 (2e-7, 1e-4, 2e-5) | false | 0.02 |
  | S2 | x4 (4e-7, 2e-4, 4e-5) | false | 0.02 |
  | S3 | x1 | true | 0.02 |
  | S4 | x2 | true | 0.02 |
  | S5 | x1 | false | 0.01 |
  Run names tune<S>_s<seed>, e.g. tuneS1_s42. Priority: s42 of every cell first, then s2, then s3.
- Drop = val loss falls by > 1.0 within 2 epochs. Per run: val loss per epoch vs cmpB same seed, drop yes/no + step,
  eff_dm / fake_dm / dup at epoch 10 (old metric, 354 val, eval_extra.py as cmp).

## Track N: new benchmark setup (CPU + 1 GPU)
- Data inventory, 80/10/10 split (fixed seed, event-ID lists in splits/, test never read by training/selection/tuning),
  Pix0.6 cuts (pT >= 0.6, |eta| <= 4, >= 3 pixel hits) in filter labels and tracking targets, paper metrics (upstream
  code if available), F4 filter (F3 recipe, new cuts + split, 1 GPU, 80 epochs, threshold for ~99% retention on val),
  upstream DQ / LSCA review (read only, no merge).

## Stop point
S_SUMMARY.md + Track N items 6-11 done -> PHASE1_REPORT.md, commit, wait for T. No train-to-plateau run, no architecture sweeps.

## Pinned / deviations (appended below as they happen)
- 2026-12-10 18:23 USER: if ouhep_gpu has no free node, use the gpu partition with the same GPU (RTX Pro 6000, gres RTX6000). Implemented for every job: tune_job.sbatch submits with --partition=ouhep_gpu,gpu and --gres=gpu:RTX6000:N, so Slurm starts each job on whichever partition frees an RTX6000 node first (ouhep_gpu c1089-c1090, gpu c1091-c1093). Never other GPU models. Partition and node are recorded per job (JOBS file, results json).
- 2026-12-10 18:41 USER: prioritize the gpu partition for now (groupmates are using ouhep_gpu). tune_job.sbatch now submits to -p gpu only (same gres RTX6000, nodes c1091-c1093); all pending tune jobs moved to gpu with scontrol update. tuneS1_s42_pf 36836385 was already running on c1089 (ouhep_gpu) and is left to finish (~20 min). Supersedes the ouhep_gpu,gpu rule above until T says otherwise.
- 2026-12-10 18:42 USER: ouhep_gpu may be the second choice (gpu first). Slurm does not honour partition list order (ouhep_gpu has PriorityTier 10 > gpu 2), so jobs stay -p gpu; a job is moved to gpu,ouhep_gpu only when T approves after seeing the gpu start estimate.
- 2026-12-10 18:44 USER: prioritize speed; ouhep_gpu and gpu both fine. tune_job.sbatch back to -p ouhep_gpu,gpu (RTX6000); all pending tune GPU jobs updated to ouhep_gpu,gpu. Lane limit (3 concurrent 2-GPU fits) unchanged.
- 2026-12-10 18:49 FIX: OSCER srun re-splits arguments on whitespace; cell overrides (lrs_config dict, unmask_all_false) now go in a per-job YAML (--config <run>/cell_<fit|pf>_<job>.yaml), and run.sh aborts on any argument containing whitespace. F4 pf total_steps likewise via a YAML file.
