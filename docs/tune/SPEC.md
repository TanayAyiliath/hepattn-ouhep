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
- 2026-12-10 18:58 USER (pre-flight overhead cuts, apply from the next submission; running jobs untouched):
  1. Mamba unit tests once per code tree, not per job: UNITTEST/<commit>.ok (+ .log), written by a 1-GPU job (envtime.sh);
     submit_run.sh and the job assert that a recorded pass exists for the same src/ + tests/ + scripts/ tree as HEAD.
     (Commits that only touch docs/ do not need a re-run.)
  2. Config gate + full LR-schedule check run on the login node (run.sh gate, called by submit_run.sh) BEFORE sbatch;
     they write <run>/GATE_OK = sha256 of the resolved fit config + code tree id. The GPU job re-resolves the config
     (print_config, needed for merged_fit.yaml anyway) and aborts unless hash and tree match GATE_OK.
  3. Pre-flight and fit in ONE allocation (run.sh pffit): 20-step check, and only if it passes the fit in the same job.
     r1 (afterany pffit) and r2 (afterany r1) stay separate; they exit at job start, before any env set-up, when
     FIT_DONE or PF_FAILED exists (TUNE_SKIP_IF). eval: afterany r2, exits at once without FIT_DONE.
  4. Env start-up measured (envtime.sh). Observed: S1 pf on a cold c1089: find|cat warm-up 3.8 min + version-print
     imports 17 min + gate print_config 5 min; S3 pf right after on the now-warm c1089: job start -> run.sh 12 s, gate 22 s.
     The warm-up missed flash_attn_2_cuda*.so (1.0 GB) and selective_scan_cuda*.so (0.42 GB), which sit directly in
     site-packages; now included. TUNE_ENV_MODE=pack (env tar.zst extracted to /lscratch/$JOB) vs ceph: default set
     from the envtime.sh numbers (below).
- 2026-12-10 19:00 USER: fits first, not infra. Pending S1/S2 s42 chains cancelled and resubmitted under v2 (F4 pf had started -> left on the old flow). Unit tests: one 1-GPU job now (36837391, first free RTX6000); v2 chains wait on it afterok instead of on envtime. Default env stays Ceph in place (+ warm-up incl. the big .so) until packing is proven faster; c1089/c1092 are excluded only for the timing job. No further infra changes after the packing decision unless a job fails.

## Env packing decision (2026-12-10 20:40, envtime job 36837339, cold c1093)
- Cold Ceph env, first job on a node: warm-up 4.1 min + imports 21.6 min (lightning 12.2 min, run_tracking 4.3, mamba_ssm 3.1,
  mamba_encoder 1.3, torch 0.7) = ~26 min. Warm node (2nd run): 13.4 s.
- Packing is NOT faster: building the tarball reads the same cold Ceph files; in 64 min it wrote 0.39 GB of ~15 GB and the job
  hit its 1.5 h limit. Extraction (part B) was never reached. Partial file left as /scratch/tanay/tune/envpack/mamba_env.tar.zst.tmp
  (not used by anything).
- DECISION: keep TUNE_ENV_MODE=ceph (default). Pack mode stays in tune_job.sbatch but unused. Infra frozen from here unless a job fails.
- Cost now: ~26 min once per cold node; our nodes c1089/c1092/c1093 are warm, c1090/c1091 would pay it once.

## S6 added (T, 2026-12-11)
- S6 = LR x8 (initial/max/end), unmask_all_false false, pct_start as cmpB; seeds 42/2/3; same 10-epoch protocol; one lane each (3 concurrent).
- Scripts: S6 added to run.sh (lrs_json), gate.py, sched_check.py, s_summary.py. Nothing else changed.
- Eval fix (same day): run.sh eval and f4_run.sh eval export HEPDIAG_OUT (all 15 first evals failed without it).

## Standing rules (T, 2026-12-12)
1. Saved configs: before every fit or eval, the fully resolved config (after all overrides) is saved to
   ~/research-log/tune/configs/<run>.yaml (fit) and configs/<run>_eval.yaml (eval), sha256 recorded in STATUS.md.
   The job aborts if the config it resolves at start differs from the saved one. Nothing is submitted without a saved config.
   Implementation: run.sh gate (login node) writes both files + STATUS line; pffit compares merged_fit.yaml with
   configs/<run>.yaml; eval re-resolves configs/<run>_eval.yaml and runs it. (Round 2 cells T*; phase-1 S* runs predate the rule.)
2. Obsidian notes: one per run and one per cell summary in ~/research-log/tune/obsidian/ (T's vault format: file
   YYYY-MM-DD_<run>.md, frontmatter tags [ouhep, type/run, exp/tune-<cell>, stage/..., model/mamba2-split, branch/mamba-tune,
   gpu/N, order/phi, run/<run>], date, runs, branch, status; body: one-line summary, settings table, results, anything
   unusual, full resolved config in a collapsed yaml block). ~/research-log/tune/obsidian.tgz kept up to date.

## Phase 2 (T, 2026-12-12)
- A: data prep de-serialised (train_2 first, then 3/4/5 in parallel, then split extension); partitions normal,32gb_20core; 1 h, 16 cpu, 16 GB.
- C: round 2 = T1 (S2 peak, start = final = peak/5), T2 (linear warm-up 2%, hold, ReduceLROnPlateau 0.5/2/1e-6);
  T3/T4 skipped: gradient clipping is already on (gradient_clip_val 0.1, algorithm norm) in cmpB, Track S and the paper.
  Code commit 885f997 (wrapper warmup_plateau; tunediag grad-norm rows). Lion beta1 in T2: 0.95 -> 0.85 over the
  warm-up (as OneCycle), then held at 0.85.
- D: tracking-mamba-pix06.yaml written and gated, pre-flight only; fit waits for extended data + F4 retrain + round-2 choice.

## Standing rule (T, 2026-12-12): no ouhep_gpu
- Avoid ouhep_gpu (c1089/c1090) for now. All new and pending jobs use `gpu` and the `sooner_gpu_test*` partitions only;
  ouhep_gpu only if T says so. Done: tune_job.sbatch default partition = gpu; all 32 pending/held jobs that listed
  ouhep_gpu moved to partition=gpu with scontrol (RTX6000 gres exists only in gpu besides ouhep_gpu).
- Matcher (T): prefer the paper's setting (default_solver scipy, adaptive_solver true -> lap1015, parallel_solver true,
  parallel_backend process (spawn pool), n_jobs = num_decoder_layers) unless the Pix0.6 pre-flights show a clear winner;
  keep num_workers 0 (the real cause of the old hang: forked DataLoader workers) and the stall watchdog.

## Round 2 start (T, 2026-12-12)
- s42 only, now: T2 (released after re-gate), T6, A1, A2, A3 on `gpu` (RTX Pro 6000, as the S2 anchor), matcher unchanged
  from S2 (serial scipy). s2/s3 wait for the epoch-4 check and SPEEDUP.md.
- T3/T4 skipped: gradient clipping already on everywhere (gradient_clip_val 0.1, algorithm norm; clips 100% of steps). T confirmed.
- T1 dropped (cancelled).
- T6 = S6 (LR x8: 8e-7 -> 4e-4 -> 8e-5) with pct_start 0.2 (peak at step 4248).
- A1/A2/A3 = AdamW, peak 6e-4 / 1.5e-3 / 3e-3, initial = peak/25, end = initial/1e4, pct_start 0.1, betas (0.9, 0.95)
  fixed (OneCycle cycle_momentum off, so beta1 stays 0.9), weight_decay 0.05 with no decay on A_log, D, dt_bias, norms
  and biases (lrs_config.wd_exclude, code cc5a988). Grad clip = cmpB's 0.1 norm (T: only the optimizer changes vs S2).
- Optimizer before cc5a988 (all runs so far): one parameter group, weight_decay applied to every tensor; mamba_ssm's
  `_no_weight_decay` flags (48 tensors: A_log, D, dt_bias in 16 Mamba mixers) were never read. Model: 8.44M params, 282
  tensors, 190 with ndim < 2 (47k params). With wd_exclude: 92 tensors decay, 190 do not (all 48 flagged ones included).
  Lion cells keep the old behaviour (key absent), so their resolved configs and runs are unchanged.
