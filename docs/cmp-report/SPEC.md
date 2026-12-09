# Comparable runs for Thu 10 Dec meeting: shared spec (all three CCs read this)

cc-mamba writes this to ~/research-log/cmp/SPEC.md as its first action. It is the single source of truth.

## Matrix: 3 models x 3 seeds = 9 fits, then 9 evals + 1 timing job
| id | model | encoder | hit order | config |
|---|---|---|---|---|
| A | MaskFormer | attention, sliding window 512, wrap | phi | tracking-cmp-A.yaml |
| B | Mamba-2 | BiMamba2, bidir_mode split, 5.04M | phi, wrap 256 | tracking-cmp-B.yaml |
| C | Mamba-2 | BiMamba2, bidir_mode split, 5.04M | eta, wrap 0 | tracking-cmp-C.yaml |
Seeds 42, 2, 3. Run names cmp{A,B,C}_s{42,2,3}. Priority order: s42 of A/B/C first, then s2, then s3.

## Identical for every run (the config diff gate enforces it)
- Code: one pinned commit, tag `cmp-v1` on branch mamba-ssm, run from worktree ~/hepattn-cmp (detached at cmp-v1, nobody edits it). One env (the mamba env) for all 9, via ~/research-log/cmp/cmp_job.sbatch, which asserts hepattn.__file__ is under ~/hepattn-cmp/src and prints torch/CUDA/flash-attn/mamba_ssm versions.
- Data: all 1,416 train / 354 val events, F3 filter outputs at threshold 0.1 (paths from ~/research-log/run0_handoff.md).
- 2 GPUs DDP (devices 2, batch 1 per GPU), 30 epochs, OneCycle as in Run 0 config (LR unchanged), bf16-mixed, input_dtype float32, feature_clip charge_frac 1.0.
- Phase A2 fixes on: serial matcher (adaptive_solver false, n_jobs 1, parallel_solver false), num_workers 0, nan_to_num in matcher.py, EarlyStopping NaN guard.
- Checkpoints: top-3 by val loss + last. Eval = best val-loss checkpoint.
- Hardware: RTX Pro 6000 Blackwell (gpu or ouhep_gpu partition, same gres). Record node per job.
- Allowed config differences between A, B, C: encoder block, input_sort_field, wrap, run name, seed. Anything else fails the gate.

## Eval (identical for all)
Same metrics.py / metrics_pt.py path for all 9 (pin it in SPEC.md). 354 val events. Report: eff_dm, eff_lhc, eff_perfect, fake_dm, fake_lhc, dup, val/p0.5_eff, pT table (0.6-0.9, 0.9-1.5, 1.5-3, 3-10, >10: kept by filter, eff, end-to-end), eff vs eta (5 bins), best epoch, best val loss, wall time, s/epoch, hangs/resumes. Write ~/research-log/cmp/results/<run>.json.
Note in every table: checkpoint chosen on val and scored on val (no separate test split).

## Hang policy
- Stall watchdog 20 min on every fit. On a hang: record node + epoch + step in ~/research-log/cmp/HANGS.md, resume from last.ckpt (verify epoch, step, LR), up to 2 resumes per run. Same node hangs twice: --exclude it for all later jobs.
- Before the first fit, check for node-local disk on the GPU nodes ($TMPDIR or /lscratch, df). If >= 2x the F3 h5 size is free, stage inputs there at job start and read from it. Checkpoints/logs go to /ourdisk/hpc/ouhep/tanay/dont_archive/cmp/<run>/ (not /scratch).

## Shared rules
- Each CC: at most 2 running GPU jobs (each 2 GPUs) and at most 1 pending. Never cancel other users' jobs.
- Nobody edits src in ~/hepattn-ouhep, ~/hepattn-mamba or ~/hepattn-cmp after cmp-v1 is tagged. Logic goes in scripts under ~/research-log/tools/ or ~/research-log/cmp/.
- source ~/.bashrc before every sbatch. Pre-flight every fit (limit_train_batches 20, limit_val_batches 5, 1 epoch, 2 GPUs, LR check, config gate) and chain the real job afterok.
- STATUS lines in ~/research-log/cmp/STATUS.md after every job event: time, CMP_CC (session label), job id, run, state, next.

## Deadlines (Central time)
- Mon 20:00 go/no-go 1: all started fits past epoch 1 at expected s/epoch.
- Tue 12:00 go/no-go 2: any fit that cannot finish by Wed 06:00 is cancelled and its model reported with fewer seeds.
- Wed 08:00 all evals done. Wed 12:00 final report ready for T.

## Pinned (added by cc-mamba during setup; the spec above is verbatim)
- Code: tag `cmp-v1` = commit 4f11636f20479319ec2bf848f0e0f394baa8befc (branch mamba-ssm); worktree ~/hepattn-cmp.
- Configs: src/hepattn/experiments/trackml/configs/tracking-cmp-{A,B,C}.yaml (made by ~/research-log/cmp/make_configs.py from /scratch/tanay/run00/run0/run0_tracking_thr0.1.yaml).
- Eval scripts (same for all 9): ~/research-log/cmp/pinned/metrics.py (sha256 15e151d1…) and ~/research-log/cmp/pinned/metrics_pt.py (sha256 39f1e5cf…).
  They are byte copies of /scratch/tanay/run00/metrics.py (f20e7f17…) and metrics_pt.py (a5f85111…), with one change: the sys.path line imports hit_evaluate / track_evaluate from ~/hepattn-cmp (frozen) instead of ~/hepattn-ouhep. The helper files are byte-identical in both trees at pin time.
  JSON: ~/research-log/cmp/eval_extra.py (same definitions, cross-checked against metrics.py output) -> results/<run>.json.
- Job wrapper ~/research-log/cmp/cmp_job.sbatch (partition ouhep_gpu,gpu, gres RTX6000:2, 2 tasks). Chain: ~/research-log/cmp/submit_run.sh <M> <seed>.
  Eval runs after the fit chain (afterany on fit/r1/r2) and only if the run has FIT_DONE.
- Node-local disk: /lscratch/$SLURM_JOB_ID (per-job xfs, 53 GiB on a 1-GPU job). Inputs (29 GiB) are staged there when there is room (run.sh stage()); the saved config.yaml then holds /lscratch paths, and eval_run.sh resets them to /ourdisk.
- Phi ties: 17,014 duplicate fp32 phi values over the 354 val events (all events). Encoder argsort made stable before the tag.
- 2026-12-07 14:40 USER OVERRIDE of the staging rule above: /lscratch staging is OFF for all cmp jobs (pre-flights and fits); inputs are read in place from /ourdisk (earlier hangs were linked to /scratch, not /ourdisk; staging 29 GB/job costs more than it saves). run.sh stage() is a no-op unless CMP_STAGE=1.
- 2026-12-07 14:40 Pre-flights run with -t 00:40:00. run.sh prints "[ts] STAGE ..." lines at each wrapper stage; callback cmpstage.StageLog (~/research-log/cmp/pyboot, same for A/B/C) prints per-rank import / DDP-ready (with hepattn path) / first-batch lines.
- 2026-12-07 14:40 READY gate fallback (user): if B's resubmitted pre-flight fails for a reason unrelated to Mamba, cmpA_s42's pre-flight is run as the READY gate instead.
- DEVIATION (user, 2026-12-07): /lscratch staging disabled for ALL cmp jobs (dry runs and real runs); inputs read in place from /ourdisk. (Reason given: 29 GB copied per job was the top hang suspect. The 36723410 hang itself was a wrapper `wait` bug in stage(), now fixed; staging stays off regardless.)
- READY gate rule (user, 2026-12-07): B's dry-run pf is resubmitted once (36724434). If it fails for a non-Mamba reason (I/O, node, DDP init) -> cmpA_s42's pf is the READY gate; B keeps being diagnosed separately. If it fails for a Mamba-specific reason -> READY is written from A's pf anyway and B's error is reported in STATUS.md.
- Go/no-go 1 MOVED (user, 2026-12-07): Mon 2026-12-07 22:00 CT (was 20:00). By then every arm (A, B, C) must have at least its s42 fit training past epoch 1.
- 2026-12-07 17:05 Partitions: every cmp GPU job (pf, fit, resume, eval, timing, incl. gate-submitted) uses -p ouhep_gpu,gpu (cmp_job.sbatch). Candidates: c1089-c1090 (ouhep_gpu) and c1091-c1093 (gpu), each RTX6000 (RTX Pro 6000 Blackwell) x2, so 2-GPU DDP stays on one node. Same GPU model, so NOT a deviation. Partition and node per job: STATUS.md and results/<run>.json "jobs".
- 2026-12-07 17:40 CMP_CC RULE (user): the STATUS label variable is CMP_CC, never CC. CC/CXX are the C/C++ compiler variables (torch inductor/triton); exporting CC=<label> broke cmpA_s42 pf 36725138 and cmpC_s42 pf 36725175 (FileNotFoundError: 'cc-ouhep' / 'cc-eta (C)'). Shared scripts now: cmp_job.sbatch `unset CC CXX` at the top (every job submitted from now on); run.sh, eval_run.sh, submit_run.sh, gate_chains.sh `unset CC CXX` and label from CMP_CC (default by model: A cc-ouhep, B cc-mamba, C "cc-eta (C)"). Already-pending jobs carry the old cmp_job.sbatch copy but run run.sh/eval_run.sh at start, which unset CC/CXX. Per-CC copies: C/gate_chains_C.sh and C/submit_run_C.sh already use CMP_CC (cc-eta); tools/gate_chains_A.sh sets no CC (only a comment). cc and cc-eta: export CMP_CC=<label>, never CC.
- 2026-12-07 17:40 PROGRESS + WATCHDOG (user), all cmp fits/resumes started from now on (36725134 cmpB_s42 fit keeps the old settings): the diag progress row (steps.csv) is flushed every 10 steps (cmpstage.StageLog, env CMP_DIAG_FLUSH, default 10; was every 50 in mdiag). Stall watchdog (run.sh run_watched): 45 min (WD_STALL_FIRST=2700) until the segment's first epoch has ended (epochs.csv has a row), then 20 min (WD_STALL=1200). Reason: a fresh model runs ~18 s/step for its first ~200 steps (B s42), and 50 steps x 18 s left only 70 s margin under a flat 20 min.
- 2026-12-08 15:50 REFERENCE ROW cmpR0_s42 (user): the attention counterpart of M4 = tracking-cmp-A.yaml at cmp-v1 with trainer.devices 1 (1 GPU x 30 epochs = 42,480 steps), seed 42, F3 at 0.1, same wrapper/watchdog/eval. Not part of the 3x3 (Run 0 was cancelled). Scripts: run.sh/submit_run.sh model "R0" (A config + --trainer.devices=1, 1416 steps/epoch, all jobs 1 GPU, no Mamba unit tests); gate.py expects devices 1 for runs named cmpR0* and allows trainer.devices to differ only in pairs with R0 (tested: A/B/C/R0 PASS; a 1-GPU A config not named R0 FAILS). Eval chain as the others (afterok pf, afterany fit/r1/r2, runs only with FIT_DONE).
- 2026-12-08 21:55 (cc-mamba): gate.py compares trainer.devices as string ('1' from the --trainer.devices=1 override == 1). Caused cmpR0_s42 pf 36751698 FAIL; no effect on A/B/C (devices 2 from yaml, int).
