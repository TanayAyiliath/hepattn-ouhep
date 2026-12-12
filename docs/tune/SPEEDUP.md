# SPEEDUP: faster screening on more hardware (2026-12-12)

Investigation only. No fits were submitted for this report: round-2 s42 runs separately, on T's instruction. Every
pre-flight was 20 steps, apart from one 300-step profile. Raw output is in
`/ourdisk/hpc/ouhep/tanay/dont_archive/tune/speed/<tag>/`. Job ids are in `speed/jobs.txt`, and the configs with their sha256
are in `configs/hwpf_*.yaml` and `configs/pixpf_*.yaml`.

## 1. Pix0.6: the 61 s/step is the serial Hungarian matcher

**Runs.** Four 20-step pre-flights of `tracking-mamba-pix06.yaml` (paper config with the Mamba encoder), each on 1×L40S
(36871769–72). They were identical except for the matcher. Times are means over steps 6–20 in s/step, from cuda-synced
timers (`speed/speedprof.py`).

| matcher | solver used | data | forward | loss (of which matcher) | backward | optim | **total** | step-20 loss | grads finite |
|---|---|---|---|---|---|---|---|---|---|
| serial (current A2 fix): scipy, 1 process | scipy | 0.42 | 0.09 | 84.93 (**84.79, 99%**) | 0.20 | 0.02 | **85.3** | 147.57 | yes |
| **paper**: scipy + adaptive → lap1015, spawn pool ×3 | lap1015_late | 0.52 | 0.09 | 3.78 (3.64, 88%) | 0.23 | 0.02 | **4.15** | 147.53 | yes |
| lap1015, serial | lap1015_late | 0.35 | 0.08 | 5.46 (5.32) | 0.19 | 0.02 | 5.77 | 147.48 | yes |
| lap1015, thread pool ×4 | lap1015_late | 0.08 | 0.09 | 6.65 (6.51) | 0.23 | 0.02 | 7.02 | 147.57 | yes |

1. **Where the time goes.**
   - The matcher takes 99% of the step.
   - Mask attention and the rest of the forward pass take 0.09 s.
   - The loss without the matcher takes 0.14 s, and backward 0.2 s.
   - The earlier 61 s/step on RTX Pro 6000 (36869967) is the same serial-scipy cost; that CPU is faster than the L40S nodes' (85 s).
2. **Paper branch matcher** (pippa/hepattn-dq-gcp 454d879, `tracking-eta4-pt600-epochs.yaml`): `default_solver: scipy`,
   `adaptive_solver: true` (`adaptive_check_interval: 1000`), `parallel_solver: true`, `parallel_backend: process`,
   `n_jobs` = number of decoder layers (3).
   - At step 0 the adaptive check timed every solver and picked `lap1015_late`.
   - The spawn pool then solves the 4 cost matrices of a step (3 decoder layers plus the final layer) in parallel.
   - **4.15 s/step, 20.5× faster than serial.** Loss at step 20 equals serial to within 0.04 (147.53 vs 147.57).
   - Torch peak memory is the same for all variants (10.7 GB allocated).
   - It is the fastest variant and the setting T prefers, so it is the recommendation.
   - Pix0.6 epoch at 4.15 s/step: 1,416 events/epoch on 1 GPU → about 1.6 h/epoch. That is an upper bound, since the
     matcher cost falls once the model sharpens (see §4).
   - On the extended data (7,080 train events) an epoch would take about 8 h at the start, dropping later.
3. **Queries actually used early in training: all 4,000, at every step.**
   - The untrained first-hit head passes threshold 0.3 for every hit, so the top-k fills N_max.
   - The cost matrix is 4 × 4000 × 4000 every step, against 2,033–3,072 true particles.
   - T's guess was right: early cost is set by N_max, not by the event.
   - The later drop in query count could not be measured in 20 steps; the first full epoch with the faster matcher will log it.
4. **What guards against the old hang if the faster matcher is used.**
   - The hang behind the A2 fixes was not in the matcher. It was a **forked DataLoader worker deadlock** (fork after
     threads, all threads stuck in futex wait; `2026-12-05_overnight-log.md`) with `num_workers` > 0.
   - The paper's parallel process matcher ran a full phase-C fit without a hang (`2026-12-04_run-00_phaseC-setup.md`).
   - Guards to keep:
     - (a) `num_workers: 0`: no forked workers;
     - (b) the matcher pool uses the **spawn** start method (`matcher.py` `_get_process_pool`: `get_context("spawn")`),
       so no locks are inherited by fork;
     - (c) the 20-min stall watchdog, plus resume from `last.ckpt` (2 slots), plus excluding a node after 2 hangs;
     - (d) `nan_to_num` in the matcher and the `assert pred_idxs >= 0` check.
   - One residual risk is a pool worker dying (OOM-killed). `Pool.map` would then block, and the watchdog would catch
     that as a stall.

## 2. Hardware: GPU inventory and pre-flights (cmpB/S2 setup, 2 GPUs, 20 steps)

**Inventory.** Partitions are `gpu` and `sooner_gpu_test*`; `ouhep_gpu` is excluded by T's rule. All partitions have a
2-day limit, and `sbatch --test-only` was accepted on every one.

| GPU (arch) | nodes × GPUs | partitions | availability 2026-12-12 | step-20 loss (ref 1091.23) | s/step, median of steps 8–20 | torch peak / GPU |
|---|---|---|---|---|---|---|
| **RTX Pro 6000 Blackwell (sm_120)**, reference | c1091–1093 × 2 | gpu | 2 of 3 nodes are our A1/A2 runs; c1091 used by others | 1091.23 | 18.9 | ~10.7 GB |
| H100 80 GB (sm_90) | c1036 × 4, c1039 × 2 (c1037 reserved until Dec 16) | sooner_gpu_test_h100, gpu_h100_quad, gpu | full; earliest 2-GPU start ~8 h out | 1092.24 | 19.9 | 76 GB (nvidia-smi, shared node) |
| RTX 6000 Ada (sm_89) | c973–975 × 2 | sooner_gpu_test_ada_dual, gpu_ada_dual, gpu | busy; started after ~2.5 h | 1092.43 | 18.5 | ~8 GB |
| L40S (sm_89) | 7 nodes × 4 | sooner_gpu_test, gpu_l40s_quad, gpu | best 1-GPU availability; 2 GPUs within ~1–8 h | 1092.26 | 27.7 | ~44 GB (nvidia-smi) |
| A100 (sm_80) | 6 nodes × 2 | gpu_a100, gpu_dual, gpu | **unavailable**: c860 reserved until Dec 16, c859 stuck completing, rest full; cancelled (T) | — | — | — |

- **Environment.**
  - torch is built for sm_70/75/80/86/90/100/120.
  - flash_attn has SASS for sm_80/90/100/120; selective_scan for sm_75/80/87/90/100/120. Neither has PTX.
  - sm_89 (L40S and Ada) runs the sm_80/86 cubins through same-major binary compatibility. Triton kernels compile per arch at run time.
  - Every type ran without a rebuild. A future arch outside these major versions would need flash_attn and mamba_ssm
    rebuilt with that arch (`TORCH_CUDA_ARCH_LIST`), which was not attempted.
- **Equivalence.** Step-20 loss matches within 0.1% on every type, which is bf16 noise; step 1 matches to 0.7.
- **Speed.** With the serial matcher, s/step is set by the CPU (matcher), not the GPU. H100 and Ada match RTX Pro 6000.
  L40S is about 1.5× slower, because of a slower CPU and because its pre-flight ran on 2 of 4 GPUs of a shared node.
- **nvidia-smi peaks** include whatever else runs on a shared GPU. The torch allocator peak (MemProbe) is about 10.7 GB
  on every type. All types have room for N_max 4000.

## 3. Cost per run (S2-type 10-epoch screen, 2 × RTX Pro 6000, serial matcher)

**Measured** from round 1 (median over 17 runs, `diag/steps.csv`):

| item | serial matcher (today) |
|---|---|
| env start and first step | ~2 min (warm node) |
| epoch-0 training | **50 min** (steps 1–350 at 7.0 s/step, 351–708 at 1.5) |
| epochs 1–9 training | 9.5 min each (~0.8 s/step) |
| validation (354 events) | 1.6 min/epoch |
| **fit, 10 epochs** | **≈ 2.5 h**, plus eval ~15 min |

**300-step profile from scratch** (36870904, RTX Pro 6000, 2 GPUs; s/step; the "loss" column includes the matcher):

| steps | data | forward | loss (matcher) | backward | optim | total | matcher share |
|---|---|---|---|---|---|---|---|
| 1–50 | 0.44 | 1.91 | 15.86 (15.75) | 1.39 | 0.02 | 21.1 | 75% |
| 50–150 | 0.35 | 0.04 | 6.51 (6.48) | 0.10 | 0.02 | 7.3 | 89% |
| 150–300 | 0.32 | 0.04 | 1.66 (1.64) | 0.10 | 0.02 | 2.4 | 68% |

**Matcher variants on cmpB/S2** (2 × RTX Pro 6000, 20 steps, same measure as the 18.9 s/step reference):

| variant | s/step | step-20 loss |
|---|---|---|
| lap1015 | 3.6 | 1092.05 |
| adaptive | 3.7 | 1094.10 |
| thread pool ×4 | 6.0 | 1092.87 |

- The lap and adaptive variants are about 5× faster than serial scipy in the early steps.
- **Estimated saving with the paper matcher** (matcher share as profiled, matcher time cut 5×):
  - epoch 0 from ~50 to ~20 min;
  - later epochs from ~9.5 to ~6 min;
  - **fit from ~2.5 h to ~1.5 h (−40%).**
  - This is an estimate: no full run has used the parallel matcher yet.
- **Validation on a fixed 177-event subset** (same list for all screens, logged):
  - saves ~0.8 min/epoch, ~8 min per 10-epoch run (~5%);
  - it halves the precision of val/loss, so worth it only together with the halving rule below.
- **Hardware:** no per-run speed-up from other GPU types. The gain is **more lanes**: Ada and H100 run at RTX speed.

## 4. Proposed screening protocol

1. **Comparability.**
   - A comparison stays on one GPU type and one matcher setting.
   - Round 2 is RTX Pro 6000 with the serial matcher, as S2 (T).
   - A new lane type (Ada, H100) first runs an **S2 s42 anchor** on that type before its cells are compared with it.
   - Evals may run on any type.
2. **Matcher.**
   - After round 2, switch every screen to the paper matcher (scipy adaptive → lap1015, spawn pool), with `num_workers` 0
     and the watchdog kept.
   - This needs a new S2 s42 anchor once, because a different solver can pick different assignments on ties.
3. **Successive halving.**
   - s42 of every cell runs first.
   - At the end of epoch 4 (5th validation, step 3,540), **drop the cell if val_s42(ep4) > S2_s42(ep4) + 0.3 = 4.03 + 0.3 = 4.33
     and no drop has happened by ep4.** Drop means val falls by > 1.0 within 2 epochs, windows starting at ep ≥ 1, landing below 3.5.
   - Surviving cells get s2 and s3.
   - On round 1 this rule keeps S1 (4.23), S4 (4.14) and S2. It drops S3 (4.78) and S5 (4.89), the two worst cells at
     epoch 10 (eff_dm 0.674 / 0.696).
   - Caveat: single seeds do drop late (S5 s3 at ep9, S6 s3 at ep5). That is why the rule compares s42 against S2's
     s42, which also had not dropped by ep10, rather than against an absolute value.
   - A cell with non-finite loss is stopped at once by the EarlyStopping NaN guard. Spikes alone (S6 s2: 8.7 at ep2) do not drop a cell.
4. **Login node:** only gates, config resolution and saving, post-processing, plots and Obsidian notes. Unchanged.

## 5. Round-2 wall time (T2, T6, A1, A2, A3 × 3 seeds = 15 fits; T1 dropped; T3/T4 skipped, clip already on)

| plan | runs | lanes | per run | ETA |
|---|---|---|---|---|
| old plan (7 cells × 3, 3 lanes) | 21 | 3 | 2.75 h | ~21 h |
| as running: all 15, serial, RTX only | 15 | ≤3 RTX (c1091 often busy) | 2.75 h | ~14–21 h |
| **proposal: s42 (5) now, halving at ep4, s2/s3 for survivors only** | 5 + 2×k | 2–3 RTX | 2.75 h | s42 done ~10:00; with k = 2–3 survivors, done ~16:00–19:00 today |
| proposal + Ada lane (S2 s42 anchor first, +2.75 h) | same | 3 RTX + 1–3 Ada | 2.75 h | saves ~3 h when Ada nodes are free |

- A1/A2 s42 started at 03:06 and 03:10. T2, T6 and A3 s42 start as RTX lanes free up (~05:45).
- The epoch-4 check for A1/A2 falls at ~04:50; for T2/T6/A3 at ~07:30.
- Round 3 onwards with the paper matcher: about 1.5 h per fit, so ~1.8× the screening rate on the same lanes.

## 6. Recommendation (decisions for T)

1. Pix0.6 fit: use the paper matcher (4.15 vs 85 s/step, same loss). Its pre-flight is already passed with it: the `paper`
   variant above, 36871770.
2. Keep round 2 on the serial matcher, as T set it. Apply the epoch-4 halving rule (4.33) before submitting s2/s3.
3. From round 3, use the paper matcher with one new S2 s42 anchor. Add Ada and H100 lanes only after an S2 anchor on that type.
4. Optional: a 177-event validation subset, saving ~5%.
