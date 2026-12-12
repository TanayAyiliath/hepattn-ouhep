# cc-sfc: GPU test of space-filling-curve (SFC) hit ordering (written 2026-12-12)

This is new research, separate from the Mamba tuning. Paste it into a NEW tmux session `cc-sfc`, started in ~ with `claude --dangerously-skip-permissions`. Wait for its first action, then press Ctrl-b d. It shares GPUs with cc-mamba, so it uses at most 2 single-GPU jobs at a time.

```text
You are cc-sfc. Task: test on GPU whether space-filling-curve hit orderings let the windowed encoder (attention, then Mamba) keep tracking efficiency with a much smaller window. This is a new research line, separate from cc-mamba's tuning. Pre-authorised for 24 h: you may create worktrees and branches, commit, submit jobs (max 2 single-GPU jobs at once) and write scripts. Do NOT touch ~/hepattn-cmp, ~/hepattn-tune or cc-mamba's jobs, do NOT download data and do NOT delete checkpoints. Avoid ouhep_gpu nodes c1089/c1090. Use -p gpu,sooner_gpu_test*, which have A100/H100/L40S/Ada GPUs and are env-compatible. Record the GPU type per run.

BACKGROUND (from a CPU study, branch sfc-ordering on GitHub, studies/sfc/README in the commits):
- Metric "chain@w" = fraction of reconstructable tracks whose consecutive hits (in r) are all within w/2 sequence positions, i.e. connected through a sliding window of width w.
- Pixel, F3-filtered (~12k hits, 49 val events):
  - phi sort: chain@32 0.12, @64 0.47, @128 0.93, @512 0.997.
  - Two half-shifted eta-band orders (band width 0.5 in eta, phi inside each band, snake; the partner order shifted by 0.25 in eta and rotated by pi in phi), alternated across layers: chain@16 0.93, @32 0.993, @64 0.997.
  - Isotropic Hilbert curve: @64 0.76, @512 0.92, worse than bands.
  - The dominant smear is hit eta from the vertex z0 spread, not phi curvature.
- Full detector (pixel + strips, ~39k hits, truth-emulated filter):
  - phi@512 0.55 (0.41 at pT 0.6-1 GeV).
  - Band pair @512 0.993.
  - Band pair plus curvature-corrected phi orders (q/pT = +-1/GeV) @64 0.986.
- Code on branch sfc-ordering (from main):
  - src/hepattn/utils/sfc.py: band_key, sfc_field names sfc_band0p5, sfc_band0p5_sh, sfc_band0p5_cp1, sfc_hilbert7.
  - Encoder multi-order: x_sort_value of shape (B, N, K); layer i uses order i % K.
  - MaskFormer input_sort_field may be a list.
  - data.py computes sfc_* input fields in load_event and keeps them fp32.
  - Tests: tests/utils/test_sfc.py, including GPU-marked flash tests. Run those on a GPU node first.

SETUP
1. git fetch origin sfc-ordering. Make worktree ~/hepattn-sfc on a new branch sfc-gpu created FROM TAG cmp-v1, so the cmp 3x3 recipe and fixes are kept. Port the sfc-ordering commits onto it (cherry-pick 64af92f, b1b720f and 721c69a; resolve conflicts by hand).
   - The mamba branch changed encoder.py, maskformer.py and data.py.
   - Keep fp32 inputs, the stable fp32 argsort and every cmp fix.
   - Also add multi-order support to MambaEncoder (models/mamba_encoder.py) the same way: per layer, sort by key i % K, run the layer, then unsort. Use wrap 0 for band keys, because eta ends are not periodic.
   - Run tests/utils/test_sfc.py plus the existing test suite on a GPU node. All must pass.
2. Shared dir ~/research-log/sfc/ containing SPEC.md, STATUS.md and results/. Ckpts go in /ourdisk/hpc/ouhep/tanay/dont_archive/sfc/<run>/.
   - Reuse cmp work practices: sitecustomize import assert, source ~/.bashrc before sbatch, never export CC, a pre-flight before every fit, a resolved-config diff gate vs the matching cmp run (only order/window/run name/seed/paths may differ), a 20-min stall watchdog, and STATUS.md lines.
   - Save the full resolved config before every run, and write an Obsidian note per run to ~/research-log/sfc/obsidian/ (T's rule).
3. CPU sanity check: run studies/sfc/run_metrics.py, adapted to read our F3 val outputs for all 354 val events, and confirm the chain@w numbers above within ~0.01. Put the table in results/locality_354.md.

EXPERIMENTS (pixel, cmp data/filter/split; use the current best training recipe from ~/research-log/tune/ phase 1/2 summaries, i.e. the LR cell that makes the val-loss drop most reliably; state which one you used. 1 GPU, 10 epochs, seeds 42 and 2)
Attention encoder (cmpA architecture):
  E0  phi, window 512 (baseline at this recipe)
  E1  phi, window 64
  E2  input_sort_field [sfc_band0p5, sfc_band0p5_sh], window 64
  E3  same as E2, window 32
  E4  sfc_hilbert7, window 64
Mamba encoder (cmpB architecture):
  M0  phi, wrap 256 (baseline at this recipe)
  M1  [sfc_band0p5, sfc_band0p5_sh], wrap 0
Priority order: E0, E2, E1, M0, M1, E3, E4 (seed 42 first for all, then seed 2).
Per run: eff_dm, fake_dm, dup, eff vs pT and vs eta (graphs-pipeline format if it exists), val loss curve, whether the loss drop happened, s/epoch.

TIMING (one GPU type, same node for all, bf16, batch 1, 100 val events after 10 warm-up):
encoder ms, decoder ms and total ms for E0-E4 and M0-M1. Also report the cost of the extra per-layer sort/unsort.

STOP POINT: write ~/research-log/sfc/REPORT.md with a one-page table of runs x metrics, the timing table, eff vs pT plots for E0 vs E2 vs E3, and a recommendation (does a band-ordered window of 32-64 match phi@512?). Commit, push if a PAT is available (otherwise commit locally and say so), and wait for T. Do not start full-detector (strip) runs. Those need a new data and filter setup, and T decides that.
```
