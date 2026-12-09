# cmp report: attention (A) vs BiMamba2 phi+wrap (B) vs BiMamba2 eta (C), 3 seeds each

Start with RESULTS.md. Copied from the working folder ~/research-log/cmp on 2026-12-09; also at /ourdisk/hpc/ouhep/tanay/dont_archive/cmp/report/.

- RESULTS.md: per-run table, per-model mean ± std, loss drop analysis, next experiment, reference rows (M4, a1000, cmpR0_s42 partial), timing
- CONFIGS.md: every setting per run; EDITS.md (+EDITS_full.diff, EDITS_stat.txt): code changes vs upstream; MAMBA_IMPL.md; FILTER.md; SPEC.md: the run rules; HANGS.md
- plots/: PNG + PDF; results/: per-run eval JSON; scripts/: the generators and job wrappers (run from ~/research-log/cmp, not from here)
- Code for all runs: tag cmp-v1 (4f11636). cmpR0_s42 (1-GPU attention reference) finished 2026-12-09 11:47: no drop, eff_dm 0.7656.
