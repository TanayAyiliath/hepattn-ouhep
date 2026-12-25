# Space-filling-curve hit ordering study

See REPORT.md for results. Data: OSCER sample (~/sfc_sample.tgz: 50 val events, F3 outputs + raw parquet), unpacked to a ROOT dir
(set in the scripts as /home/user/sfcdata; change it for OSCER).

- events.py: loaders (F3 pixel sample, full-detector truth-emulated, repo csv)
- metrics.py: chain@w / pair@w / gap metrics and the orderings
- run_metrics.py, run_ext.py, run_full.py, run_span.py: metric tables (out_*.csv, copies in results/)
- figures.py, fig_full.py: figures
- train.py (CPU probes: clustering / q/pT), learn_key.py (regressed eta key): not informative, see REPORT section 4
- run_metrics_f3.py: chain@w on the cmp F3 val outputs
- GPU follow-up (done): ../../docs/sfc/REPORT.md

Run with PYTHONPATH=../../src.
