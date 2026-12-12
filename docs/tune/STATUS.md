# Tune STATUS (one line per job event: time | job id(s) | run | state | node | next)
# GPU budget (Track S): 3 lanes = at most 3 concurrent 2-GPU fits (RTX Pro 6000 nodes c1089-c1093, -p ouhep_gpu,gpu);
# later runs in a lane wait (afterany) for the previous run's fit segments, so they hold no resources while pending.
# Track N: at most 1 extra 1-GPU job (F4 filter) + CPU jobs.
2026-12-10 18:12 | 36836385,36836386,36836387,36836388,36836389 | tuneS1_s42 | chain submitted (pf, fit, r1, r2, eval; after none); squeue sees 5/5 | - | next: pf
2026-12-10 18:12 | 36836390,36836391,36836392,36836393,36836394 | tuneS2_s42 | chain submitted (pf, fit, r1, r2, eval; after none); squeue sees 5/5 | - | next: pf
2026-12-10 18:12 | 36836395,36836396,36836397,36836398,36836399 | tuneS3_s42 | chain submitted (pf, fit, r1, r2, eval; after none); squeue sees 5/5 | - | next: pf
2026-12-10 18:12 | 36836385 | tuneS1_s42 | pf RUNNING | c1089 | waiter on; S2/S3 s42 pf PD (Resources)
2026-12-10 18:15 | 36836444 | tuneN_split | CPU submitted | - | next: split_checks.md
2026-12-10 18:19 | 36836619 | tuneN_metric | CPU submitted (old vs new metric, a1000 + M4) | - | next: metric_compare/
2026-12-10 18:23 | - | all | note | user: fall back to gpu partition, same GPU; already the case (-p ouhep_gpu,gpu, gres RTX6000) | - | -
2026-12-10 18:34 | 36836385 | tuneS1_s42 | pf | pf started | node c1089
2026-12-10 18:38 | 36836917,36836918,36836919,36836920,36836921 | F4 | chain submitted; squeue sees 5/5 | - | next: pf
2026-12-10 18:38 | 36836444 | tuneN_split | COMPLETED (1416/177/177, KS ok) | c056 | splits/ + data_pix symlink dirs; F4 next
2026-12-10 18:41 | all pending | - | moved to partition gpu (user: leave ouhep_gpu to groupmates) | - | S1 pf on c1089 left running
2026-12-10 18:42 | 36836917 | F4 | pf RUNNING | c1092 (gpu) | gpu 2-GPU start estimate for S2/S3 s42 pf: 03:51 / 04:41 tomorrow; asked T about ouhep_gpu fallback
2026-12-10 18:44 | all pending | - | partition ouhep_gpu,gpu (user: speed first) | - | -
2026-12-10 18:48 | 36836390 | tuneS2_s42 | pf | pf started | node c1089
2026-12-10 18:49 | 36836385 | tuneS1_s42 | pf FAILED (gate PASS, LR x2 PASS 21240/21240; fit exit 2: srun wrapper re-split the inline JSON lrs_config) | c1089 | fixed run.sh (cell overrides via --config YAML); chain resubmitted
2026-12-10 18:49 | 36837091,36837093,36837094,36837095,36837097 | tuneS1_s42 | chain submitted (pf, fit, r1, r2, eval; after none); squeue sees 5/5 | - | next: pf
2026-12-10 18:50 | 36836390 | tuneS2_s42_pf | waiter on | - | -
2026-12-10 18:50 | 36837091 | tuneS1_s42_pf | waiter on | - | -
2026-12-10 18:50 | 36836395 | tuneS3_s42_pf | waiter on | - | -
2026-12-10 18:50 | 36836390 | tuneS2_s42 | pf RUNNING with the pre-fix run.sh (started 18:48:53, fix 18:49:25) -> expected to fail at the fit; not cancelled (needs T) | c1089 | resubmit S2 chain when it ends
2026-12-10 18:52 | 36836395 | tuneS3_s42 | pf | pf started | node c1089
2026-12-10 18:53 | 36836390,36836917 | tuneS2_s42, F4 | pf CANCELLED by T's OK (were running the pre-fix script) | c1089, c1092 | resubmit both chains
2026-12-10 18:53 | 36837126,36837127,36837128,36837129,36837130 | tuneS2_s42 | chain submitted (pf, fit, r1, r2, eval; after none); squeue sees 5/5 | - | next: pf
2026-12-10 18:53 | 36837131,36837132,36837133,36837134,36837135 | F4 | chain submitted; squeue sees 5/5 | - | next: pf
2026-12-10 18:58 | 36837339 | tune_envtime | submitted (cold-start timing A/B, pack env, unit tests once for HEAD) | - | next: choose env mode
2026-12-10 19:00 | S1/S2 s42 old chains | tuneS1_s42, tuneS2_s42 | CANCELLED while pending (T's OK) -> resubmit under v2 flow | - | F4 pf 36837131 had already started on c1092: left running (old flow)
2026-12-10 19:00 | 36837391 | tune_unittest | submitted (Mamba unit tests once for HEAD 0b97a3b) | - | S1/S2 pffit afterok on it
2026-12-10 19:10 | 36836395 | tuneS3_s42 | pf | pf PASS | node c1089
2026-12-10 19:10 | 36836396 | tuneS3_s42 | fit | fit started | node c1089
2026-12-10 19:10 | 36836395 | tuneS3_s42 | pf PASS (gate, LR x1 + unmask true, 20 finite steps 18.6 s/step, stop key, losses.csv) | c1089 | fit 36836396 RUNNING on c1089
2026-12-10 19:10 | 36837131 | F4 | pf | pf started | node c1092
2026-12-10 19:18 | 36837702,36837703,36837706,36837708 | tuneS2_s42 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after none); squeue sees 4/4 | - | next: pffit
2026-12-10 19:18 | 36837704,36837705,36837707,36837709 | tuneS1_s42 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after none); squeue sees 4/4 | - | next: pffit
2026-12-10 19:18 | 36837704,36837702 | tuneS1_s42, tuneS2_s42 | v2 chains submitted (login gates PASS 1060 s each); pffit waits afterok on unittest 36837391 | - | lanes.sh queuing the other 12 runs (3 lanes)
2026-12-10 19:18 | 36837714,36837715,36837716,36837717 | tuneS4_s42 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36837704:36837705:36837707); squeue sees 4/4 | - | next: pffit
2026-12-10 19:19 | 36837723,36837724,36837725,36837726 | tuneS5_s42 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36837702:36837703:36837706); squeue sees 4/4 | - | next: pffit
2026-12-10 19:19 | 36837731,36837732,36837733,36837734 | tuneS1_s2 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36836396:36836397:36836398); squeue sees 4/4 | - | next: pffit
2026-12-10 19:20 | 36837735,36837736,36837737,36837738 | tuneS2_s2 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36837714:36837715:36837716); squeue sees 4/4 | - | next: pffit
2026-12-10 19:20 | 36837131 | F4 | pf | pf FAIL | node c1092
2026-12-10 19:20 | 36837741,36837742,36837743,36837744 | tuneS3_s2 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36837723:36837724:36837725); squeue sees 4/4 | - | next: pffit
2026-12-10 19:21 | 36837746,36837747,36837748,36837749 | tuneS4_s2 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36837731:36837732:36837733); squeue sees 4/4 | - | next: pffit
2026-12-10 19:21 | 36837750,36837751,36837752,36837753 | tuneS5_s2 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36837735:36837736:36837737); squeue sees 4/4 | - | next: pffit
2026-12-10 19:21 | 36837757,36837758,36837759,36837760 | tuneS1_s3 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36837741:36837742:36837743); squeue sees 4/4 | - | next: pffit
2026-12-10 19:22 | 36837793,36837794,36837795,36837798 | tuneS2_s3 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36837746:36837747:36837748); squeue sees 4/4 | - | next: pffit
2026-12-10 19:22 | 36837131 | F4 | pf FAILED: training fine (20 steps, LR 1e-5), checks failed on steps.csv written by two callbacks (hepdiag.StepDiag from F3 config + mdiag.TrackDiag) | c1092 | dropped TrackDiag; F4 resubmitted as v2 pffit
2026-12-10 19:22 | pffit,36837800,36837801,36837802,36837804 | F4 | chain submitted; squeue sees 4/4 | - | next: pf
2026-12-10 19:22 | 36837803,36837805,36837806,36837807 | tuneS3_s3 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36837750:36837751:36837752); squeue sees 4/4 | - | next: pffit
2026-12-10 19:23 | 36837812,36837813,36837814,36837815 | tuneS4_s3 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36837757:36837758:36837759); squeue sees 4/4 | - | next: pffit
2026-12-10 19:23 | 36837816,36837817,36837818,36837819 | tuneS5_s3 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36837793:36837794:36837795); squeue sees 4/4 | - | next: pffit
2026-12-10 19:23 | see chains/ | 12 runs | queued by lanes.sh, all gates PASS (warm login node: 22-35 s each) | - | lanes run in order
2026-12-10 19:25 | 36837800 | F4 | pffit | pf started | node c1092
2026-12-10 19:27 | 36837800 | F4 | pffit | pre-flight PASS -> fit in the same job | node c1092
2026-12-10 19:27 | 36837800 | F4 | pffit | fit started | node c1092
2026-12-10 19:33 | - | Track S | throttle check: 3 lanes; idle 2-GPU RTX6000 nodes = 0 (c1089 ours S3 fit; c1090 agerwin 2 GPU; c1091 chihsiang 1 GPU 9.8 h; c1092 F4 + tianrm; c1093 envtime + tianrm) -> not raised | - | unit tests PASS 0b97a3b (36837391)
2026-12-10 19:34 | 36837391 | tune_unittest | COMPLETED: 8 passed, 1 skipped (26 min job, 4.8 min tests) -> UNITTEST/0b97a3b.ok | c1091 | v2 pffit jobs released (wait for 2-GPU nodes)
2026-12-10 20:29 | 36836619 | tuneN_metric | COMPLETED 1h12m: paper metric a1000 76.5/2.2, M4 90.7/1.9 (eta2.5, eff_DM/fake) | c1019 | written to N_NOTES item 9
2026-12-10 20:33 | 36836396 | tuneS3_s42 | epoch 1 done: ep1 962 s (train 767 + val 195), ep0 3830 s (slow early steps, same as cmpB); start->first step 2m40s | c1089 | fit ETA ~22:10
2026-12-10 20:36 | 36837339 | tune_envtime | TIMEOUT 1h30m: cold Ceph start ~26 min (lightning import 12 min), warm 13 s; pack too slow (0.39 GB in 64 min) | c1093 | DECISION keep ceph env; infra frozen (SPEC.md)
2026-12-10 20:37 | 36837702 | tuneS2_s42 | pffit | pffit started | node c1093
2026-12-10 20:53 | 36837702 | tuneS2_s42 | pffit | pre-flight PASS -> fit in the same job | node c1093
2026-12-10 21:06 | 36837800 | F4 | CANCELLED by T's request after epoch 9 (move off c1092); chain resubmitted pinned -p gpu -w c1091: r1(resume from last.ckpt)=36839833 r2=36839834 eval=36839835; partial envpack tarball deleted | c1092 | r1 PD Resources: c1091 meanwhile taken by tuneS1_s42 (2 GPU), chihsiang moved to c1092 (2x1 GPU, ~11 h)
2026-12-10 21:06 | 36837704,36837702 | tuneS1_s42, tuneS2_s42 | pffit RUNNING | c1091, c1093 | 3 lanes now all running
2026-12-10 21:07 | 36839833-35 | F4 | unpinned (nodelist cleared), nice=100 on all three (T) | - | PD Resources, partition gpu; no RTX6000 GPU free
2026-12-10 21:08 | 36839833-35 | F4 | partition -> gpu,ouhep_gpu, nice 100 kept (T) | - | PD
2026-12-10 21:15 | 36837704 | tuneS1_s42 | pffit | pffit started | node c1091
2026-12-10 21:34 | 36837704 | tuneS1_s42 | pffit | pre-flight PASS -> fit in the same job | node c1091
2026-12-10 22:00 | 36839833 | F4 | resume | resume r1 from /ourdisk/hpc/ouhep/tanay/dont_archive/tune/F4/HF-pix-600MeV-eta4_20261210-T192741/ckpts/last.ckpt | node c1092
2026-12-10 22:02 | 36836396 | tuneS3_s42 | fit | fit done | node c1089
2026-12-10 22:03 | 36836396 | tuneS3_s42 | fit COMPLETED 2h53m, 10 epochs, checks PASS; no drop (val 6.667 -> 3.969 at ep9; cmpB_s42 4.083 at ep9) | c1089 | eval 36836399 PD Resources; lane 3 S1_s2 pffit 36837731 RUNNING c1089
2026-12-10 22:04 | 36837731 | tuneS1_s2 | pffit | pffit started | node c1089
2026-12-10 22:15 | 36837731 | tuneS1_s2 | pffit | pre-flight PASS -> fit in the same job | node c1089
2026-12-10 23:10 | 36836399 | tuneS3_s42 | eval | eval started | node c1092
2026-12-10 23:10 | 36836399 | tuneS3_s42 | eval | eval FAILED (test) | node c1092
2026-12-10 23:31 | 36837702 | tuneS2_s42 | pffit | fit done | node c1093
2026-12-10 23:31 | 36837723 | tuneS5_s42 | pffit | pffit started | node c1093
2026-12-10 23:43 | 36837723 | tuneS5_s42 | pffit | pre-flight PASS -> fit in the same job | node c1093
2026-12-11 00:17 | 36837704 | tuneS1_s42 | pffit | fit done | node c1091
2026-12-11 00:18 | 36837714 | tuneS4_s42 | pffit | pffit started | node c1091
2026-12-11 00:29 | 36837714 | tuneS4_s42 | pffit | pre-flight PASS -> fit in the same job | node c1091
2026-12-11 00:51 | 36837731 | tuneS1_s2 | pffit | fit done | node c1089
2026-12-11 00:52 | 36837708 | tuneS2_s42 | eval | eval started | node c1089
2026-12-11 00:52 | 36837708 | tuneS2_s42 | eval | eval FAILED (test) | node c1089
2026-12-11 00:52 | 36837746 | tuneS4_s2 | pffit | pffit started | node c1089
2026-12-11 01:04 | 36837746 | tuneS4_s2 | pffit | pre-flight PASS -> fit in the same job | node c1089
2026-12-11 01:37 | 36837709 | tuneS1_s42 | eval | eval started | node c1092
2026-12-11 01:38 | 36837709 | tuneS1_s42 | eval | eval FAILED (test) | node c1092
2026-12-11 01:38 | 36837734 | tuneS1_s2 | eval | eval started | node c1092
2026-12-11 01:38 | 36837734 | tuneS1_s2 | eval | eval FAILED (test) | node c1092
2026-12-11 02:21 | 36837723 | tuneS5_s42 | pffit | fit done | node c1093
2026-12-11 02:22 | 36837741 | tuneS3_s2 | pffit | pffit started | node c1093
2026-12-11 02:33 | 36837741 | tuneS3_s2 | pffit | pre-flight PASS -> fit in the same job | node c1093
2026-12-11 03:05 | 36837714 | tuneS4_s42 | pffit | fit done | node c1091
2026-12-11 03:06 | 36837735 | tuneS2_s2 | pffit | pffit started | node c1091
2026-12-11 03:17 | 36837735 | tuneS2_s2 | pffit | pre-flight PASS -> fit in the same job | node c1091
2026-12-11 03:30 | 36837726 | tuneS5_s42 | eval | eval started | node c1092
2026-12-11 03:31 | 36837726 | tuneS5_s42 | eval | eval FAILED (test) | node c1092
2026-12-11 03:31 | 36837717 | tuneS4_s42 | eval | eval started | node c1092
2026-12-11 03:31 | 36837717 | tuneS4_s42 | eval | eval FAILED (test) | node c1092
2026-12-11 03:33 | 36837746 | tuneS4_s2 | pffit | fit done | node c1089
2026-12-11 03:34 | 36837793 | tuneS2_s3 | pffit | pffit started | node c1089
2026-12-11 03:46 | 36837793 | tuneS2_s3 | pffit | pre-flight PASS -> fit in the same job | node c1089
2026-12-11 04:12 | 36837749 | tuneS4_s2 | eval | eval started | node c1092
2026-12-11 04:12 | 36837749 | tuneS4_s2 | eval | eval FAILED (test) | node c1092
2026-12-11 05:24 | 36837741 | tuneS3_s2 | pffit | fit done | node c1093
2026-12-11 05:24 | 36837757 | tuneS1_s3 | pffit | pffit started | node c1093
2026-12-11 05:34 | 36837735 | tuneS2_s2 | pffit | fit done | node c1091
2026-12-11 05:34 | 36837750 | tuneS5_s2 | pffit | pffit started | node c1091
2026-12-11 05:36 | 36837757 | tuneS1_s3 | pffit | pre-flight PASS -> fit in the same job | node c1093
2026-12-11 05:47 | 36837750 | tuneS5_s2 | pffit | pre-flight PASS -> fit in the same job | node c1091
2026-12-11 06:03 | 36837793 | tuneS2_s3 | pffit | fit done | node c1089
2026-12-11 06:03 | 36837816 | tuneS5_s3 | pffit | pffit started | node c1089
2026-12-11 06:15 | 36837816 | tuneS5_s3 | pffit | pre-flight PASS -> fit in the same job | node c1089
2026-12-11 06:15 | 36837744 | tuneS3_s2 | eval | eval started | node c1092
2026-12-11 06:16 | 36837744 | tuneS3_s2 | eval | eval FAILED (test) | node c1092
2026-12-11 06:16 | 36837738 | tuneS2_s2 | eval | eval started | node c1092
2026-12-11 06:16 | 36837738 | tuneS2_s2 | eval | eval FAILED (test) | node c1092
2026-12-11 06:16 | 36837798 | tuneS2_s3 | eval | eval started | node c1092
2026-12-11 06:17 | 36837798 | tuneS2_s3 | eval | eval FAILED (test) | node c1092
2026-12-11 08:00 | 36837757 | tuneS1_s3 | pffit | fit done | node c1093
2026-12-11 08:01 | 36837812 | tuneS4_s3 | pffit | pffit started | node c1093
2026-12-11 08:12 | 36837812 | tuneS4_s3 | pffit | pre-flight PASS -> fit in the same job | node c1093
2026-12-11 08:19 | 36837750 | tuneS5_s2 | pffit | fit done | node c1091
2026-12-11 08:20 | 36837803 | tuneS3_s3 | pffit | pffit started | node c1091
2026-12-11 08:29 | 36837760 | tuneS1_s3 | eval | eval started | node c1092
2026-12-11 08:30 | 36837760 | tuneS1_s3 | eval | eval FAILED (test) | node c1092
2026-12-11 08:30 | 36837753 | tuneS5_s2 | eval | eval started | node c1092
2026-12-11 08:30 | 36837753 | tuneS5_s2 | eval | eval FAILED (test) | node c1092
2026-12-11 08:32 | 36837803 | tuneS3_s3 | pffit | pre-flight PASS -> fit in the same job | node c1091
2026-12-11 08:55 | 36837816 | tuneS5_s3 | pffit | fit done | node c1089
2026-12-11 08:56 | 36837819 | tuneS5_s3 | eval | eval started | node c1089
2026-12-11 08:56 | 36837819 | tuneS5_s3 | eval | eval FAILED (test) | node c1089
2026-12-11 10:39 | 36837812 | tuneS4_s3 | pffit | fit done | node c1093
2026-12-11 10:55 | 36837815 | tuneS4_s3 | eval | eval started | node c1089
2026-12-11 10:59 | 36837815 | tuneS4_s3 | eval | eval FAILED (test) | node c1089
2026-12-11 11:20 | 36837803 | tuneS3_s3 | pffit | fit done | node c1091
2026-12-11 11:36 | 36837807 | tuneS3_s3 | eval | eval started | node c1089
2026-12-11 11:39 | 36837807 | tuneS3_s3 | eval | eval FAILED (test) | node c1089
2026-12-11 12:44 | all | Track S | all 15 fits COMPLETED, 0 hangs, 0 resumes; all 15 evals FAILED in 30 s (HEPDIAG_OUT unset in eval mode -> mdiag.TrackDiag fails to build); F4 r1 at epoch 75/80 on c1092 | - | needs eval fix + resubmit
2026-12-11 12:55 | 36855179,36855180,36855181,36855182,36855183,36855184,36855185,36855186,36855187,36855188,36855189,36855190,36855191,36855192,36855193 | 15 evals | resubmitted after HEPDIAG_OUT fix (S3_s42 first, rest afterok) | - | then run_json + S_SUMMARY
2026-12-11 13:03 | 36855179 | tuneS3_s42 | eval | eval started | node c1089
2026-12-11 13:05 | 36855370,36855371,36855372,36855373 | tuneS6_s42 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after none); squeue sees 4/4 | - | next: pffit
2026-12-11 13:05 | 36855377,36855378,36855379,36855380 | tuneS6_s2 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after none); squeue sees 4/4 | - | next: pffit
2026-12-11 13:06 | 36855383,36855384,36855385,36855386 | tuneS6_s3 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after none); squeue sees 4/4 | - | next: pffit
2026-12-11 13:23 | 36855179 | tuneS3_s42 | eval | eval done: eff_dm=0.6644 | node c1089
2026-12-11 13:25 | 36855179 | tuneS3_s42 eval | COMPLETED 28 min, PASS: eff_dm 0.664 (ep10, 354 val) | c1089 | other 14 evals released
2026-12-11 13:26 | 36855180 | tuneS1_s42 | eval | eval started | node c1089
2026-12-11 13:41 | 36855180 | tuneS1_s42 | eval | eval done: eff_dm=0.7133 | node c1089
2026-12-11 13:41 | 36855181 | tuneS1_s2 | eval | eval started | node c1093
2026-12-11 13:55 | 36855182 | tuneS1_s3 | eval | eval started | node c1089
2026-12-11 14:00 | 36855181 | tuneS1_s2 | eval | eval done: eff_dm=0.7211 | node c1093
2026-12-11 14:12 | 36855182 | tuneS1_s3 | eval | eval done: eff_dm=0.8614 | node c1089
2026-12-11 14:13 | 36855183 | tuneS2_s42 | eval | eval started | node c1093
2026-12-11 14:14 | 36855184 | tuneS2_s2 | eval | eval started | node c1089
2026-12-11 14:29 | 36855184 | tuneS2_s2 | eval | eval done: eff_dm=0.8585 | node c1089
2026-12-11 14:29 | 36855185 | tuneS2_s3 | eval | eval started | node c1089
2026-12-11 14:31 | 36855183 | tuneS2_s42 | eval | eval done: eff_dm=0.7521 | node c1093
2026-12-11 14:44 | 36855185 | tuneS2_s3 | eval | eval done: eff_dm=0.8522 | node c1089
2026-12-11 14:46 | 36855186 | tuneS3_s2 | eval | eval started | node c1093
2026-12-11 14:48 | 36839833 | F4 | resume | resume r1 done | node c1092
2026-12-11 14:48 | 36839833 | F4 | resume | resume PASS | node c1092
2026-12-11 14:48 | 36839833 | F4 | r1 COMPLETED 17h13m: epochs 10-79 done, restore check PASS (step 14161, LR 0 mismatches), FIT_DONE | c1092 | r2 skips; eval 36839835 next (HEPDIAG_OUT fix in)
2026-12-11 14:49 | 36855187 | tuneS3_s3 | eval | eval started | node c1089
2026-12-11 14:49 | 36855188 | tuneS4_s42 | eval | eval started | node c1092
2026-12-11 15:03 | 36855186 | tuneS3_s2 | eval | eval done: eff_dm=0.6840 | node c1093
2026-12-11 15:04 | 36855187 | tuneS3_s3 | eval | eval done: eff_dm=0.6731 | node c1089
2026-12-11 15:05 | 36855188 | tuneS4_s42 | eval | eval done: eff_dm=0.7310 | node c1092
2026-12-11 15:09 | 36855189 | tuneS4_s2 | eval | eval started | node c1089
2026-12-11 15:09 | 36855190 | tuneS4_s3 | eval | eval started | node c1092
2026-12-11 15:15 | 36855191 | tuneS5_s42 | eval | eval started | node c1093
2026-12-11 15:18 | 36855192 | tuneS5_s2 | eval | eval started | node c1093
2026-12-11 15:24 | 36855190 | tuneS4_s3 | eval | eval done: eff_dm=0.8649 | node c1092
2026-12-11 15:24 | 36855189 | tuneS4_s2 | eval | eval done: eff_dm=0.7343 | node c1089
2026-12-11 15:28 | 36855193 | tuneS5_s3 | eval | eval started | node c1089
2026-12-11 15:34 | 36855191 | tuneS5_s42 | eval | eval done: eff_dm=0.6579 | node c1093
2026-12-11 15:34 | 36855192 | tuneS5_s2 | eval | eval done: eff_dm=0.6727 | node c1093
2026-12-11 15:35 | 36855370 | tuneS6_s42 | pffit | pffit started | node c1093
2026-12-11 15:42 | 36839835 | F4 | eval | eval started (/ourdisk/hpc/ouhep/tanay/dont_archive/tune/F4/HF-pix-600MeV-eta4_20261210-T220503/ckpts/epoch=045-val_loss=0.17907.ckpt) | node c1092
2026-12-11 15:42 | 36855193 | tuneS5_s3 | eval | eval done: eff_dm=0.7579 | node c1089
2026-12-11 15:45 | 36855180-93 | 14 evals | all COMPLETED (15-27 min); results/*.json 15/15; S_SUMMARY.md built (S6 pending) | - | wait S6 + F4 eval
2026-12-11 15:47 | 36855370 | tuneS6_s42 | pffit | pre-flight PASS -> fit in the same job | node c1093
2026-12-11 16:31 | 36839835 | F4 | eval | eval done: thr 0.07 retention 0.9903 hits/ev 23518 | node c1092
2026-12-11 16:31 | 36839835 | F4 | eval | eval PASS | node c1092
2026-12-11 16:33 | 36839835 | F4 eval | COMPLETED 54 min: best ep45, thr 0.07 -> retention 0.9903, 23.5k hits/event (paper 20.3k) | c1092 | N_NOTES item 10
2026-12-11 17:25 | 36855377 | tuneS6_s2 | pffit | pffit started | node c1089
2026-12-11 17:37 | 36855370 | tuneS6_s42 | pffit | fit FAILED rc=124 (resume slots next) | node c1093
2026-12-11 17:40 | 36855377 | tuneS6_s2 | pffit | pre-flight PASS -> fit in the same job | node c1089
2026-12-11 17:56 | 36855383 | tuneS6_s3 | pffit | pffit started | node c1093
2026-12-11 18:10 |  36863342 36863343 36863344 36863345 | data prep train_2..5 | CPU chain submitted (one zip at a time, afterok) | - | T: no training on new data
2026-12-11 18:10 | 36863357 | split extension | submitted afterok prep5 (originals unchanged; writes *_ext.txt + split_ext_checks) | - | -
2026-12-11 18:11 | 36855383 | tuneS6_s3 | pffit | pre-flight PASS -> fit in the same job | node c1093
2026-12-11 18:47 | 36855371 | tuneS6_s42 | resume | resume r1 started from /ourdisk/hpc/ouhep/tanay/dont_archive/tune/tuneS6_s42/tuneS6_s42_20261211-T154753/ckpts/last.ckpt | node c1091
2026-12-11 19:12 | 36863342 | prep train_2 | FAILED verify: reproduced train_1 hits differ only in charge_sum/charge_frac at <=5e-16 rel (float summation order); check now rtol 1e-12; outputs cleaned | c889 | chain resubmitted 36864459,36864460,36864461,36864462,36864463
2026-12-11 20:05 | 36855371 | tuneS6_s42 | resume | resume r1 FAILED rc=124 | node c1091
2026-12-11 20:06 | 36855377 | tuneS6_s2 | pffit | fit done | node c1089
2026-12-11 20:06 | 36855372 | tuneS6_s42 | resume | resume r2 started from /ourdisk/hpc/ouhep/tanay/dont_archive/tune/tuneS6_s42/tuneS6_s42_20261211-T185131/ckpts/last.ckpt | node c1089
2026-12-11 20:44 | 36855383 | tuneS6_s3 | pffit | fit done | node c1093
2026-12-11 20:47 | 36855380 | tuneS6_s2 | eval | eval started | node c1093
2026-12-11 20:47 | 36855386 | tuneS6_s3 | eval | eval started | node c1093
2026-12-11 21:03 | 36855380 | tuneS6_s2 | eval | eval done: eff_dm=0.8846 | node c1093
2026-12-11 21:03 | 36855386 | tuneS6_s3 | eval | eval done: eff_dm=0.8893 | node c1093
2026-12-11 21:39 | 36855372 | tuneS6_s42 | resume | resume r2 done, fit complete | node c1089
2026-12-11 21:40 | 36855373 | tuneS6_s42 | eval | eval started | node c1089
2026-12-11 21:55 | 36855373 | tuneS6_s42 | eval | eval done: eff_dm=0.7299 | node c1089
2026-12-11 21:56 | 36855370-86 | S6 x3 | all done. s42: 2 watchdog kills during slow validation (ep1 val c1093, ep3 val c1091; different nodes, no exclude), r2 finished; val loss spikes to 2.4e2..6.9e8 at ep2,4-6 then 4.05; s2 val spikes ep2 8.7, ep7 8.5; s3 clean. evals done | - | PHASE1_REPORT
2026-12-11 21:57 | - | phase 1 | PHASE1_REPORT.md written; committed 92a7f14 on mamba-tune (push failed: no PAT) | - | data prep chain still running; then wait for T
2026-12-11 23:19 | 36864459-63 | data prep | T phase 2-A: partitions normal,32gb_20core, 1 h, 16 cpu / 16 GB (prep.py peak RSS 0.28 GB/process x16); prep3/4/5 parallel afterok prep2; splitext afterok 3,4,5 | - | est start prep2 per squeue
2026-12-11 23:22 | 36869362 | tune_unittest | submitted for commit 885f997 (round 2 code) | - | T1/T2 pffit afterok
2026-12-11 23:29 | - | tuneT1_s42 | config saved: configs/tuneT1_s42.yaml sha256 eee2a0a1db2e9051605175ff602539dcaf7e51cb3fb9a1bb11c7b5c286ca4ef9; configs/tuneT1_s42_eval.yaml sha256 a1035f7ae042e63ec3e7ab4392d4b6ef8465d2ba62e63bfe9f0ec8dfc0e912c5 | login | gate PASS
2026-12-11 23:29 | 36869962,36869963,36869964,36869965 | tuneT1_s42 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after none); squeue sees 4/4 | - | next: pffit
2026-12-11 23:29 | - | pix06_pf | config saved: configs/pix06_pf.yaml sha256 a07c590164bc67c407faed9e552f1f5a01d9b06129051825d9e8f1c906a421a1 | login | pre-flight next
2026-12-11 23:29 | 36869967 | pix06_pf | submitted (1 GPU, 20 steps; memory + s/step at Pix0.6) | - | -
2026-12-11 23:29 | - | tuneT2_s42 | config saved: configs/tuneT2_s42.yaml sha256 08e70e9526b81b8fce2ae5214780918755879648bb91be6df66ed080121baeef; configs/tuneT2_s42_eval.yaml sha256 91e02f06bad139413e9f0de2f9d5fdcba9703a33853e946a7e3cb707c9c5fcc1 | login | gate PASS
2026-12-11 23:29 | 36869969,36869970,36869971,36869972 | tuneT2_s42 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after none); squeue sees 4/4 | - | next: pffit
2026-12-11 23:30 | - | tuneT1_s2 | config saved: configs/tuneT1_s2.yaml sha256 8c7e5ff07948437a39b4e19516b392c2277613ac9544c4676c1846db2fa538fd; configs/tuneT1_s2_eval.yaml sha256 d050b20c1bcb7f65fdb9c6e0d94051f886b414622c1fec2340a460fb5f74631f | login | gate PASS
2026-12-11 23:30 | 36869973,36869974,36869975,36869976 | tuneT1_s2 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after none); squeue sees 4/4 | - | next: pffit
2026-12-11 23:31 | - | tuneT2_s2 | config saved: configs/tuneT2_s2.yaml sha256 dcc8d03e75dd0f7053ba70c1a4476206358dac1b7af4332ec6b6ac928f199ced; configs/tuneT2_s2_eval.yaml sha256 fe9ec3cc77b5227b96d6fed40a701f117d4a52e7edd9309acb85a229a5dbecb0 | login | gate PASS
2026-12-11 23:31 | 36869978,36869979,36869980,36869981 | tuneT2_s2 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36869962:36869963:36869964); squeue sees 4/4 | - | next: pffit
2026-12-11 23:32 | - | tuneT1_s3 | config saved: configs/tuneT1_s3.yaml sha256 3c438f0e7defac71b7dbc461db78a2b54fea8838704dda77b24a6cc04b72549f; configs/tuneT1_s3_eval.yaml sha256 f7612b209d3951d5e4b853d19fdbd35c27bfb8d742b74bca22216d350095865d | login | gate PASS
2026-12-11 23:32 | 36869982,36869983,36869984,36869985 | tuneT1_s3 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36869969:36869970:36869971); squeue sees 4/4 | - | next: pffit
2026-12-11 23:32 | - | tuneT2_s3 | config saved: configs/tuneT2_s3.yaml sha256 2b3bd0ac68b7cc411d3655e3550b3fe261ae698da7167421c64daee4ad8459a5; configs/tuneT2_s3_eval.yaml sha256 a8c075047fc46d675dd8af72b82ffef28bfa6a73d29a02d28e8d434b139cc085 | login | gate PASS
2026-12-11 23:32 | 36869988,36869989,36869990,36869991 | tuneT2_s3 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after 36869973:36869974:36869975); squeue sees 4/4 | - | next: pffit
2026-12-11 23:32 | 36869962..91 | round 2 (T1,T2 x 42/2/3) | all 6 chains submitted, gates PASS, 6 configs saved (sha in STATUS) | - | 3 lanes
2026-12-12 00:02 | - | hwpf_a100_2g | config saved: configs/hwpf_a100_2g.yaml sha256 b3e98ebe92fded4688b78c708a198b72ea0cdbda710ea77b7d287b36a1b3b6b3 (pf, 2 GPU) | login | -
2026-12-12 00:03 | - | hwpf_h100_2g | config saved: configs/hwpf_h100_2g.yaml sha256 4f7a6baf85258be086774339d0d566303af433e7cbd8b6acc8d4e089cbde2889 (pf, 2 GPU) | login | -
2026-12-12 00:03 | - | hwpf_l40s_2g | config saved: configs/hwpf_l40s_2g.yaml sha256 53350534eadb4578ae0e47d7e3e79dcfb897df72ada6b4b89b66b67add982712 (pf, 2 GPU) | login | -
2026-12-12 00:03 | - | hwpf_ada_2g | config saved: configs/hwpf_ada_2g.yaml sha256 db9999cbdd1c57cea88e03b44a7f4c4e547f805b062603b3ec744d49d9fc0717 (pf, 2 GPU) | login | -
2026-12-12 00:04 | - | hwpf_rtx_prof | config saved: configs/hwpf_rtx_prof.yaml sha256 55c9ab16a46d80badb63db1fc20493f7db916158415d334f84f9e32c1196dc78 (prof, 2 GPU) | login | -
2026-12-12 00:04 | - | hwpf_rtx_adapt | config saved: configs/hwpf_rtx_adapt.yaml sha256 596a767edeef2e0923d157e0f9c74394847f0a04311eb6410977f21991b4213b (pf_adaptive, 2 GPU) | login | -
2026-12-12 00:04 | - | hwpf_rtx_lap | config saved: configs/hwpf_rtx_lap.yaml sha256 dd0f040bec21d921fe5858047caaa5b2bda814bd512864d91f9c57db440d42d2 (pf_lap, 2 GPU) | login | -
2026-12-12 00:04 | - | hwpf_rtx_par | config saved: configs/hwpf_rtx_par.yaml sha256 4e7eab3e9b116ca1e419ccd123f8d8c7585d077881acaccfafbd09cced45d740 (pf_parallel, 2 GPU) | login | -
2026-12-12 00:05 | 36869967 | pix06_pf | PASS 35 min, c1089: 22.7k hits/event (F4@0.07), peak 12.8 GB, loss 991 -> 147 finite, but 61 s/step (1 GPU, 4000 queries) | c1089 | -> SPEEDUP item 4
2026-12-12 00:34 | 36869969,36869973,36869962,36869990,36869989,36869988,36869984,36869983,36869982,36869980,36869979,36869978,36869975,36869974,36869971,36869970,36869964,36869963,36869991,36869985,36869981,36869976,36869972,36869965 | round 2 T1/T2 | HELD (scontrol hold, T: before round 2, SPEEDUP first) | - | release after T reads SPEEDUP.md
2026-12-12 00:40 | - | pixpf_serial | config saved: configs/pixpf_serial.yaml sha256 83d235ddc6e5ff22a133dd95ccd941b1dfe634235305a6be77757a75eb24bf46 | login | -
2026-12-12 00:41 | - | pixpf_paper | config saved: configs/pixpf_paper.yaml sha256 8135caf907f14bd6fb9f5ec66bab4c6b22eeb1957d35ece955cce0159ce506ad | login | -
2026-12-12 00:41 | - | pixpf_lap | config saved: configs/pixpf_lap.yaml sha256 fcb07927946f213486bef0dca7e7e3157c2b2ae7d3ac7860aa90a038aa871d12 | login | -
2026-12-12 00:41 | - | pixpf_thread | config saved: configs/pixpf_thread.yaml sha256 3b6b9bc6de7fbb419df0c6d7211d5e9de074ff2a5d17a98423b36d60d497ea42 | login | -
2026-12-12 00:42 | 36864459-63 | data prep + split ext | ALL DONE: train_2..5 17-20 min each (unzip ~7 min, gzip ~7, prep 3-4), VERIFY PASS (train_1 reproduction max rel 7e-15), 78 GB parquet in data_ext, CSV deleted; split 7080/885/885, originals unchanged; max reco/event 3981 | - | -
2026-12-12 01:00 | all pending | partition | T rule: ouhep_gpu avoided; 32 pending/held jobs -> partition=gpu; tune_job.sbatch default gpu | - | -
2026-12-12 01:01 | 36870902 | speed_l40s_2g | FAILED in 1 s: srun wrapper ignores cwd (relative run_tracking.py); fixed (absolute path), resubmitted 36871472 | c1034 | -
2026-12-12 01:01 | 36871286-89 | speed_pix_* | moved to L40S x1 (sooner_gpu_test,gpu_l40s_quad,gpu): RTX6000 in gpu only c1091-93, queue to 13:25; all 4 variants on the same GPU type | - | -
2026-12-12 01:15 | T1 x3 chains (12 jobs) | T1 | CANCELLED (T: T1 dropped from round 2); T2 x3 stay held | - | -
2026-12-12 01:15 | 36870900 | speed_a100_2g | CANCELLED (T): A100 nodes unavailable: c860 in reservation milatmp (to 2026-12-16), c859 stuck IDLE+COMPLETING+PLANNED since 00:00, c849-851/c928 all GPUs in use; scheduler ReqNodeNotAvail | - | A100 noted unavailable in SPEEDUP.md
2026-12-12 01:23 | 36871286-89 | speed_pix_* | FAILED: my scontrol TresPerNode update dropped the GPU request; jobs got no GPU, landed on H100 node c1036 and OOMed on a GPU used by another user (~1 min each). Lesson: never change gres with scontrol; resubmitted with --gres=gpu:L40S:1 | c1036 | -
2026-12-12 01:37 | 36872126 | tune_unittest | submitted for commit cc5a988 (AdamW wd groups; + test_wrapper_param_groups, 2 passed on login) | - | round-2 s42 pffit afterok
2026-12-12 01:39 | - | tuneT6_s42 | config saved: configs/tuneT6_s42.yaml sha256 b3b48f9132c7cea485c07fa5cc906d3e0eb9a7863dec5e319851373935eb2732; configs/tuneT6_s42_eval.yaml sha256 8c691082e2973f77850aba97e2e95405a3a8623175636a7fad15778e8819f5f6 | login | gate PASS
2026-12-12 01:39 | - | tuneA2_s42 | config saved: configs/tuneA2_s42.yaml sha256 b4854f89f7461815c796149b86418c12bfba28b6d9dd908220feb64887742ae6; configs/tuneA2_s42_eval.yaml sha256 2494029b6ff30f3d4fafe16e96104abfb378e40213f0d67bddb8923a09f858a1 | login | gate PASS
2026-12-12 01:39 | - | tuneA3_s42 | config saved: configs/tuneA3_s42.yaml sha256 7c7a1119d32352f43874fc4c403cdea6553cd6b0ef866d8f52d152ef48f0dffe; configs/tuneA3_s42_eval.yaml sha256 84c763df8d7a35bb6fdbc4b877ef89dbb72a8fb7cf7222feb0e69b63220abf59 | login | gate PASS
2026-12-12 01:39 | - | tuneA1_s42 | config saved: configs/tuneA1_s42.yaml sha256 0e31720b87b0a028102ee5f7e48d9a0f594a06e42dfda2f9a97ca3913c2e99c0; configs/tuneA1_s42_eval.yaml sha256 1024d68a332a9dbe8fe4e2d5d46b1f28ec9183024c1ac5556685e59b7791a16e | login | gate PASS
2026-12-12 01:39 | - | tuneT2_s42 | config saved: configs/tuneT2_s42.yaml sha256 08e70e9526b81b8fce2ae5214780918755879648bb91be6df66ed080121baeef; configs/tuneT2_s42_eval.yaml sha256 91e02f06bad139413e9f0de2f9d5fdcba9703a33853e946a7e3cb707c9c5fcc1 | login | gate PASS
2026-12-12 01:39 | 36872133,36872137,36872141,36872145 | tuneA2_s42 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after none); squeue sees 4/4 | - | next: pffit
2026-12-12 01:39 | 36872135,36872138,36872143,36872146 | tuneT6_s42 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after none); squeue sees 4/4 | - | next: pffit
2026-12-12 01:39 | 36872132,36872136,36872140,36872144 | tuneA1_s42 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after none); squeue sees 4/4 | - | next: pffit
2026-12-12 01:39 | 36872134,36872139,36872142,36872147 | tuneA3_s42 | chain v2 submitted (gate PASS on login node; pffit, r1, r2, eval; after none); squeue sees 4/4 | - | next: pffit
2026-12-12 03:06 | 36872132 | tuneA1_s42 | pffit | pffit started | node c1093
2026-12-12 03:10 | 36872133 | tuneA2_s42 | pffit | pffit started | node c1092
2026-12-12 03:11 | 36872126 | tune_unittest | COMPLETED -> UNITTEST/cc5a988.ok | - | -
2026-12-12 03:11 | 36869969-72 | tuneT2_s42 | re-gated for tree cc5a988 (GATE+LR PASS, config unchanged), RELEASED; T2 s2/s3 stay held | - | -
2026-12-12 03:11 | 36872132-47 | tuneA1/A2/A3/T6_s42 | chains submitted (gates PASS); A1/A2 pffit running c1093/c1092 | - | s2/s3 wait for epoch-4 check + SPEEDUP.md
2026-12-12 03:11 | 36870901,03-07,36871472 | speed | 2-GPU pf, step-20 loss vs RTX6000 1091.23 (s/step median): H100 1092.24 (19.9), Ada 1092.43 (18.5), L40S 1092.26 (27.7); RTX matcher variants: adaptive 1094.10 (3.7), lap 1092.05 (3.6), parallel 1092.87 (6.0); RTX 300-step prof: matcher 5.57 of 7.13 s/step (78%), steps 1-50 15.8 of 21.1 s | - | SPEEDUP.md pending pix_* results
2026-12-12 03:17 | 36872132 | tuneA1_s42 | pffit | pre-flight PASS -> fit in the same job | node c1093
2026-12-12 03:18 | 36872133 | tuneA2_s42 | pffit | pre-flight PASS -> fit in the same job | node c1092
2026-12-12 04:14 | 36871769-72 | speed_pix_* | DONE (training exit 0; summary step crashed on NaN data at step 1, summarised by hand): Pix0.6 1xL40S s/step serial 85.3 (matcher 99%), paper (adaptive->lap1015, spawn x3) 4.15, lap serial 5.77, lap thread 7.02; step-20 loss 147.5 all; queries 4000/4000 every step; torch peak 10.7 GB | - | SPEEDUP.md written
