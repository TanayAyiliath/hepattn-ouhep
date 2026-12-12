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
