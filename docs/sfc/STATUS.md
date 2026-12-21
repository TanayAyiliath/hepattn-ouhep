# sfc STATUS (time CT | CMP_CC | job | run | event | node / GPU)
2026-12-12 11:40 | cc-sfc | - | setup | worktree ~/hepattn-sfc on sfc-gpu (from cmp-v1); sfc-ordering 64af92f/b1b720f/721c69a ported, MambaEncoder multi-order added | -
2026-12-12 11:49 | cc-sfc | 36884114 | locality_354 | CPU chain@w job submitted (normal) | -
2026-12-12 11:50 | cc-sfc | 36884115 | unittest | FAILED after 47 s on c1034 (exit 13 at the GPU-name probe in sfc_job.sbatch, before any test); probe made robust | c1034
2026-12-12 11:53 | cc-sfc | 36884304 | unittest | resubmitted | -
2026-12-12 12:00 | cc-sfc | - | sfcE0_s42 | config saved: configs/sfcE0_s42.yaml sha256 b56908ca2a9af0eaaa988ce966462c48e2001ed03e9d154b20388f9d0655dee6; configs/sfcE0_s42_eval.yaml sha256 aec97f74abe955508587be871dfecd1549cc99bb10ddfcd65670d223ec188808 | login | gate + LR PASS (gate run 11:55)
2026-12-12 12:02 | cc-sfc | - | sfcE2_s42 | config saved: configs/sfcE2_s42.yaml sha256 6c29d685d4341a9b652581ffc36a802b43a779b9f10f2b440db397141d599b15; configs/sfcE2_s42_eval.yaml sha256 b319626009b2ea35f0e3284713d218c4542b0b33335e099bf22cdf5797b6f90f | login | gate + LR PASS
2026-12-12 12:09 | cc-sfc | 36884304 | unittest | FAILED: test_sfc 13/14 (flash multi-order vs single-order with window_wrap: differs at the seam by design -> tests split by wrap, commit 3480bed); full suite: collection error tide/test_roi_charge.py (numba missing in env) -> ignored | c1034 NVIDIA L40S
2026-12-12 12:09 | cc-sfc | 36884734 | unittest | resubmitted | -
2026-12-12 12:10 | cc-sfc | - | sfcE0_s42 | config saved: configs/sfcE0_s42.yaml sha256 b56908ca2a9af0eaaa988ce966462c48e2001ed03e9d154b20388f9d0655dee6; configs/sfcE0_s42_eval.yaml sha256 aec97f74abe955508587be871dfecd1549cc99bb10ddfcd65670d223ec188808 | login | gate + LR PASS
2026-12-12 12:11 | cc-sfc | - | sfcE2_s42 | config saved: configs/sfcE2_s42.yaml sha256 6c29d685d4341a9b652581ffc36a802b43a779b9f10f2b440db397141d599b15; configs/sfcE2_s42_eval.yaml sha256 b319626009b2ea35f0e3284713d218c4542b0b33335e099bf22cdf5797b6f90f | login | gate + LR PASS
2026-12-12 12:11 | cc-sfc | 36884114 | locality_354 | COMPLETED 4.6 min: chain@w reproduces the CPU study within 0.01 (phi@64 +0.012) -> results/locality_354.md | c1022
2026-12-12 12:11 | cc-sfc | - | sfcE1_s42 | config saved: configs/sfcE1_s42.yaml sha256 f4fe72671601b8ec38375f8741d4960d9bf4b9fd4e563b5a0233cc9c7a0d90ba; configs/sfcE1_s42_eval.yaml sha256 5cc822f2ff227fb433499d608e38176917b55b47e7b57f9c8c198e5b172661f8 | login | gate + LR PASS
2026-12-12 12:12 | cc-sfc | - | sfcM0_s42 | config saved: configs/sfcM0_s42.yaml sha256 d68160e8c1048d66f15ac06183fefe3db0fc3bd8a8ee714860cb0e8d39a3c33c; configs/sfcM0_s42_eval.yaml sha256 aae2fe12c30b11abaeeb879bcaad06e7583e1fe5097534a11805a58081a2f81c | login | gate + LR PASS
2026-12-12 12:13 | cc-sfc | - | sfcM1_s42 | config saved: configs/sfcM1_s42.yaml sha256 ce403456946e2b33d87846badc0f82903c1e2a9295167ae339cc5ea22c63523a; configs/sfcM1_s42_eval.yaml sha256 a1f899e0e39e20318d2d60e51bb037ccdea77d7e00b5d8ceb59f54099a9312af | login | gate + LR PASS
2026-12-12 12:14 | cc-sfc | - | sfcE3_s42 | config saved: configs/sfcE3_s42.yaml sha256 f17c73de8bad9805199fc74b3ec94405411b6877c29a7732c3b6a7eca82b2329; configs/sfcE3_s42_eval.yaml sha256 9ffb8f5b9e2938b461f24afa773a775b1fbbfd9fa491698556fbf89ad8ca3948 | login | gate + LR PASS
2026-12-12 12:15 | cc-sfc | - | sfcE4_s42 | config saved: configs/sfcE4_s42.yaml sha256 f7f0e32c177dc013d9e1351dee4ab8c3dca190e2dbf0fb887a9cf30101a2c356; configs/sfcE4_s42_eval.yaml sha256 ff82f5809724ac9d68dc1b96bde12f2de4708b614653503d31aef598e37ca453 | login | gate + LR PASS
2026-12-12 12:15 | cc-sfc | - | sfcE0_s2 | config saved: configs/sfcE0_s2.yaml sha256 37a045dce2e60b57e3c59dfd72c17f576699553f81b4096abbdc816cef689449; configs/sfcE0_s2_eval.yaml sha256 0bac0d49c8d3ea2a144684074c557dce877e238b4fe05fc09e2d2ba94062d158 | login | gate + LR PASS
2026-12-12 12:16 | cc-sfc | - | sfcE2_s2 | config saved: configs/sfcE2_s2.yaml sha256 63a7dd6630fbaf7247deb03e50ee7d5e0f977981e88e51d4617d8d604485e787; configs/sfcE2_s2_eval.yaml sha256 daf4607d5435f9b433d30a243080de3cbc0cfa033343779f55f54cd3df84efdc | login | gate + LR PASS
2026-12-12 12:17 | cc-sfc | - | sfcE1_s2 | config saved: configs/sfcE1_s2.yaml sha256 5fec19f1a856cc0b657a109bc2944fa046dec2e2e86784ab4a4d8ddea0683622; configs/sfcE1_s2_eval.yaml sha256 8276c251f4cf4fb9365476b6b620c861589d52d11a53eaea1e9a10020049c4cc | login | gate + LR PASS
2026-12-12 12:18 | cc-sfc | - | sfcM0_s2 | config saved: configs/sfcM0_s2.yaml sha256 3b3501ba95d748ea2040f8ba39e208235ab1d0b5e50de73b67c5781eccf0d468; configs/sfcM0_s2_eval.yaml sha256 b930499ce9497b066eb5ba4bda65273bed54a44ca593b54e955809cd7cb8a5d4 | login | gate + LR PASS
2026-12-12 12:19 | cc-sfc | - | sfcM1_s2 | config saved: configs/sfcM1_s2.yaml sha256 218ce9b04a84e2a186b0c67529b50c591382cce78b2d6775bff65326f4386130; configs/sfcM1_s2_eval.yaml sha256 239427728fe732d468f4d72329d501ec6c661faefad94a09ed1336e1da50e44a | login | gate + LR PASS
2026-12-12 12:20 | cc-sfc | - | sfcE3_s2 | config saved: configs/sfcE3_s2.yaml sha256 7e8d145c936ad97c0b27206508eb1ff2b27631fae614492af7b3fe40a677eef0; configs/sfcE3_s2_eval.yaml sha256 ae3afd621a969917fba87475b8b40e9f0d94ccc23d35f075a67ca1f00c7be35a | login | gate + LR PASS
2026-12-12 12:20 | cc-sfc | - | sfcE4_s2 | config saved: configs/sfcE4_s2.yaml sha256 2ba2b240dc032bb7dda9bd67f68e9967eea3863f53bb078970a9a46484fe54e5; configs/sfcE4_s2_eval.yaml sha256 baecb810b598a6bdcb408e1acbaed4b3cee2c390e14bc4bd8507e73216fbe227 | login | gate + LR PASS
2026-12-12 12:26 | cc-sfc | 36884734 | unittest | FAILED: test_sfc 15/15 PASS; full suite segfault (rc 139) after ~37% + early F/E -> per-file rerun vs pristine cmp-v1 worktree ~/hepattn-sfc-base | c1044 NVIDIA L40S
2026-12-12 12:26 | cc-sfc | 36885196 | unittest2 | submitted (per-file, sfc-gpu vs cmp-v1, same GPU) | -
2026-12-12 13:02 | cc-sfc | 36885196 | unittest2 | PASS (no new failures vs cmp-v1; pre-existing at cmp-v1 too: trackml_data/kinematics need data/trackml/prepped, test_solvers lap1015 segfault) -> UNITTEST/3480bed.ok | c1044 NVIDIA L40S
2026-12-12 13:02 | cc-sfc | 36886118,36886119,36886120,36886121 | sfcE0_s42 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after none); squeue sees 4/4 | next: pffit
2026-12-12 13:02 | cc-sfc | 36886123,36886124,36886125,36886126 | sfcE2_s42 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after none); squeue sees 4/4 | next: pffit
2026-12-12 13:13 | cc-sfc | 36886118 | sfcE0_s42 | pffit: pffit started | node c1034 gpu NVIDIA L40S
2026-12-12 13:13 | cc-sfc | 36886123 | sfcE2_s42 | pffit: pffit started | node c1034 gpu NVIDIA L40S
2026-12-12 13:30 | cc-sfc | 36886118 | sfcE0_s42 | pffit: pre-flight PASS -> fit in the same job | node c1034 gpu NVIDIA L40S
2026-12-12 13:30 | cc-sfc | 36886123 | sfcE2_s42 | pffit: pre-flight PASS -> fit in the same job | node c1034 gpu NVIDIA L40S
2026-12-12 13:31 | cc-sfc | 36886571,36886572,36886573,36886574 | sfcE1_s42 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after 36886121); squeue sees 4/4 | next: pffit
2026-12-12 13:31 | cc-sfc | 36886575,36886576,36886577,36886578 | sfcM1_s42 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after 36886574); squeue sees 4/4 | next: pffit
2026-12-12 13:31 | cc-sfc | 36886581,36886582,36886583,36886584 | sfcE4_s42 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after 36886578); squeue sees 4/4 | next: pffit
2026-12-12 13:31 | cc-sfc | 36886585,36886586,36886587,36886588 | sfcE2_s2 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after 36886584); squeue sees 4/4 | next: pffit
2026-12-12 13:31 | cc-sfc | 36886589,36886590,36886591,36886592 | sfcM0_s2 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after 36886588); squeue sees 4/4 | next: pffit
2026-12-12 13:31 | cc-sfc | 36886593,36886594,36886595,36886596 | sfcE3_s2 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after 36886592); squeue sees 4/4 | next: pffit
2026-12-12 13:31 | cc-sfc | 36886597,36886598,36886599,36886600 | sfcM0_s42 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after 36886126); squeue sees 4/4 | next: pffit
2026-12-12 13:31 | cc-sfc | 36886602,36886603,36886604,36886605 | sfcE3_s42 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after 36886600); squeue sees 4/4 | next: pffit
2026-12-12 13:31 | cc-sfc | 36886606,36886607,36886608,36886609 | sfcE0_s2 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after 36886605); squeue sees 4/4 | next: pffit
2026-12-12 13:31 | cc-sfc | 36886610,36886611,36886612,36886613 | sfcE1_s2 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after 36886609); squeue sees 4/4 | next: pffit
2026-12-12 13:31 | cc-sfc | 36886614,36886615,36886616,36886617 | sfcM1_s2 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after 36886613); squeue sees 4/4 | next: pffit
2026-12-12 13:31 | cc-sfc | 36886618,36886619,36886620,36886621 | sfcE4_s2 | chain submitted (gate PASS on login; pffit, r1, r2, eval; after 36886617); squeue sees 4/4 | next: pffit
2026-12-12 14:38 | cc-sfc | 36886118,36886123 | sfcE0_s42,sfcE2_s42 | fit speed at 300/440 steps: E0 16.2 s/step (loss 9.04, still in slow pre-drop phase), E2 3.6-4.5 s/step (loss 8.05); matches cmpA_s42 pattern (~11 s/step first 500 steps, then ~1-2 s/step); no action | next: wait for E0/E2 evals
2026-12-12 15:14 | cc-sfc | 36886610-13,36886593-96,36886618-21 | sfcE1_s2,sfcE3_s2,sfcE4_s2 | cancelled on T's request (queue trim: seed 2 keeps E0,E2,M0,M1 only); sfcM1_s2_pffit 36886614 dependency rewired afterany:36886613 -> afterany:36886609 (E0_s2 eval) | next: lane1 E0,E1,M1,E4 s42 -> E2_s2 -> M0_s2; lane2 E2,M0,E3 s42 -> E0_s2 -> M1_s2
2026-12-12 15:14 | cc-sfc | 36884114 | locality_354 | chain@w on cmp pixel val (354 ev, F3 0.1, cmp cuts pT>0.6 |eta|<2.5, 1751 tracks/ev), from results/locality_354.md:
    | order        | chain@32 | chain@64 | chain@512 |
    |--------------|----------|----------|-----------|
    | phi          | 0.120    | 0.482    | 0.997     |
    | sfc_band0p5  | 0.859    | 0.866    | 0.881     |
    | sfc_band0p5_sh | 0.859  | 0.865    | 0.879     |
    | band0p5 pair | 0.994    | 0.997    | 0.998     |
    | sfc_hilbert7 | 0.662    | 0.761    | 0.918     |
2026-12-12 15:25 | cc-sfc | - | report | report_tables.py ready (runs x metrics, pT/eta tables, eff-vs-pT E0/E2/E3, val-loss plots from results/*.json); dry-run OK on a fake input in scratch | next: REPORT.md once 7 s42 evals done
2026-12-12 19:09 | cc-sfc | 36886118,36886123 | sfcE0_s42,sfcE2_s42 | both pffit TIMEOUT at 6h as planned (resume chain). E2: 8.8 epochs, ~1.0 s/step after ep1, val loss 7.05,6.73,5.59,5.07,4.66,4.34,4.54,4.57 (no drop <3.5 yet). E0: only 1.23 epochs, ep0 11.6 s/step + 33 min val, ep1 5.3 s/step, val loss ep0 8.30 (E2 7.05); still pre-drop/slow-matcher regime. At 5.3 s/step E0 cannot reach epoch 10 in r1+r2 (needs ~1 s/step after a drop). No action (not a failure) | next: r1 36886119/36886124 (PD)
2026-12-12 19:11 | cc-sfc | 36886119 | sfcE0_s42 | resume: resume r1 started from /ourdisk/hpc/ouhep/tanay/dont_archive/sfc/sfcE0_s42/sfcE0_s42_20261212-T133048/ckpts/last.ckpt | node c1034 gpu NVIDIA L40S
2026-12-12 19:15 | cc-sfc | 36886124 | sfcE2_s42 | resume: resume r1 started from /ourdisk/hpc/ouhep/tanay/dont_archive/sfc/sfcE2_s42/sfcE2_s42_20261212-T133053/ckpts/last.ckpt | node c1044 gpu NVIDIA L40S
2026-12-12 20:16 | cc-sfc | 36886124 | sfcE2_s42 | resume: resume r1 done, fit complete | node c1044 gpu NVIDIA L40S
2026-12-12 20:16 | cc-sfc | 36886126 | sfcE2_s42 | eval: eval started | node c1044 gpu NVIDIA L40S
2026-12-12 20:29 | cc-sfc | 36886571 | sfcE1_s42 | T-approved chain change: E1_s42 pffit dependency removed (was afterany:36886121 E0 eval) -> lane 1 E1->M1->E4 starts now; E0_s42 r1/r2/eval (36886119/20/21) is its own chain. Up to 3 single-GPU jobs while E0 runs | next: E1 pf
2026-12-12 20:29 | cc-sfc | - | run.sh | wrapper change (T-approved, no recipe/code change): keep_epochs copies each epoch's last.ckpt to <run>/keep/epoch=NNN.ckpt during pffit/resume; eval: epoch 9 if FIT_DONE, else after r2 the best val-loss epoch (STATUS FALLBACK line, EVAL_EPOCH file); SFC_EVAL_EPOCH=N for matched-epoch evals; outputs eval_ep<N>_val.h5 / metrics_ep<N>.txt / eval_extra_ep<N>.json. Backup run.sh.bak_e0chain_20261212. NOTE: first edit was in place while E0 r1 + E2 eval were running run.sh; restored original bytes on that inode and moved the new file in (new inode; NFS4) - only their final PASS/FAIL echo line could be affected
2026-12-12 20:29 | cc-sfc | 36886126 | sfcE2_s42 | r1 finished epochs 8-9 (val 4.50, 5.33; FIT_DONE); eval running on c1044 (old run.sh -> eval_ep10_val.h5, metrics.txt) | next: run_json
2026-12-12 20:35 | cc-sfc | 36886571 | sfcE1_s42 | pffit: pffit started | node c849 gpu NVIDIA A100-PCIE-40GB
2026-12-12 20:39 | cc-sfc | 36886126 | sfcE2_s42 | eval: eval done: eff_dm=0.4104 | node c1044 gpu NVIDIA L40S
2026-12-12 20:40 | cc-sfc | 36886597 | sfcM0_s42 | pffit: pffit started | node c1044 gpu NVIDIA L40S
2026-12-12 20:48 | cc-sfc | 36886571 | sfcE1_s42 | pffit: pre-flight PASS -> fit in the same job | node c849 gpu NVIDIA A100-PCIE-40GB
2026-12-12 20:50 | cc-sfc | 36886597 | sfcM0_s42 | pffit: pre-flight PASS -> fit in the same job | node c1044 gpu NVIDIA L40S
2026-12-12 21:15 | cc-sfc | 36893851,36894786 | sfcE0_s42 | keeper test PASS (copy, pf_ excluded, no recopy, best-epoch=5 on E2 data); keep_watch CPU job 36894786 copies E0 r1 epochs to keep/ until 36886119 ends | next: E2 eval, E1 pf
2026-12-13 00:24 | cc-sfc | 36886120 | sfcE0_s42 | resume: resume r2 started from /ourdisk/hpc/ouhep/tanay/dont_archive/sfc/sfcE0_s42/sfcE0_s42_20261212-T191145/ckpts/last.ckpt | node c1091 gpu NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
2026-12-13 00:26 | cc-sfc | 36886597 | sfcM0_s42 | pffit: fit done | node c1044 gpu NVIDIA L40S
2026-12-13 00:27 | cc-sfc | 36886600 | sfcM0_s42 | eval: eval started (epoch 9, 0-based) | node c1044 gpu NVIDIA L40S
2026-12-13 00:47 | cc-sfc | 36886600 | sfcM0_s42 | eval: eval done (ep10, epoch 9): eff_dm=0.9182 | node c1044 gpu NVIDIA L40S
2026-12-13 00:47 | cc-sfc | 36886602 | sfcE3_s42 | pffit: pffit started | node c1044 gpu NVIDIA L40S
2026-12-13 00:54 | cc-sfc | 36886571 | sfcE1_s42 | pffit: fit done | node c849 gpu NVIDIA A100-PCIE-40GB
2026-12-13 00:58 | cc-sfc | 36886602 | sfcE3_s42 | pffit: pre-flight PASS -> fit in the same job | node c1044 gpu NVIDIA L40S
2026-12-13 01:10 | cc-sfc | 36886574 | sfcE1_s42 | eval: eval started (epoch 9, 0-based) | node c1044 gpu NVIDIA L40S
2026-12-13 01:19 | cc-sfc | 36886120 | sfcE0_s42 | resume: resume r2 done, fit complete | node c1091 gpu NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
2026-12-13 01:21 | cc-sfc | 36886121 | sfcE0_s42 | eval: eval started (epoch 9, 0-based) | node c1091 gpu NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
2026-12-13 01:31 | cc-sfc | 36886574 | sfcE1_s42 | eval: eval done (ep10, epoch 9): eff_dm=0.6734 | node c1044 gpu NVIDIA L40S
2026-12-13 01:31 | cc-sfc | 36886575 | sfcM1_s42 | pffit: pffit started | node c1044 gpu NVIDIA L40S
2026-12-13 01:39 | cc-sfc | 36886121 | sfcE0_s42 | eval: eval done (ep10, epoch 9): eff_dm=0.1198 | node c1091 gpu NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
2026-12-13 01:42 | cc-sfc | 36886575 | sfcM1_s42 | pffit: pre-flight PASS -> fit in the same job | node c1044 gpu NVIDIA L40S
2026-12-13 06:29 | cc-sfc | 36886602 | sfcE3_s42 | pffit: fit done | node c1044 gpu NVIDIA L40S
2026-12-13 06:29 | cc-sfc | 36886605 | sfcE3_s42 | eval: eval started (epoch 9, 0-based) | node c1044 gpu NVIDIA L40S
2026-12-13 06:52 | cc-sfc | 36886605 | sfcE3_s42 | eval: eval done (ep10, epoch 9): eff_dm=0.9065 | node c1044 gpu NVIDIA L40S
2026-12-13 06:53 | cc-sfc | 36886606 | sfcE0_s2 | pffit: pffit started | node c1044 gpu NVIDIA L40S
2026-12-13 07:03 | cc-sfc | 36886606 | sfcE0_s2 | pffit: pre-flight PASS -> fit in the same job | node c1044 gpu NVIDIA L40S
2026-12-13 07:15 | cc-sfc | 36886575 | sfcM1_s42 | pffit: fit done | node c1044 gpu NVIDIA L40S
2026-12-13 07:16 | cc-sfc | 36886578 | sfcM1_s42 | eval: eval started (epoch 9, 0-based) | node c1044 gpu NVIDIA L40S
2026-12-13 07:38 | cc-sfc | 36886578 | sfcM1_s42 | eval: eval done (ep10, epoch 9): eff_dm=0.9388 | node c1044 gpu NVIDIA L40S
2026-12-13 07:39 | cc-sfc | 36886581 | sfcE4_s42 | pffit: pffit started | node c1044 gpu NVIDIA L40S
2026-12-13 07:50 | cc-sfc | 36886581 | sfcE4_s42 | pffit: pre-flight PASS -> fit in the same job | node c1044 gpu NVIDIA L40S
2026-12-13 11:47 | cc-sfc | 36886606 | sfcE0_s2 | pffit: fit done | node c1044 gpu NVIDIA L40S
2026-12-13 12:10 | cc-sfc | 36886609 | sfcE0_s2 | eval: eval started (epoch 9, 0-based) | node c1034 gpu NVIDIA L40S
2026-12-13 12:46 | cc-sfc | 36886609 | sfcE0_s2 | eval: eval done (ep10, epoch 9): eff_dm=0.4558 | node c1034 gpu NVIDIA L40S
2026-12-13 13:15 | cc-sfc | 36886614 | sfcM1_s2 | pffit: pffit started | node c1009 gpu NVIDIA L40S
2026-12-13 13:39 | cc-sfc | 36886614 | sfcM1_s2 | pffit: pre-flight PASS -> fit in the same job | node c1009 gpu NVIDIA L40S
2026-12-13 14:03 | cc-sfc | 36886582 | sfcE4_s42 | resume: resume r1 started from /ourdisk/hpc/ouhep/tanay/dont_archive/sfc/sfcE4_s42/sfcE4_s42_20261213-T075021/ckpts/last.ckpt | node c1091 gpu NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
2026-12-13 18:52 | cc-sfc | 36886583 | sfcE4_s42 | resume: resume r2 started from /ourdisk/hpc/ouhep/tanay/dont_archive/sfc/sfcE4_s42/sfcE4_s42_20261213-T140951/ckpts/last.ckpt | node c1044 gpu NVIDIA L40S
2026-12-13 19:06 | cc-sfc | 36886615 | sfcM1_s2 | resume: resume r1 started from /ourdisk/hpc/ouhep/tanay/dont_archive/sfc/sfcM1_s2/sfcM1_s2_20261213-T133957/ckpts/last.ckpt | node c1093 gpu NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
2026-12-13 20:21 | cc-sfc | 36886583 | sfcE4_s42 | resume: resume r2 done, fit complete | node c1044 gpu NVIDIA L40S
2026-12-13 20:23 | cc-sfc | 36886615 | sfcM1_s2 | resume: resume r1 done, fit complete | node c1093 gpu NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
2026-12-13 20:23 | cc-sfc | 36886617 | sfcM1_s2 | eval: eval started (epoch 9, 0-based) | node c1093 gpu NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
2026-12-13 20:29 | cc-sfc | 36886126 | sfcE2_s42 | (late summary of the 2026-12-12 20:39 eval) eval done (epoch 10, L40S c1044, 23 min): eff_dm 0.410, fake_dm 0.627, eff_lhc 0.220, dup 0.018; val loss min 4.34 at epoch 6, 5.33 at epoch 10, no drop; final PASS echo printed (old inode readable) | next: matched-epoch evals later
2026-12-13 20:34 | cc-sfc | 36886584 | sfcE4_s42 | eval: eval started (epoch 9, 0-based) | node c1034 gpu NVIDIA L40S
2026-12-13 20:44 | cc-sfc | 36886617 | sfcM1_s2 | eval: eval done (ep10, epoch 9): eff_dm=0.9321 | node c1093 gpu NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
2026-12-13 21:17 | cc-sfc | 36886584 | sfcE4_s42 | eval: eval done (ep10, epoch 9): eff_dm=0.3964 | node c1034 gpu NVIDIA L40S
2026-12-13 21:18 | cc-sfc | 36886585 | sfcE2_s2 | pffit: pffit started | node c1034 gpu NVIDIA L40S
2026-12-13 21:31 | cc-sfc | 36886585 | sfcE2_s2 | pffit: pre-flight PASS -> fit in the same job | node c1034 gpu NVIDIA L40S
2026-12-14 03:29 | cc-sfc | 36886586 | sfcE2_s2 | resume: resume r1 started from /ourdisk/hpc/ouhep/tanay/dont_archive/sfc/sfcE2_s2/sfcE2_s2_20261213-T213150/ckpts/last.ckpt | node c1034 gpu NVIDIA L40S
2026-12-14 08:13 | cc-sfc | 36886586 | sfcE2_s2 | resume: resume r1 FAILED rc=124 | node c1034 gpu NVIDIA L40S
2026-12-14 08:16 | cc-sfc | 36886587 | sfcE2_s2 | resume: resume r2 started from /ourdisk/hpc/ouhep/tanay/dont_archive/sfc/sfcE2_s2/sfcE2_s2_20261214-T033126/ckpts/last.ckpt | node c1034 gpu NVIDIA L40S
2026-12-14 14:09 | cc-sfc | 36886589 | sfcM0_s2 | pffit: pffit started | node c974 gpu NVIDIA RTX 6000 Ada Generation
2026-12-14 14:27 | cc-sfc | 36886589 | sfcM0_s2 | pffit: pre-flight PASS -> fit in the same job | node c974 gpu NVIDIA RTX 6000 Ada Generation
2026-12-14 17:48 | cc-sfc | 36886589 | sfcM0_s2 | pffit: fit done | node c974 gpu NVIDIA RTX 6000 Ada Generation
2026-12-14 18:22 | cc-sfc | 36886592 | sfcM0_s2 | eval: eval started (epoch 9, 0-based) | node c1044 gpu NVIDIA L40S
2026-12-14 18:50 | cc-sfc | 36886592 | sfcM0_s2 | eval: eval done (ep10, epoch 9): eff_dm=0.9197 | node c1044 gpu NVIDIA L40S
2026-12-19 17:06 | cc-sfc | - | report | REPORT.md written (7 s42 + 4 s2 runs; E2_s2 diverged, not evaluated); committed locally as 03fa2d9 on sfc-gpu (docs/sfc), NOT pushed (24 h window over; awaiting T). Timing job and matched-epoch evals not submitted (held) | next: wait for T
2026-12-19 17:06 | cc-sfc | 37119264 | timing | submitted (T: proceed without asking) on c1044 (L40S), seed-42 epoch-10 ckpts E0-E4, M0, M1 | next: timing.md
2026-12-19 17:06 | cc-sfc | - | git | push of sfc-gpu failed: no GitHub credentials/PAT on this machine (no gh); commit 03fa2d9 is local only | next: timing 37119264
2026-12-19 20:55 | cc-sfc | - | disk | cleanup (T): full disk = ouhep condo CephFS /ourdisk/hpc/ouhep (85T, ceph quota 93 TB, shared group, 99% used); /home 52%, /scratch 84%; `quota` not permitted. sfc share before 191.3 GB, after 186.7 GB (-4.61 GB); fs avail before 1257.2 GB, after 1258.9 GB (shared fs, others write too). Eval h5 moved within the same fs (hardlink + size + md5(100 MB) check, then source removed) = no space freed. Script tools/disk_cleanup.sh, full log results/disk_cleanup_20261219.tsv. Files > 1 GB under sfc run dirs and ~/research-log/sfc: only the 10 eval h5 below (ckpts ~70 MB, logs < 1 GB). cmp/, tune/, cc-mamba untouched; */ckpts/ (top-3, last.ckpt) untouched.
    | run | eval h5 moved -> sfc/evals/<run>/ | GB | keep/ deleted (epochs, 1-based) | GB | keep/ kept (epochs) |
    |---|---|---|---|---|---|
    | sfcE0_s2 | eval_ep10_val.h5 | 18.06 | 1,2,4,6,7,8,9 | 0.49 | 3,5,10* |
    | sfcE0_s42 | eval_ep10_val.h5 | 17.92 | 1,2,4,6,7,8,9 | 0.49 | 3,5,10* |
    | sfcE1_s42 | eval_ep10_val.h5 | 19.02 | 1,2,4,6,7,8,9 | 0.49 | 3,5,10* |
    | sfcE2_s2 | - | 0.00 | 1,2,4,6 | 0.28 | 3*,5 |
    | sfcE2_s42 | eval_ep10_val.h5 | 18.24 | - | 0.00 | - |
    | sfcE3_s42 | eval_ep10_val.h5 | 17.60 | 1,2,4,6,7,8,9 | 0.49 | 3,5,10* |
    | sfcE4_s42 | eval_ep10_val.h5 | 18.42 | 1,2,4,6,7,8,9 | 0.49 | 3*,5,10 |
    | sfcM0_s2 | eval_ep10_val.h5 | 17.34 | 1,2,4,6,7,8,9 | 0.47 | 3,5,10* |
    | sfcM0_s42 | eval_ep10_val.h5 | 17.51 | 1,2,4,6,7,8,9 | 0.47 | 3,5,10* |
    | sfcM1_s2 | eval_ep10_val.h5 | 17.43 | 1,2,4,6,7,8,9 | 0.47 | 3,5,10* |
    | sfcM1_s42 | eval_ep10_val.h5 | 17.05 | 1,2,4,6,7,8,9 | 0.47 | 3,5,10* |
    | total | 10 files | 178.6 | 67 ckpts | 4.61 | * = best val epoch |
2026-12-19 21:08 | cc-sfc | - | sfcE2_s2 | T: no rerun, no eval. Marked in REPORT.md + results/report_tables.md: diverged (val loss 140 at ep 6), no eval; best pre-divergence epoch 3 was before any loss drop (p0.5_eff 0.32)
2026-12-19 21:08 | cc-sfc | - | wiring | eval gate fix: sfc_job.sbatch SFC_SKIP_UNLESS takes a ':' list (skip unless one exists); submit_run.sh eval passes FIT_DONE:diag_r2, so the eval (best-epoch fallback in run.sh) also runs when the fit never completed. Backups *.bak_evalgate_20261219. tools/test_eval_gate.sh (copies in scratch, no GPU): TEST PASS (5 gate cases + run.sh mode/best epoch on an sfcE2_s2 copy = epoch 3); old gate fails the diag_r2 case
2026-12-19 21:08 | cc-sfc | - | git | pushed sfc-gpu to origin (03fa2d9 + a566a13); credentials now available. Stopping here per T | next: timing 37119264 still PD (results not in REPORT)
2026-12-19 21:10 | cc-sfc | - | disk | deleted eval h5 (T) under sfc/evals/: sfcE0_s42(17.92 GB) sfcE0_s2(18.06 GB) sfcE1_s42(19.02 GB) sfcE2_s42(18.24 GB) sfcE4_s42(18.42 GB) = 91.6 GB, after confirming <run>/eval_extra.json, metrics(_ep10).txt and results/<run>.json exist (eff_dm matches). Kept: E3_s42, M0_s42/s2, M1_s42/s2. fs avail 1261.8 -> 1279.7 GB | stop
2026-12-20 21:13 | cc-sfc | 37119264 | timing | started | node c1044 gpu NVIDIA L40S
2026-12-20 21:49 | cc-sfc | 37119264 | timing | done (FAIL=0) -> results/timing.md | node c1044 gpu NVIDIA L40S
2026-12-20 21:51 | cc-sfc | 37119264 | timing | done (c1044 L40S, 1h19): results/timing.md. Encoder ms: attn E0-E4 2.7-3.0 (w512 2.91, band w32 2.95, w64 3.03), Mamba M0 18.8 / M1 19.1; total 18.4-19.3 attn, 35.0-35.2 Mamba; multi-order sort/unsort extra ~0.18 ms/event. Not yet added to REPORT.md (T said stop)
2026-12-20 22:38 | cc-sfc | 37119264 | report | timing table + note (window size does not change encoder time at ~11.6k hits) added to REPORT.md; timing.md had no duplicate rows (the repeat was my display of the job log) | stop
