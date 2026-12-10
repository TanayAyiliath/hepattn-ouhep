# Model C notes (Mamba-2 split, hits ordered by eta, wrap 0; tracking-cmp-C.yaml)

Owner: cc for model C. Runs cmpC_s42, cmpC_s2, cmpC_s3 via ~/research-log/cmp/submit_run.sh C <seed>.

## Log
- 2026-12-07 12:55: started. READY absent (only SPEC.md). CPU waiter cmpC_wait_ready (normal, polls 60 s) submitted.
  Queue at start: own m_m4_res 36711325 R (c1093), m_m4_eval 36711326 PD (Dependency), r0_fit 36721437 CG; ouhep_gpu: 1 job of another user.
- 2026-12-07 (user): do NOT create branch mamba-eta; cc-mamba creates it at tag cmp-v1 during setup. At the end: worktree ~/hepattn-eta-notes checks out the existing mamba-eta, commit only C-notes.md there, push (log failure if push fails).
- 2026-12-07 15:26: READY written by cc-mamba (cmp-v1 = 4f11636, B dry-run pf 36724434 PASS). Waiter 36722394 done 15:27.
- 15:30: gate cmpC_gate 36725132 (normal) = C/gate_chains_C.sh, a copy of gate_chains.sh whose only change is counting cmpC_* jobs only (shared one also counts the M4 chain, which is cc-mamba's) and CC="cc-eta (C)" for STATUS lines. Submits cmpC_s42, s2, s3 in order via submit_run.sh.
- 15:29: cmpC_s42 chain submitted by gate: pf 36725175 -> fit 36725176 -> r1 36725177 -> r2 36725178 -> eval 36725179 (ouhep_gpu,gpu). pf PD (Priority), behind A/B s42 pfs. Gate holds s2 until pf starts (pending=1).
- 2026-12-07 17:04 TAKEOVER (new cc-eta session). s42 pf 36725175 failed: CC="cc-eta (C)" exported by old gate -> compile step ran 'cc-eta (C)' (FileNotFoundError). Wrapper env, not model. Old gate 36725132 cancelled; gate fixed (CMP_CC, C/submit_run_C.sh); new gate 36727540. s42 resubmitted (pf 36727535 .. eval 36727539), retry 1/1. s2 chain 36726907-11 adopted (shared run.sh now unsets bad CC), pf Nice=100 so s42 goes first. Waiters: C/wait_job.sh on both pfs.
- 2026-12-07 17:04 s2 pf 36726907 HELD (user) until s42 pf 36727535 passes; then release. Unit-test failures in 36725175 were all the same CC error.
- 2026-12-07 20:23 s42 pf 36727535 PASS on c1089 (ouhep_gpu); s2 pf 36726907 released.
- 2026-12-08 01:53 s2 pf 36726907 PASS on c1092 (gpu).
- 2026-12-08 15:33 s42+s2 fit/eval done (eff_dm 0.7229/0.7196, val/p0.5_eff 0.7730/0.7675). s3 pf 36733539 TIMEOUT (cold-cache node, 40-min limit) -> resubmitted once as 36751502.. with 60-min pf limit. Gate empty-squeue bug opened s3 early (21:53).
- 2026-12-08 18:04 s3 pf 36751502 PASS (c1091); fit 36751503 running since 18:00, ETA ~00:20 Wed.
- 2026-12-09 21:27 s3 fit+eval done (eff_dm 0.868, val/p0.5_eff 0.877, late drop at ep 17). All 3 C runs complete. convergence_check.md updated (C 1/3 late drop, same as B).
