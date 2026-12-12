# Track N notes (cc-mamba, 2026-12-10). Items 6-11. Numbers are filled in as jobs finish.

## 6. Data inventory
TrackML events with truth on disk:
| location | owner | content | events | size |
|---|---|---|---|---|
| /ourdisk/hpc/ouhep/tanay/dont_archive/data_all/{train,val} | tanay | our parquet (hits + parts), = Kaggle train_1 (event IDs 1000-2819, 1770 present) | 1416 + 354 = **1770** | 20 GB |
| .../dont_archive/data{10,100,1000}/{train,val} | tanay | subsets of data_all (8+2, 80+20, 800+200) | (subset) | - |
| /ourdisk/hpc/ouhep/jburzyns/dont_archive/TrackML/competitions/trackml-particle-identification/train_1 | jburzyns (ouhep group, readable) | raw Kaggle CSV (hits, cells, particles, truth), unzipped | 1770 (same events as data_all) | 45 GB |
| same dir: train_2.zip ... train_5.zip | jburzyns | raw Kaggle CSV, **zipped, not extracted** | 4 x ~1770 = **~7,080 new events** | 4 x 16.0 GB zipped (~4 x 45 GB as CSV) |
| same dir: train_100_events, train_sample.zip | jburzyns | subset of train_1 (event 1000-1099) | (subset) | 2.6 GB / 0.9 GB |
| same dir: test, test.zip | jburzyns | Kaggle test: hits/cells only, **no truth** | 125 (unusable for training/eval) | 2.0 GB |
| /scratch/tanay/ref/hepattn-clean/data/trackml/raw | tanay | 2 sample events (21100, 21101) | 2 | 4 KB |
So we hold 1770 labelled events; the paper trains on 8,500/epoch (Kaggle train_1-5 = 8,850 events). The other ~7,080 events
are already on OSCER (jburzyns's Kaggle download, Jul 2026); using them needs no download, only unzip + our prep
(CSV -> parquet as data_all was made), ~45 GB CSV transient per zip and ~20 GB parquet per 1770 events, so ~80 GB more on
/ourdisk (or /scratch). Not touched: it is another user's directory, so T's OK (and jburzyns's) is needed first. If it is not
usable, the source is Kaggle "trackml-particle-identification" (train_2-5, ~64 GB zipped) - a download, not done.

Detector volumes: our loader keeps `hit_volume_ids: [7, 8, 9]` = the pixel detector (barrel 8, endcaps 7 and 9) in every
tracking config (cmp-A/B/C) and in F3 (saved config). Upstream's paper configs (tracking-eta4-pt600-epochs.yaml,
tracking-lca-eta4-600.yaml, filtering.yaml on pippa/hepattn-dq-gcp) use the same [7, 8, 9]. Strips (12-14, 16-18) are dropped
at load time (data.py load_event). Confirmed pixel only, as upstream.

Free space (2026-12-10 18:2x): /ourdisk/hpc/ouhep 4.1 TB free of 85 TB (96 % used); /scratch 2.3 PB free (83 % used, shared).
Our usage: data_all 20 GB, F3 8.7 GB, cmp 176 GB.


## 6b. Extra TrackML data in jburzyns's directory (read-only listing, 2026-12-11; nothing extracted or copied)
Dir: /ourdisk/hpc/ouhep/jburzyns/dont_archive/TrackML/competitions/trackml-particle-identification
Checked with `unzip -l` / `unzip -Z1` (central directory only) and `unzip -p ... | head -1` for CSV headers (streamed, no files written).

| zip | size | events | event ids | files |
|---|---|---|---|---|
| train_1.zip | 15.9 GB | 1770 | 1000-2819 | hits/cells/particles/truth x1770 (= our data_all, already unzipped as train_1/) |
| train_2.zip | 16.0 GB | 1770 | 2820-4589 | hits/cells/particles/truth x1770 |
| train_3.zip | 16.0 GB | 1770 | 4590-6409 | same |
| train_4.zip | 16.0 GB | 1770 | 6410-8179 | same |
| train_5.zip | 16.0 GB | 1770 | 8180-9999 | same |
| train_sample.zip | 0.9 GB | (100-event sample) | | |
| test.zip | 0.6 GB | 125 | 0-124 | hits/cells only, no truth |
| blacklist_training.zip | 11 MB | 8850 | 1000-9999 | blacklist_{hits,particles}.csv |
| detectors.zip | 0.2 MB | | | detectors.csv |

- Yes: train_2..5 are TrackML Kaggle train_2..5, same format as train_1. Headers (train_2 event 2820): hits `hit_id,x,y,z,volume_id,layer_id,module_id`;
  truth `hit_id,particle_id,tx,ty,tz,tpx,tpy,tpz,weight`; particles `particle_id,vx,vy,vz,px,py,pz,q,nhits`; cells `hit_id,ch0,ch1,value`.
- 4 x 1770 = 7080 new labelled events (5x our current 1770). Event ids do not overlap ours.
- Ours (data_all) are not raw CSV: they are `event*-hits.parquet` / `event*-parts.parquet` made by `src/hepattn/experiments/trackml/prep.py`
  from train_1. New events would need the same prep. Unzipped size ~47.5 GB per zip (4 x 47.5 = 190 GB raw CSV; parquet much smaller).
  /ourdisk has 4.1 TB free (96% used); /scratch 2.3 PB.
- Decision is T's (copy where, prep where). Nothing done.

## 7. Split (done 2026-12-10, job 36836444)
- All 1770 labelled events (data_all train+val = Kaggle train_1), numpy default_rng(seed 20261210) permutation, 80/10/10 ->
  train 1416 / val 177 / test 177. Lists: splits/{train,val,test}.txt (read-only); symlinked dirs
  /ourdisk/.../tune/data_pix/{train,val,test}. The test list is not read by any training, selection or tuning job.
- Differs from the cmp split (1416 train / 354 val): the new train holds 1126 cmp-train + 290 cmp-val events; new val
  141 + 36, new test 149 + 28. So no cmp checkpoint may be scored on the new val/test (they trained on some of it).
- Checks (split_checks.md): pixel hits/event 56.5k / 57.1k / 57.1k; reco particles/event (Pix0.6) 2592 / 2625 / 2625
  (max 3625, so the 2200-query cmp setup would truncate; paper uses 4000); reco pT median 0.914 / 0.914 / 0.916.
  KS p-values: hits/event 0.26-0.94, reco/event 0.15-0.47, pT 0.10-0.68; eta 0.078 / 0.055 / 0.004 (val-test) with
  D <= 0.0037 on ~460k particles per pair, i.e. a negligible shape difference that the huge n makes "significant".
  No split is clearly off -> not redrawn.

## 9. Paper metric (done 2026-12-10, CPU job 36836619)
Upstream `track_evaluate.py` @ 454d879 copied verbatim to `src/hepattn/experiments/trackml/eval/paper_track_evaluate.py`;
our h5 -> its input via `paper_eval.py`. 6 unit tests pass (`tests/experiments/trackml/test_paper_eval.py`).
Both models: 354 val events, pT>0.6, track prob>=0.5, >=3 hits.

| model | metric | truth | eff_DM | perfect | fake | dup |
|---|---|---|---|---|---|---|
| a1000 | old (ours) | post-filter, |eta|<2.5 | 93.2 | 89.5 | 3.3 (fake_dm) | 0.11 |
| a1000 | paper | pre-filter, |eta|<2.5 | **76.5** | 66.5 | 2.2 | 0.2 (same-majority) |
| M4 | old (ours) | post-filter, |eta|<2.5 | 91.5 | 84.2 | 5.3 (fake_dm) | 0.09 |
| M4 | paper | pre-filter, |eta|<2.5 | **90.7** | 83.3 | 1.9 | 0.7 (same-majority) |
| a1000 / M4 | paper | pre-filter, |eta|<4 | 52.1 / 61.7 | 45.2 / 56.6 | 2.2 / 1.9 | - |

Reading:
- The main difference is the denominator. The paper charges filter losses to efficiency. a1000's filter kept only 82.7% of
  reconstructable particles, so 93.2 x 0.827 = 77.1 ~ 76.5. M4 (F3 filter, 98.9% kept) loses little: 91.5 x 0.989 = 90.5 ~ 90.7.
- Fake rates are lower under the paper metric (only valid >=3-hit tracks; identical duplicates excluded): 2.2/1.9 vs 3.3/5.3.
- The |eta|<4 rows are not meaningful for these models (trained and filtered at |eta|<2.5); they only grow the denominator.
  They confirm the pipeline accepts the new cut. Real eta-4 numbers need the F4 filter and an eta-4 tracking model.
- So on the paper metric M4 (Mamba) is 90.7 / 1.9 vs paper DQ+MA 98.0 / 0.3 (different eta range, data size and filter).

## 11. Upstream decoder (DQ, LSCA)
- upstream main = 1df05cc (2026-02-27, "Implement k-Max-DeepLab (#251)"). Our fork (mamba-ssm, so mamba-tune) already
  contains all of upstream main (merge-base == upstream/main). **Dynamic queries are already in our fork**: 4e85bdc
  "Dynamic queries (#241)" (2026-02-04): MaskFormerDecoder `dynamic_queries`, `dynamic_query_source: hit`,
  `initialize_dynamic_queries` (first-hit seeding from the `query_init` encoder task, `is_first` hit target),
  MaskFormer `dynamic_query_source`, `encoder_tasks`. LSCA (`local_strided_attn`, flex block masks) is in main too
  (e0d9d44, e4c3931, 2025-09).
- **cmp-B (and so Track S) already runs DQ+MA with a Mamba encoder in front**: tracking-cmp-B.yaml has `dynamic_queries:
  true`, `mask_attention: true`, the `query_init` encoder task. Nothing to port for DQ+MA.
- The paper's code is on branch `pippa/hepattn-dq-gcp` (head 454d879, 2026-06-04; 11 commits ahead of main, 1 behind
  (k-Max)). Configs: `tracking-eta4-pt600-epochs.yaml` (DQ+MA) and `tracking-lca-eta4-600.yaml` (DQ+LSCA), filter
  `HF-pix-600MeV-eta4` (epoch 70, threshold 0.1).
- Paper DQ+MA config vs our cmp-B (besides the encoder):
  | key | paper DQ+MA | cmp-B (ours) |
  |---|---|---|
  | lrs initial / max / end / pct_start | **1e-5** / 5e-5 / 1e-5 / 0.02 | **1e-7** / 5e-5 / 1e-5 / 0.02 |
  | decoder.unmask_all_false | **true** | false |
  | query_init threshold | **0.3** | 0.05 |
  | num_queries / event_max_num_particles | 4000 | 2200 |
  | particle_max_abs_eta | 4 | 2.5 |
  | devices / batch | 1 GPU | 2 GPU DDP (LR not scaled) |
  | matcher | adaptive + parallel, n_jobs 3 | serial (our A2 fix) |
  | num_workers | 10 | 0 (our A2 fix) |
  Encoder there: attention, 8 layers, window 512, wrap, flash.
- DQ+LSCA vs DQ+MA (paper configs): `mask_attention: false`, `local_strided_attn: true`, window 128, wrap, block 16,
  `unmask_all_false: false`, decoder `attn_type: flex` (query self-attn flash), `sorter: Sorter(input_sort_field: phi)`.
  LSCA with DQ needs the paper branch's decoder.py (+246/-?): the strided window stride is computed from the number of
  *valid* dynamic queries (main uses the padded q_len, which is wrong once queries are dynamic), `intermediate_tasks`,
  `q_sa_attn_kwargs`; plus flex/local_ca.py, fast_local_ca.py, utils/sorter.py, task.py (+470), data.py (+226: separate
  train/eval particle cuts, paper eval targets), prediction_writer.py (+233), wrapper.py (+14). The branch drops main's
  `fast_local_ca` / k-means CA option (it predates k-Max).
- Conflicts with our fork: files changed on both sides = data.py (our feature_clip / input_dtype / strict_finite_inputs vs
  their train/eval cuts), wrapper.py (our stop_after_epochs / total_steps vs theirs), prediction_writer.py, filtering.yaml.
  Our other fixes are in files they did not touch (matcher.py nan_to_num, encoder.py stable argsort, mamba_encoder.py,
  checkpoint.py, cli.py). Their new Sorter (utils/sorter.py) needs the stable fp32 argsort fix re-applied.
- Effort for Mamba + DQ: none for DQ+MA (in place). Mamba + DQ+LSCA: cherry-pick/merge the decoder/flex/sorter/task
  parts of pippa/hepattn-dq-gcp (~1-2 days incl. resolving data.py / wrapper.py / prediction_writer.py, re-running the
  Mamba unit tests and a short DDP pre-flight). LSCA needs hits in phi order, which the Mamba-B encoder already uses.

### 11b. DQ proof (2026-12-11): cmpB is Mamba + dynamic queries + mask attention
Resolved config `/ourdisk/hpc/ouhep/tanay/dont_archive/cmp/cmpB_s42/merged_fit.yaml`:
- decoder (line 185-210): `MaskFormerDecoder`, `num_queries: 2200`, `num_decoder_layers: 3`, `mask_attention: true`,
  `unmask_all_false: false`, `dynamic_queries: true`, `dynamic_query_source: hit`, dim 256.
- encoder (line 167-169): `MambaEncoder`, `num_layers: 8`.
- first-hit head (encoder_tasks, line 286-313): `ClassificationTask name: query_init`, input hit, classes `[is_first]`,
  net `Dense 256 -> [256] -> 1`, `threshold: 0.05`, loss_weight 1.0, has_intermediate_loss true.
Code path (~/hepattn-tune, branch mamba-tune):
- `src/hepattn/models/decoder.py:83-84`: learned static queries only when `dynamic_queries` is false.
- `src/hepattn/models/decoder.py:229`: `forward` calls `initialize_dynamic_queries(x)` and sets `query_mask` from it (230-232).
- `src/hepattn/models/decoder.py:141`: finds the `query_init` encoder task; `:151-152` runs it on hit embeddings.
- `src/hepattn/models/decoder.py:166`: keeps hits with p(first) >= threshold and valid (`:170` top-k fallback if none); `:173-176` top-k to num_queries; `:179` re-sorted
  to input order; `:184` query embeddings = detached hit embeddings; `:187-196` zero-padded to num_queries with query_valid false.
- Targets: `src/hepattn/experiments/trackml/data.py:270-271` mark the first hit of each particle `is_first`; `:186-187` feed it as target.
- `initialize_dynamic_queries` is byte-identical to the paper branch (upstream/pippa/hepattn-dq-gcp @ 454d879; diff empty).

| | cmpB (ours) | paper config (tracking-eta4-pt600-epochs.yaml) | paper Table 2 (Pix0.6, per T) |
|---|---|---|---|
| encoder | Mamba, 8 layers | attention Encoder, 8 layers | 8 enc |
| decoder layers | 3 | 3 | 3 dec |
| N_max (num_queries) | **2200** | 4000 (= event_max_num_particles) | **3900** |
| first-hit head | Dense 256->[256]->1, is_first | same (Dense 256->[256]->1, is_first) | |
| threshold | **0.05** | 0.3 | **0.3** |
| unmask_all_false | false | **true** | |
| mask_attention | true | true | MA |
| eta / pT cut | 2.5 / 0.6 | 4.0 / 0.6 | Pix0.6 |

Differences that matter for the new setup: N_max 2200 is too small at |eta|<4 (max 3625 reconstructable per event, item 7);
threshold 0.05 vs 0.3 (ours keeps more candidate hits, then top-k); unmask_all_false (S3/S4 show no effect at eta 2.5).

## 10. F4 filter (done 2026-12-11; fit 36837800 + r1 36839833, eval 36839835)
- Recipe: F3 config with Pix0.6 cuts (pT >= 0.6, |eta| <= 4, >= 3 pixel hits), new split, 1 GPU, 80 epochs. Moved c1092 -> resumed
  after epoch 9 (restore check PASS, 0 LR mismatches). No hangs.
- Val loss bottoms at epoch 45 (0.179) and rises to 0.298 by epoch 79: overfits on 1416 events. Eval uses the best (epoch 45) ckpt.
- Threshold (val, 177 events): **0.07** = highest with reco-particle retention >= 0.99 (0.9903).
  Hits/event 57,146 -> **23,518** (paper: 20.3k). Hit recall 0.991, noise rejection 0.855, purity 0.758.
- Retention vs pT at 0.07: 0.6-0.9 0.985, 0.9-1.5 0.995, 1.5-3 0.997, 3-10 0.993, >10 0.983. Full scan: f4/f4_threshold.md.
- Train (1416 events, same thr): recall 0.996, 23,125 hits/event (13.9k-33.0k per event).
- Paper's 20.3k is reached here only at thr 0.3 (20,338 hits/event) with retention 0.978. Our filter is ~15% less selective at 99%
  retention; likely data size (1416 vs 8500 events, overfitting after ep 45).
