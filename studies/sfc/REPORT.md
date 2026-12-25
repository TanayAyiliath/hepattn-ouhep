---
tags: [exp/sfc-ordering, type/report, stage/cpu-study, branch/sfc-ordering]
date: 2026-12-12
---
# Space-filling-curve hit ordering: first study (2026-12-12)

> CPU study, brought over from branch `sfc-ordering`. The GPU follow-up is in `docs/sfc/REPORT.md` and supersedes the "next step" items below.

Branch: `TanayAyiliath/hepattn-ouhep` `sfc-ordering` (commits 64af92f, b1b720f, 721c69a). Scripts and result tables: `studies/sfc/`. Figures: `/mnt/project-files/hilbert/figs/`. GPU follow-up prompt: `01-cc-sfc-gpu.md`.

## TL;DR
1. **A Hilbert curve is not the best ordering.** It is isotropic, but tracks are not. A simpler anisotropic curve works much better: thin eta bands with phi order inside each band (snake). Use two copies, the second shifted half a band in eta and rotated by pi in phi, and alternate them across layers (as Point Transformer V3 does).
2. **Pixel only (our current setup, 49 real F3-filtered val events, ~12k hits).** The two-band ordering keeps 99.3% of tracks connected with a window of 32. Phi sort needs a window of about 200 for 99% (hepattn uses 512). That is a 6-16x smaller window for the same connectivity.
3. **Full detector (pixel + strips, ~39k hits, truth-emulated filter).** This confirms the professor's point. With phi sort and a window of 512, only 55% of tracks are connected, and 41% at pT 0.6-1 GeV. Two bands reach 99.3% at 512. Adding two curvature-corrected orders (q/pT = ±1/GeV) reaches 98.6% at a window of 64.
4. **What limits it in the pixels is the vertex z0 spread, not curvature.** Hit eta is smeared (median 0.02, q90 0.1), and the shifted second band absorbs that.
5. **No real trained-model result yet.** In a CPU probe, attention at window 32 learns slightly with band order (error 0.382 vs 0.399 for phi, 0.406 baseline, 0.07 with the truth order). That is weak but consistent. The real test is GPU runs with hepattn, and the prompt is ready.
6. **Learned ordering is not needed now.** The headroom is about 1% in the pixels, and my first regressor did not train. The curvature hypotheses are a cheap physics alternative for the strips.

## 1. Question and method
A sequence encoder (sliding-window attention or Mamba) only mixes hits that sit close together in the 1D order. So the ordering sets what the model can see. No training is needed to measure this.
- **chain@w**: fraction of reconstructable tracks whose consecutive hits (ordered by r) are all within w/2 positions of each other, i.e. the track is connected through a window of width w. The sequence wraps, as hepattn does. With multiple orders, a link counts if it exists in any of them.
- **fits@w**: fraction of tracks whose hits all lie inside one window of width w. This is the decoder-side, LSCA-style requirement.
- **gap**: sequence distance between consecutive hits of a track. This is what a Mamba state has to bridge.

Data:
- 49 val events (2466-2515, without 2471, whose file is truncated) with the real F3 filter (thr 0.1), pT > 0.6, |eta| < 4, >= 3 hits.
- 20 of those events over the full detector, with a truth-emulated filter: all hits of reconstructable particles plus 10% of the other hits.
- The 2 repo events as a cross-check.

## 2. Results, pixel (F3, 49 events)
![chain vs window](results/fig1_chain_vs_window.png)

| ordering | chain@32 | chain@64 | chain@128 | chain@512 | median gap | gap 90% |
|---|---|---|---|---|---|---|
| random | 0.000 | 0.000 | 0.000 | 0.000 | 3023 | 5618 |
| eta sort | 0.154 | 0.284 | 0.486 | 0.907 | 13 | 105 |
| **phi sort (current)** | 0.116 | 0.469 | 0.928 | 0.997 | 19 | 45 |
| Z-order (eta, phi) | 0.632 | 0.742 | 0.817 | 0.909 | 1 | 17 |
| Hilbert (eta, phi) | 0.657 | 0.756 | 0.827 | 0.916 | 1 | 15 |
| eta band 0.5, then phi | 0.856 | 0.864 | 0.866 | 0.879 | 2 | 7 |
| **2 shifted eta-band orders** | **0.993** | **0.997** | 0.998 | 0.998 | 2 | 5 |
| truth oracle | 1 | 1 | 1 | 1 | 1 | 1 |

- Window needed to connect 99% of tracks: 208 with phi sort, **42** with the band pair.
- Decoder side (fits@64): phi 0.33, band pair **0.992**. Phi needs 256 to reach 0.99.
- Hilbert and Z-order cut tracks at their quadrant seams and are not narrow enough in eta. The resolution (6-8 bits) makes no difference. Adding r order inside a cell also makes no difference.
- By pT ([fig2](results/fig2_by_pt.png)), at a window of 32: phi sort connects 0.7% of tracks at 0.6-1 GeV and 64% at 2-4 GeV, while the band pair connects 98-99% in every bin. So the 2-4 GeV bucket idea is not where ordering matters. Low pT is.
- [fig3](results/fig3_paths.png) shows the sequence path through one patch of an event for each ordering.

## 3. Results, full detector (20 events)
![full detector](results/fig4_full_detector.png)

| ordering | chain@64 | chain@512 | chain@512, pT 0.6-1 | fits@128 | median gap |
|---|---|---|---|---|---|
| phi sort | 0.117 | 0.554 | 0.410 | 0.130 | 60 |
| Hilbert | 0.390 | 0.704 | n/a | 0.548 | 2 |
| 2 shifted bands | 0.828 | 0.993 | 0.992 | 0.745 | 4 |
| bands + curvature ±1 (4 orders) | **0.986** | 0.994 | 0.993 | **0.976** | 2 |

Curvature correction maps each hit's phi to the origin for an assumed q/pT: `phi0 = phi + asin(0.3 r q/pT)`, with B = 2 T and r in m. Two hypotheses (±1/GeV) are enough. Adding ±0.5 gives 0.987 at a window of 64, so it is not worth it.

## 4. What did not work
- **Clustering probe** (small CPU metric-learning tracker with DBSCAN, eff ~0.5). A model with no context at all scored the same (0.497) as the windowed ones (0.47-0.53). The probe can't see the ordering, so I stopped that grid after 6 runs.
- **q/pT regression probe.** It did not learn (charge accuracy 0.506), probably because of the small pixel lever arm and the raw features. Stopped.
- **Track-eta regression probe (the only one that responds to ordering).** Each hit predicts (track eta - hit eta). A single hit can't do this because it doesn't know its vertex z0, but two hits of the same track can. The probe is learnable: with the truth order, error falls from 0.41 (predicting 0) to 0.045 with a conv and 0.07 with attention at window 32. With realistic orders, the tiny CPU models barely learn:

  | model, window 32 | 25-40 epochs | 120 epochs |
  |---|---|---|
  | attention, phi | 0.406 | 0.399 |
  | attention, band pair | 0.390-0.397 | 0.382 |

  Phi at windows 128 and 512, and the conv and SSM mixers with any realistic order, all stayed at 0.406. So the band pair is consistently a little better than phi, but the effect is far from the oracle. The hard part is picking which hits in the window belong to the same track, and that needs a real model and GPU training. Treat this as weak support only. Several runs were cut short by container restarts.
- **Learned eta key** (a small net regressing track eta to remove the z0 smear). It did not converge (median error 0.32 vs 0.02 for the raw hit eta). There is little headroom anyway: the band pair is already 98.6-99.3% vs the oracle's 100%.
- **geta** (the cluster-shape eta feature) is not a usable track-eta estimate (median error 0.37).

## 5. Pushback and caveats
- The professor's motivation is right, but it applies to the **full detector**. In our pixel-only setup, phi at a window of 512 already connects 99.7% of tracks, so a better ordering will not raise pixel efficiency much. What it offers there is a **6-16x smaller window**.
- **Speed is bounded for the attention encoder.** The decoder dominates (cmp timing: encoder 3.9 ms vs decoder 11.3 ms). A smaller encoder window saves at most a few ms. Larger gains would come from (a) an LSCA-style local decoder (fits@64 0.99 vs 0.33), (b) Mamba, which needs much shorter memory (median gap 2 vs 19), and (c) the full detector, where phi windowing fails outright.
- Connectivity is a necessary condition, not proof that a trained model will benefit. Multi-order also assumes information flows across alternating layers. Only GPU training can settle this.
- The full-detector numbers use a truth-emulated filter. A real strip filter will keep more noise.

## 6. Recommended path
1. **Now (cc-sfc prompt, GPU, pixel).** Attention at phi/512 vs band pair at 64 and 32, plus Hilbert at 64. Mamba with phi vs band pair. 10 epochs, 2 seeds, plus timing. Question: does band@32-64 match phi@512?
2. **If yes: full detector.** Build a pixel+strip data and filter setup, then compare phi vs bands+curvature. This is where a real efficiency gain (low pT) should show, and it matches the professor's motivation. It is likely the publishable angle: "serialisation lets windowed or SSM encoders scale to the full detector".
3. **Decoder: band-ordered local cross-attention** (an LSCA variant) as a speed lever.
4. **Learned or regressed ordering: park it.** Revisit only if step 2 shows a gap to the truth oracle.

## Code (branch sfc-ordering)
- `src/hepattn/utils/sfc.py`: Hilbert, Z-order, band and curvature keys. `sfc_field(name)` takes names like `sfc_band0p5`, `sfc_band0p5_sh`, `sfc_band0p5_cp1` and `sfc_hilbert7`.
- `Encoder`: if `x_sort_value` has shape (B, N, K), layer i uses order i % K.
- `MaskFormer.input_sort_field` accepts a list.
- TrackML `data.py`: computes the `sfc_*` input fields and keeps them fp32. Note that all other inputs are cast to half, which makes phi sort ties likely.
- Tests: `tests/utils/test_sfc.py` (9 pass on CPU, 2 GPU flash tests skipped here).
- Study: `studies/sfc/` (events.py, metrics.py, run_*.py, train.py, learn_key.py, figures.py, results/).
- Literature notes: `hilbert/lit/sfc-serialization.md` and `hilbert/lit/learned-ordering-tracking.md`. Closest prior work: HEPTv2 (2606.20437; LSH sorting beats Z/Hilbert, which beat phi) and Mamba+LSH on TrackML (2501.16237).
