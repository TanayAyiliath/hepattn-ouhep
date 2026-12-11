"""Paper metrics (Duckett, Van Stroud et al., arXiv 2606.17631) on our PredictionWriter eval h5.

The metric code is upstream's, used unchanged: paper_track_evaluate.py is a verbatim copy of the paper branch's
track_evaluate.py (pippa/hepattn-dq-gcp @ 454d879). Upstream reads an "old paper-format" h5 (event_i/{truth,hits,parts,
preds}); this adapter builds the same per-event structure (nested dicts of numpy arrays, which `_load_old_event` indexes
exactly like h5py groups) from our layout, then runs upstream's `_load_old_event` + `summarize_results` as
upstream's `evaluate_file` does.

Definitions (upstream, truth_reference_mode="pre_filter" = combined filter + tracking):
 - reconstructable particle: >= 3 hits in hit_volume_ids BEFORE the hit filter, pT > pt_cut, |eta| < eta_cut
   (strict inequalities, as the data loader). The particle list is read from the raw parquet, so particles whose hits
   the filter removed stay in the denominator.
 - track: track_valid_prob >= 0.5 (and query_iou >= iou_threshold if > 0) and >= 3 predicted hits.
 - per track: majority particle; precision = matched / predicted hits, recall = matched / pre-filter hits of that particle.
   DM: precision > 0.5 and recall > 0.5; perfect: precision == 1 and recall == 1; LHC: precision > 0.75.
 - duplicates: tracks with a byte-identical hit mask to an earlier track are dropped from the metrics (neither
   efficient nor fake); among the remaining tracks with the same majority particle only the first DM-passing one
   counts as efficient, the others count as not-DM -> fakes ("same-majority duplicates count as fakes").
 - eff_DM = mean over reconstructable particles; fake = fraction of included tracks that are not DM-efficient.

    python paper_eval.py --track EVAL.h5 --data-dir DIR [DIR ...] [--pt 0.6] [--eta 4.0] [--max-particles 4000]
                         [--volumes 7 8 9] [--json OUT.json] [--events N]
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import paper_track_evaluate as pte  # noqa: E402


def our_event_to_paper_group(g: h5py.Group, track_valid_threshold: float) -> dict:
    """Our PredictionWriter event group -> upstream old-format event group (dict). Hit axis = valid (post-filter) hits.
    Tracks below the validity threshold are dropped before building the masks (upstream drops them as well, in
    `valid_tracks`; dropping early keeps memory low and does not change the order of the remaining tracks)."""
    hv = g["targets/hit_valid"][0].astype(bool)
    hit_pid = g["targets/hit_particle_id"][0][hv].astype(np.int64)
    prob = g["preds/final/track_valid/track_valid_prob"][0].astype(np.float32)
    keep = np.flatnonzero(np.isfinite(prob) & (prob >= track_valid_threshold))
    masks = g["preds/final/track_hit_valid/track_hit_valid"][0][keep][:, hv]
    preds = {"masks": masks, "track_valid_prob": prob[keep], "class_preds": np.stack([prob[keep], 1 - prob[keep]], -1)}
    if "preds/final/track_iou/query_iou" in g:
        preds["query_iou"] = g["preds/final/track_iou/query_iou"][0][keep].astype(np.float32)
    pv = g["targets/particle_valid"][0].astype(bool)
    parts = {"pids": g["targets/particle_id"][0][pv], "pts": g["targets/particle_pt"][0][pv], "etas": g["targets/particle_eta"][0][pv],
             "phis": g["targets/particle_phi"][0][pv], "vzs": np.full(int(pv.sum()), np.nan, np.float32)}
    return {"truth": {"particle_id": hit_pid}, "hits": {"pids": hit_pid}, "parts": parts, "preds": preds}


def evaluate(track_h5, data_dirs, pt_cut=0.6, eta_cut=4.0, max_particles=4000, volumes=(7, 8, 9), track_valid_threshold=0.5,
             iou_threshold=0.0, num_events=None, events=None):
    """Upstream evaluate_file, with the event groups built by our_event_to_paper_group (one data dir per event)."""
    tl, pl = [], []
    with h5py.File(track_h5, "r") as f:
        keys = sorted(f.keys(), key=int)
        if events is not None:
            keys = [k for k in keys if int(k) in set(events)]
        if num_events:
            keys = keys[:num_events]
        for k in keys:
            d = next((str(dd) for dd in data_dirs if (Path(dd) / f"event{int(k):09d}-parts.parquet").exists()), None)
            if d is None:
                raise FileNotFoundError(f"event {k} not in {data_dirs}")
            cfg = {"test_dir": d, "hit_volume_ids": list(volumes), "particle_min_pt": pt_cut, "particle_max_abs_eta": eta_cut,
                   "particle_min_num_hits": 3, "event_max_num_particles": max_particles, "strict_max_objects": False}
            grp = our_event_to_paper_group(f[k], track_valid_threshold)
            tracks, parts = pte._load_old_event(grp, event_id=f"event_{int(k)}", eta_cut=eta_cut, track_valid_threshold=track_valid_threshold,  # noqa: SLF001
                                                iou_threshold=iou_threshold, truth_reference_mode="pre_filter", prefilter_data_config=cfg,
                                                prefilter_key_mode=None)
            parts["reconstructable"] = parts["reconstructable_no_pt"] & (parts["particle_pt"] > pt_cut)
            tl.append(tracks); pl.append(parts)
    tracks = pd.concat(tl, ignore_index=True) if tl else pd.DataFrame()
    parts = pd.concat(pl, ignore_index=True) if pl else pd.DataFrame()
    return tracks, parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True)
    ap.add_argument("--data-dir", nargs="+", required=True)
    ap.add_argument("--pt", type=float, default=0.6)
    ap.add_argument("--eta", type=float, default=4.0)
    ap.add_argument("--max-particles", type=int, default=4000)
    ap.add_argument("--volumes", type=int, nargs="+", default=[7, 8, 9])
    ap.add_argument("--events", type=int, default=None)
    ap.add_argument("--event-list", help="file with event IDs to score (e.g. splits/val.txt)")
    ap.add_argument("--json")
    a = ap.parse_args()
    ev = [int(x) for x in open(a.event_list).read().split()] if a.event_list else None
    tracks, parts = evaluate(a.track, a.data_dir, a.pt, a.eta, a.max_particles, a.volumes, num_events=a.events, events=ev)
    s = pte.summarize_results(tracks, parts)
    print(pte.format_summary(s, fname=a.track, eta_cut=a.eta, pt_cut=a.pt, track_valid_threshold=0.5, iou_threshold=0.0))
    if a.json:
        out = dict(s.__dict__)
        out.update(track=a.track, pt_cut=a.pt, eta_cut=a.eta, max_particles=a.max_particles, volumes=a.volumes,
                   definition="upstream paper track_evaluate (pippa/hepattn-dq-gcp 454d879), pre_filter truth")
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
