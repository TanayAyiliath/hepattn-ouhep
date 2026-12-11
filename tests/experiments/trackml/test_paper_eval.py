"""Unit tests of the paper metric definitions as run through paper_eval.py (upstream evaluator + our adapter).

Synthetic event: raw parquet (pre-filter hits + particles) in a temp dir, and an eval-h5-like event group built in
memory (h5py core driver) in our PredictionWriter layout.
"""

import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[3] / "src/hepattn/experiments/trackml/eval"))
import paper_eval  # noqa: E402
import paper_track_evaluate as pte  # noqa: E402

EID = 7


def _parts_row(pid, pt, eta):
    pz = pt * np.sinh(eta)
    return {"particle_id": pid, "px": pt, "py": 0.0, "pz": pz, "vz": 0.0, "q": 1}


def make_event(tmp_path, prefilter_pids, kept, particles, tracks, probs):
    """prefilter_pids: particle id per raw pixel hit; kept: bool per raw hit (filter decision);
    particles: list of (pid, pt, eta); tracks: list of lists of raw-hit indices (must be kept hits); probs: track probs."""
    d = tmp_path / "data"
    d.mkdir(exist_ok=True)
    pd.DataFrame({"particle_id": prefilter_pids, "volume_id": 8}).to_parquet(d / f"event{EID:09d}-hits.parquet")
    pd.DataFrame([_parts_row(*p) for p in particles]).to_parquet(d / f"event{EID:09d}-parts.parquet")
    kept = np.asarray(kept, bool)
    post_pids = np.asarray(prefilter_pids)[kept]
    raw_to_post = -np.ones(len(kept), int)
    raw_to_post[kept] = np.arange(kept.sum())
    npad = 2  # padded hit slots, as our h5 has
    nh = len(post_pids) + npad
    nq = len(tracks) + 1  # + one invalid query
    m = np.zeros((nq, nh), bool)
    for i, t in enumerate(tracks):
        m[i, raw_to_post[t]] = True
    m[-1, :3] = True  # invalid query (prob 0.1) must be ignored
    prob = np.array([*probs, 0.1], np.float32)
    f = h5py.File(tmp_path / "e.h5", "w", driver="core", backing_store=False)
    g = f.create_group(str(EID))
    g["targets/hit_valid"] = np.r_[np.ones(len(post_pids), bool), np.zeros(npad, bool)][None]
    g["targets/hit_particle_id"] = np.r_[post_pids, np.zeros(npad, int)][None]
    g["preds/final/track_valid/track_valid_prob"] = prob[None]
    g["preds/final/track_hit_valid/track_hit_valid"] = m[None]
    g["preds/final/track_iou/query_iou"] = np.ones((1, nq), np.float32)
    up = sorted({p for p in post_pids if p > 0})
    g["targets/particle_valid"] = np.ones((1, len(up)), bool)
    for k, v in (("particle_id", up), ("particle_pt", [1.0] * len(up)), ("particle_eta", [0.0] * len(up)), ("particle_phi", [0.0] * len(up))):
        g[f"targets/{k}"] = np.asarray(v)[None]
    return f, d


def run(f, d):
    grp = paper_eval.our_event_to_paper_group(f[str(EID)], 0.5)
    cfg = {"test_dir": str(d), "hit_volume_ids": [7, 8, 9], "particle_min_pt": 0.6, "particle_max_abs_eta": 4.0, "particle_min_num_hits": 3,
           "event_max_num_particles": 4000}
    tracks, parts = pte._load_old_event(grp, event_id=f"event_{EID}", eta_cut=4.0, track_valid_threshold=0.5, iou_threshold=0.0,  # noqa: SLF001
                                        truth_reference_mode="pre_filter", prefilter_data_config=cfg, prefilter_key_mode=None)
    parts["reconstructable"] = parts["reconstructable_no_pt"] & (parts["particle_pt"] > 0.6)
    return pte.summarize_results(tracks, parts)


# raw hits: particle 1 -> hits 0-3, particle 2 -> hits 4-6, noise (0) -> hit 7, particle 3 (pT 0.5) -> hits 8-10
PIDS = [1, 1, 1, 1, 2, 2, 2, 0, 3, 3, 3]
PARTS = [(1, 1.0, 0.5), (2, 2.0, 3.5), (3, 0.5, 0.0)]


def test_perfect(tmp_path):
    f, d = make_event(tmp_path, PIDS, [True] * 11, PARTS, [[0, 1, 2, 3], [4, 5, 6]], [0.9, 0.9])
    s = run(f, d)
    assert s.n_reconstructable_particles == 2  # particle 3 fails pT > 0.6; particle 2 at eta 3.5 passes |eta| < 4
    assert s.dm_efficiency == 1.0 and s.perfect_efficiency == 1.0 and s.fake_rate == 0.0


def test_filter_loss_counts_against_recall(tmp_path):
    kept = [True, True, True, False] + [False] * 3 + [True] * 4  # filter drops 1 hit of p1 and all of p2
    f, d = make_event(tmp_path, PIDS, kept, PARTS, [[0, 1, 2]], [0.9])
    s = run(f, d)
    assert s.n_reconstructable_particles == 2  # p2 stays in the denominator (pre-filter truth)
    assert s.dm_efficiency == 0.5  # p1: recall 3/4 > 0.5 -> DM; p2 lost by the filter
    assert s.perfect_efficiency == 0.0  # p1 track lacks the filtered hit -> not perfect


def test_same_majority_duplicate_is_fake(tmp_path):
    f, d = make_event(tmp_path, PIDS, [True] * 11, PARTS, [[0, 1, 2, 3], [0, 1, 2], [4, 5, 6]], [0.9, 0.9, 0.9])
    s = run(f, d)
    assert s.dm_efficiency == 1.0
    assert s.fake_rate == pytest.approx(1 / 3)  # second p1 track counts as fake


def test_identical_duplicate_excluded(tmp_path):
    f, d = make_event(tmp_path, PIDS, [True] * 11, PARTS, [[0, 1, 2, 3], [0, 1, 2, 3], [4, 5, 6]], [0.9, 0.9, 0.9])
    s = run(f, d)
    assert s.n_valid_tracks == 3 and s.n_included_tracks == 2  # byte-identical mask dropped from the metrics
    assert s.fake_rate == 0.0 and s.dm_efficiency == 1.0


def test_extra_hit_breaks_perfect_not_dm(tmp_path):
    f, d = make_event(tmp_path, PIDS, [True] * 11, PARTS, [[0, 1, 2, 3, 7], [4, 5, 6]], [0.9, 0.9])
    s = run(f, d)
    assert s.dm_efficiency == 1.0 and s.perfect_efficiency == 0.5 and s.fake_rate == 0.0


def test_short_and_low_prob_tracks_ignored(tmp_path):
    f, d = make_event(tmp_path, PIDS, [True] * 11, PARTS, [[0, 1], [4, 5, 6]], [0.9, 0.4])
    s = run(f, d)
    assert s.n_valid_tracks == 0 and s.dm_efficiency == 0.0
