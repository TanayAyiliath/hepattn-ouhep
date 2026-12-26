"""Decoder aim: how many of its own track's hits a local (LSCA-style) decoder window can see.

Next-steps report Section 4.1, on REAL filtered events (CPU only, no model, no GPU).
LSCA (paper config tracking-lca-eta4-600.yaml: Sorter on phi, local_strided_attn, window 128) centres query i at
round(i * N_hits / N_queries) in the phi-sorted hit list (decoder.py). The proposal centres it on its own seed hit,
whose phi position is already known (selected_indices, ascending = phi order after the Sorter).

Truth seeds: one query per reconstructable particle, seeded on its first (innermost) hit, i.e. a perfect query_init.
Real seeds add fakes and misses: this is an upper bound on what centring can buy.

Usage (OSCER, pixi env, any CPU node):
  python scripts/analysis/decoder_aim.py --dir <data_pix_ext/test> --hit-eval <F4x test_eval.h5> --num-events 200 \
      --out aim_test200.json
"""

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hepattn.experiments.trackml.data import TrackMLDataset

WINDOWS = (32, 64, 128, 256, 512)
PT_BINS = (0.6, 1.0, 3.0, 10.0, np.inf)


def cyc(a, n):
    a = np.abs(a) % n
    return np.minimum(a, n - a)


def event_stats(phi, hit_pid, part_pid, part_pt, seed_mask):
    n = len(phi)
    pos = np.empty(n, dtype=np.int64)
    pos[np.argsort(phi.astype(np.float32), kind="stable")] = np.arange(n)  # same stable fp32 rule as the encoders

    valid_pids = set(part_pid.tolist())
    seed_idx = np.nonzero(seed_mask)[0]
    seed_idx = seed_idx[np.isin(hit_pid[seed_idx], list(valid_pids))]
    seed_pos = pos[seed_idx]
    o = np.argsort(seed_pos, kind="stable")
    seed_idx, seed_pos = seed_idx[o], seed_pos[o]  # query order = phi order of the seeds
    nq = len(seed_idx)
    stride_ctr = np.round(np.arange(nq) * (n / max(nq, 1))).astype(np.int64)

    pid_to_q = dict(zip(hit_pid[seed_idx].tolist(), range(nq), strict=True))
    on = np.array([p in pid_to_q for p in hit_pid.tolist()])
    q = np.array([pid_to_q[p] for p in hit_pid[on].tolist()], dtype=np.int64)
    hp = pos[on]
    d_stride = cyc(hp - stride_ctr[q], n)
    d_seed = cyc(hp - seed_pos[q], n)
    pt_of = dict(zip(part_pid.tolist(), part_pt.tolist(), strict=True))
    hit_pt = np.array([pt_of[p] for p in hit_pid[on].tolist()])
    return {
        "n_hits": n,
        "n_queries": nq,
        "aim_error": cyc(seed_pos - stride_ctr, n),
        "d_stride": d_stride,
        "d_seed": d_seed,
        "q": q,
        "hit_pt": hit_pt,
    }


def summarise(evs):
    out = {
        "events": len(evs),
        "hits_median": float(np.median([e["n_hits"] for e in evs])),
        "queries_median": float(np.median([e["n_queries"] for e in evs])),
    }
    aim = np.concatenate([e["aim_error"] for e in evs])
    out["aim_error_median"] = float(np.median(aim))
    out["aim_error_q90"] = float(np.quantile(aim, 0.9))
    for w in WINDOWS:
        h = w // 2
        hs = np.concatenate([e["d_stride"] <= h for e in evs])
        hc = np.concatenate([e["d_seed"] <= h for e in evs])
        whole_s, whole_c = [], []
        for e in evs:
            ts = np.bincount(e["q"], weights=(e["d_stride"] > h), minlength=e["n_queries"]) == 0
            tc = np.bincount(e["q"], weights=(e["d_seed"] > h), minlength=e["n_queries"]) == 0
            whole_s.append(ts)
            whole_c.append(tc)
        row = {
            "hits_seen_stride": float(hs.mean()),
            "hits_seen_seed": float(hc.mean()),
            "whole_track_stride": float(np.concatenate(whole_s).mean()),
            "whole_track_seed": float(np.concatenate(whole_c).mean()),
        }
        pt = np.concatenate([e["hit_pt"] for e in evs])
        for lo, hi in pairwise(PT_BINS):
            m = (pt >= lo) & (pt < hi)
            if m.any():
                row[f"hits_seen_seed_pt{lo:g}-{hi:g}"] = float(hc[m].mean())
                row[f"hits_seen_stride_pt{lo:g}-{hi:g}"] = float(hs[m].mean())
        out[f"window_{w}"] = row
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--hit-eval", default=None, help="hit filter eval h5 (F4x); omit = no filter")
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--num-events", type=int, default=200)
    ap.add_argument("--min-pt", type=float, default=0.6)
    ap.add_argument("--max-abs-eta", type=float, default=4.0)
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--volumes", type=int, nargs="+", default=[7, 8, 9])
    ap.add_argument("--out", default="decoder_aim.json")
    a = ap.parse_args(argv)

    ds = TrackMLDataset(
        dirpath=a.dir,
        inputs={"hit": ["phi"]},
        targets={"hit": ["is_first"], "particle": ["pt"]},
        num_events=a.num_events,
        hit_volume_ids=a.volumes,
        particle_min_pt=a.min_pt,
        particle_max_abs_eta=a.max_abs_eta,
        particle_min_num_hits=a.min_hits,
        event_max_num_particles=100000,
        hit_eval_path=a.hit_eval,
        hit_filter_threshold=a.threshold,
        input_dtype="float32",
    )
    evs = []
    for i in range(len(ds)):
        inputs, targets = ds[i]
        pv = targets["particle_valid"][0].numpy()
        evs.append(
            event_stats(
                phi=inputs["hit_phi"][0].numpy(),
                hit_pid=targets["hit_particle_id"][0].numpy(),
                part_pid=targets["particle_id"][0].numpy()[pv],
                part_pt=targets["particle_pt"][0].numpy()[pv],
                seed_mask=targets["hit_is_first"][0].numpy().astype(bool),
            )
        )
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(ds)} events", flush=True)
    res = summarise(evs)
    res["args"] = vars(a)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"hits {res['hits_median']:.0f}  queries {res['queries_median']:.0f}", end="  ")
    print(f"aim error median {res['aim_error_median']:.0f} q90 {res['aim_error_q90']:.0f}")
    print("window  hits seen: stride / seed   whole tracks: stride / seed")
    for w in WINDOWS:
        r = res[f"window_{w}"]
        print(f"{w:6d}  {r['hits_seen_stride']:.3f} / {r['hits_seen_seed']:.3f}        {r['whole_track_stride']:.3f} / {r['whole_track_seed']:.3f}")


if __name__ == "__main__":
    main()
