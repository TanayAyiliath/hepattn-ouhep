import importlib.util
from pathlib import Path

import numpy as np

_p = Path(__file__).resolve().parents[2] / "scripts/analysis/decoder_aim.py"
_spec = importlib.util.spec_from_file_location("decoder_aim", _p)
aim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aim)


def test_even_seeds_give_zero_aim_error():
    # 10 tracks, 4 hits each, consecutive in phi, seeds = first hit -> seeds evenly spaced: stride centre == seed
    n = 40
    phi = np.linspace(-3, 3, n)
    pid = np.repeat(np.arange(1, 11), 4)
    seed = np.zeros(n, bool)
    seed[::4] = True
    e = aim.event_stats(phi, pid, np.arange(1, 11), np.ones(10), seed)
    assert e["n_queries"] == 10
    assert (e["aim_error"] == 0).all()
    assert np.array_equal(e["d_stride"], e["d_seed"])
    s = aim.summarise([e])
    assert s["window_32"]["hits_seen_seed"] > 0.999


def test_cyclic_distance():
    assert aim.cyc(np.array([-1, 99, 50]), 100).tolist() == [1, 1, 50]
