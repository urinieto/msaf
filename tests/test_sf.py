import numpy as np
import numpy.testing as npt

from msaf.algorithms.sf import config
from msaf.algorithms.sf import segmenter as sf


def test_average_frames():
    F = np.arange(20, dtype=float).reshape(10, 2)
    times = np.arange(10) * 0.05
    F2, times2, hop = sf.average_frames(F, times, 0.1)
    npt.assert_allclose(F2, (F[0::2] + F[1::2]) / 2)
    npt.assert_allclose(times2, times[::2])
    npt.assert_allclose(hop, 0.1)


def test_embedded_space():
    X = np.arange(5, dtype=float)[:, None]
    # Each frame with its previous one, from the second frame on
    npt.assert_array_equal(sf.embedded_space(X, 2), [[1, 0], [2, 1], [3, 2], [4, 3]])


def test_circular_time_lag():
    R = np.random.default_rng(0).random((7, 7)) > 0.5
    L = sf.circular_time_lag(R)
    for i in range(7):
        for j in range(7):
            assert L[i, j] == R[(i + j) % 7, j]


def test_pick_peaks():
    nc = np.array([0, 0.5, 0.2, 0.3, 1.0, 0.1, 0.02, 0.04, 0.01])
    # 0.3 is not the maximum of its window, and 0.04 is below the threshold
    npt.assert_array_equal(sf.pick_peaks(nc, 0.05, 1), [1, 4])
    npt.assert_array_equal(sf.pick_peaks(nc, 0.05, 3), [4])


def test_segment_aba():
    """Finds the changes of a synthetic A-B-A-B track."""
    hop = config["sf_hop"]
    rng = np.random.default_rng(0)
    n = int(40 / hop)  # Sections of 40 seconds
    labels = np.repeat([0, 1, 0, 1], n)
    # Each section repeats its own sequence of chords
    chords = rng.random((2, 8, 12))
    F = chords[labels, (np.arange(len(labels)) // int(1 / hop)) % 8]
    F += 0.1 * rng.random(F.shape)
    bounds = sf.segment(F, hop, config)
    for b in (n, 2 * n, 3 * n):
        assert np.min(np.abs(bounds - b)) * hop <= 3
