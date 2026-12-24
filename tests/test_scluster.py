import librosa
import numpy as np
import numpy.testing as npt
import pytest
import scipy.ndimage

from msaf.algorithms.scluster import config
from msaf.algorithms.scluster.main2 import (
    compute_laplacian,
    do_segmentation,
    merge_short_segments,
    num_types,
    spectral_decomposition,
)


def _synthetic_features(n=400, d=12, seed=0):
    """Beat-synchronous features with an A-B-A structure (from issue #168)."""
    rng = np.random.default_rng(seed)
    labels = np.repeat([0, 1, 0], [n * 3 // 8, n // 4, n - n * 5 // 8])
    centers = rng.normal(size=(2, d)) * 3
    noise = scipy.ndimage.uniform_filter1d(rng.normal(size=(n, d)), 5, axis=0)
    C = centers[labels] + noise
    return (C - C.min()).T


def test_spectral_decomposition_of_asymmetric_laplacian():
    """The time-lag filter makes L asymmetric, so eigh would be wrong (#168)."""
    C = _synthetic_features()
    L = compute_laplacian(C, C, config)
    assert np.abs(L - L.T).max() > 1e-3  # the case this test is about

    evals, evecs = spectral_decomposition(L)
    assert np.isrealobj(evals) and np.isrealobj(evecs)
    assert np.all(np.diff(evals) >= 0)
    npt.assert_allclose(evals[0], 0, atol=1e-10)

    # The leading eigenpairs used for clustering are true eigenpairs of L
    k = config["num_layers"]
    npt.assert_allclose(L @ evecs[:, :k], evecs[:, :k] * evals[:k], atol=1e-10)


def test_recurrence_neighbors(monkeypatch):
    """The recurrence matrix links 1 + ceil(2 log2(n)) neighbors, as in the
    original implementation, instead of librosa's 2 sqrt(n) (#53)."""
    import librosa

    from msaf.algorithms.scluster.main2 import num_neighbors

    assert [num_neighbors(n) for n in (200, 443, 1300)] == [17, 19, 22]

    calls = []
    recurrence_matrix = librosa.segment.recurrence_matrix

    def spy(*args, **kwargs):
        calls.append(kwargs.get("k"))
        return recurrence_matrix(*args, **kwargs)

    monkeypatch.setattr(librosa.segment, "recurrence_matrix", spy)
    C = _synthetic_features()
    compute_laplacian(C, C, config)
    assert calls == [num_neighbors(C.shape[1])]


def test_short_track():
    """Tracks of a few seconds have too few frames for the default width of
    the recurrence matrix."""
    n = 11  # Just above msaf.config.minimum_frames
    rng = np.random.default_rng(0)
    C, M = rng.random((12, n)), rng.random((14, n))
    idxs, labels, _ = do_segmentation(C, M, dict(config, hier=False), dur=5.0)
    assert idxs[0] == 0 and idxs[-1] == n - 1
    idxs, labels, _ = do_segmentation(C, M, dict(config, hier=True))
    assert all(level[0] == 0 and level[-1] == n - 1 for level in idxs)


@pytest.mark.parametrize(
    "dur,expected", [(5, 2), (90, 3), (150, 4), (210, 5), (340, 8), (3600, 8)]
)
def test_num_types(dur, expected):
    """Longer tracks have more segment types, up to a maximum."""
    assert (
        num_types(dur, config["scluster_k_dur"], config["scluster_max_k"]) == expected
    )


@pytest.mark.parametrize(
    "seg_ids,min_len,expected",
    [
        # A short segment takes the label of its longest neighbor
        ([0, 0, 0, 1, 0, 0, 0, 2, 2, 2], 2, [0, 0, 0, 0, 0, 0, 0, 2, 2, 2]),
        ([0, 0, 0, 0, 1, 2, 2], 2, [0, 0, 0, 0, 0, 2, 2]),
        # At the start and at the end
        ([1, 0, 0, 0], 2, [0, 0, 0, 0]),
        ([0, 0, 0, 1], 2, [0, 0, 0, 0]),
        # Nothing to merge
        ([0, 0, 1, 1], 2, [0, 0, 1, 1]),
        ([0, 1, 0, 1], 1, [0, 1, 0, 1]),
        # Shorter than the minimum, but the only segment
        ([0, 0], 8, [0, 0]),
    ],
)
def test_merge_short_segments(seg_ids, min_len, expected):
    original = list(seg_ids)
    np.testing.assert_array_equal(merge_short_segments(seg_ids, min_len), expected)
    assert seg_ids == original  # Not in place


def test_min_seg_only_without_bounds():
    """The given boundaries are kept, even with short segments."""
    rng = np.random.default_rng(0)
    C, M = rng.random((12, 60)), rng.random((14, 60))
    cfg = dict(config, hier=False, scluster_k=4)
    idxs, _, _ = do_segmentation(C, M, cfg)
    assert np.all(np.diff(idxs[:-1]) >= config["scluster_min_seg"])
    bounds = np.array([0, 3, 20, 22, 40])
    idxs, labels, _ = do_segmentation(C, M, cfg, in_bound_idxs=bounds)
    np.testing.assert_array_equal(idxs[:-1], bounds)
    assert len(labels) == len(bounds)


def test_laplacian_without_repetitions(monkeypatch):
    """If the filter removes all the repetitions, the graph only has the path,
    instead of being empty (or having NaNs)."""
    rng = np.random.RandomState(0)
    A_rep, A_loc = rng.rand(12, 60), rng.rand(14, 60)
    monkeypatch.setattr(
        librosa.segment,
        "recurrence_matrix",
        lambda data, **kwargs: np.zeros((data.shape[1], data.shape[1])),
    )
    L = compute_laplacian(A_rep, A_loc, config)
    assert np.all(np.isfinite(L))
    # All the consecutive frames are linked, and nothing else
    assert np.all(np.diag(L, k=1) < 0)
    assert np.count_nonzero(np.triu(L, k=2)) == 0
