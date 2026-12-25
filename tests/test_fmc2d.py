import numpy as np
from pytest import mark, raises

from msaf.algorithms import fmc2d
from msaf.algorithms.fmc2d.segmenter import (
    compute_similarity,
    feat_segments_to_2dfmc_max,
)
from msaf.algorithms.fmc2d.xmeans import XMeans


def test_get_feat_segments():
    F = np.random.random((100, 10))
    bound_idxs = np.array([0, 10, 40, 70])
    feat_segments = fmc2d.get_feat_segments(F, bound_idxs)
    assert len(feat_segments) == len(bound_idxs) - 1


def test_get_feat_segments_outbounds_down():
    F = np.random.random((100, 10))
    bound_idxs = np.array([-10, 10, 40, 70])
    with raises(AssertionError):
        fmc2d.get_feat_segments(F, bound_idxs)


def test_get_feat_segments_outbounds_up():
    F = np.random.random((100, 10))
    bound_idxs = np.array([0, 10, 40, 70, 120])
    with raises(AssertionError):
        fmc2d.get_feat_segments(F, bound_idxs)


def test_get_feat_segments_empty():
    F = np.random.random((100, 10))
    bound_idxs = np.array([])
    with raises(AssertionError):
        fmc2d.get_feat_segments(F, bound_idxs)


def _repeated_segments():
    """Features of an A-B-A-B track, and its boundaries."""
    rng = np.random.default_rng(0)
    A, B = rng.random((2, 30, 12))
    F = np.concatenate([A, B, A, B, A[:1]])
    return F, np.array([0, 30, 60, 90, 120])


def test_compute_similarity():
    np.random.seed(0)
    labels = compute_similarity(*_repeated_segments(), k=2)
    assert labels[0] == labels[2] != labels[1] == labels[3]


def test_more_labels_than_segments():
    labels = compute_similarity(*_repeated_segments(), k=20)
    assert len(labels) == 4


def test_compute_similarity_xmeans():
    """The number of labels is estimated."""
    np.random.seed(0)
    labels = compute_similarity(*_repeated_segments(), xmeans=True)
    assert labels[0] == labels[2] and labels[1] == labels[3]


def test_no_segments():
    F, _ = _repeated_segments()
    assert len(feat_segments_to_2dfmc_max([])) == 0
    assert len(compute_similarity(F, np.array([3]))) == 0


@mark.parametrize("n, max_k", [(300, 12), (5, 5), (2, 2)])
def test_estimate_k(n, max_k):
    """The number of clusters is within the limits, also with few points."""
    np.random.seed(0)
    X = np.random.default_rng(0).normal(size=(n, 2))
    X[::2] += 20
    assert 2 <= XMeans(X).estimate_K_knee() <= max_k


def test_bic_prefers_the_right_clusters():
    np.random.seed(0)
    X = np.random.default_rng(0).normal(size=(200, 2))
    X[::2] += 30
    xmeans = XMeans(X)
    bics = [xmeans.compute_bic(X, *xmeans.run_kmeans(X, k), K=k, R=200) for k in (1, 2)]
    assert bics[1] > bics[0]
