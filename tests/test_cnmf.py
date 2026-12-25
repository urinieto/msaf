import os
import types

import numpy as np
import numpy.testing as npt
import pytest

from msaf.algorithms.cnmf import Segmenter, config
from msaf.algorithms.cnmf.segmenter import cnmf, compute_labels, get_norm_type
from msaf.input_output import FileStruct


@pytest.mark.parametrize("in_bound_idxs", [None, np.array([0, 4, 9, 14])])
def test_short_track(in_bound_idxs):
    """Tracks with fewer frames than the median filter (`h`) are a single
    segment, or keep the given boundaries."""
    n = config["h"] - 5
    F = np.random.default_rng(0).random((n, 12))
    S = Segmenter(
        FileStruct(os.path.join("fixtures", "chirp.mp3")),
        in_bound_idxs=in_bound_idxs,
        features=types.SimpleNamespace(features=F),
        **config,
    )
    est_idxs, est_labels = S.processFlat()
    expected = [0, n - 1] if in_bound_idxs is None else in_bound_idxs
    npt.assert_array_equal(est_idxs, expected)
    assert len(est_labels) == len(est_idxs) - 1


@pytest.mark.parametrize(
    "norm_feats,feature,expected",
    [
        ("auto", "pcp", "log"),
        ("auto", "tonnetz", "log"),
        ("auto", "mfcc", np.inf),
        ("auto", "cqt", np.inf),
        # Given explicitly
        ("min_max", "pcp", "min_max"),
        (np.inf, "pcp", np.inf),
        (None, "pcp", None),
    ],
)
def test_get_norm_type(norm_feats, feature, expected):
    assert get_norm_type(norm_feats, feature) == expected


def test_reproducible():
    """With the same seed, the results are the same."""
    X = np.random.RandomState(0).rand(12, 80)
    factors = []
    for _ in range(3):
        np.random.seed(123)
        factors.append(cnmf(X, 4, niter=20))
    for F, G in factors[1:]:
        npt.assert_array_equal(F, factors[0][0])
        npt.assert_array_equal(G, factors[0][1])


def test_labels_of_a_repeated_section():
    """Same label for the same section, and a new one for the empty segments."""
    np.random.seed(0)
    A, B = np.eye(12)[[0, 5]]
    X = np.repeat([A, B, A], 40, axis=0) + np.random.random((120, 12)) * 0.01
    labels = compute_labels(X.T, 2, 9, [0, 40, 80, 80, 119])
    assert labels[0] == labels[3] != labels[1]
    assert labels[2] == max(labels)
    assert len(labels) == 4
