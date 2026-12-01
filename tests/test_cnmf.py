import os
import types

import numpy as np
import numpy.testing as npt
import pytest

from msaf.algorithms.cnmf import Segmenter, config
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
