import os
import types

import numpy as np
import numpy.testing as npt

from msaf.algorithms import foote
from msaf.algorithms.foote.segmenter import compute_gaussian_krnl
from msaf.input_output import FileStruct


def test_compute_gaussian_krnl():
    """Gaussian-tapered checkerboard kernel (uses scipy.signal.windows)."""
    M = 8
    G = compute_gaussian_krnl(M)
    assert G.shape == (M, M)
    npt.assert_allclose(G, G.T)

    # Checkerboard sign pattern: positive diagonal blocks, negative off-diagonal
    h = M // 2
    assert np.all(G[:h, :h] > 0)
    assert np.all(G[h:, h:] > 0)
    assert np.all(G[h:, :h] < 0)
    assert np.all(G[:h, h:] < 0)


def test_odd_kernel():
    """The size of the kernel is made even."""
    bounds = []
    for size in (15, 16):
        S = foote.Segmenter(
            FileStruct(os.path.join("fixtures", "chirp.mp3")),
            features=types.SimpleNamespace(
                features=np.repeat(np.random.default_rng(0).random((2, 12)), 50, axis=0)
            ),
            **{**foote.config, **foote.config_barwise, "M_gaussian": size},
        )
        bounds.append(S.processFlat()[0])
    npt.assert_array_equal(*bounds)
    assert any(abs(bound - 50) <= 2 for bound in bounds[0])
