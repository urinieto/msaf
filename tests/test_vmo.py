import numpy as np
import scipy.ndimage

from msaf.algorithms.vmo import config
from msaf.algorithms.vmo.main import scluster_segment


def _synthetic_features(n=400, d=12, seed=0):
    """Beat-synchronous features with an A-B-A structure."""
    rng = np.random.default_rng(seed)
    labels = np.repeat([0, 1, 0], [n * 3 // 8, n // 4, n - n * 5 // 8])
    centers = rng.normal(size=(2, d)) * 3
    noise = scipy.ndimage.uniform_filter1d(rng.normal(size=(n, d)), 5, axis=0)
    C = centers[labels] + noise
    return C - C.min()


def test_segments_from_laplacian():
    """The segments come from the eigenvectors of the Laplacian, not of the
    connectivity matrix, which put a boundary on almost every frame."""
    np.random.seed(0)
    features = _synthetic_features()
    bounds, labels, _ = scluster_segment(features, dict(config, hier=False))
    # A boundary per cluster change, with vmo_k clusters
    assert len(bounds) <= 2 * config["vmo_k"]
    assert len(labels) == len(bounds) - 1
