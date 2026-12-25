"""Shift-Invariant Probabilistic Latent Component Analysis segmenter."""
import numpy as np

from msaf.algorithms.interface import BoundaryMixin, LabelMixin, SegmenterInterface

from . import main
from .config import config, config_barwise


class Segmenter(BoundaryMixin, LabelMixin, SegmenterInterface):
    """This script identifies the structure of a given track using
    Shift-Invariant Probabilistic Latent Component Analysis, as described in:

    Weiss, R. J., & Bello, J. P. (2011). Unsupervised Discovery of Temporal
    Structure in Music. IEEE Journal of Selected Topics in Signal Processing,
    5(6), 1240-1251.

    The features (chroma by default) are decomposed into a few repeated
    patterns, and each frame is labeled with the pattern that explains it the
    most.
    """

    algo_id = "siplca"
    default_config = config
    barwise_config = config_barwise

    def processFlat(self):
        """Main process.

        Returns
        -------
        est_idxs : np.array(N)
            Estimated indices for the segment boundaries in frames.
        est_labels : np.array(N-1)
            Estimated labels for the segments.
        """
        F = self._preprocess()
        rng = np.random.default_rng(np.random.randint(2**31))
        est_idxs, est_labels = main.segment(F, self.config, rng=rng)
        assert est_idxs[0] == 0 and est_idxs[-1] == F.shape[0] - 1
        return self._postprocess(est_idxs, est_labels)
