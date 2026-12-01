"""Constrained Clustering segmenter."""
import numpy as np

from msaf.algorithms.interface import SegmenterInterface

from . import main


class Segmenter(SegmenterInterface):
    """This script identifies the structure of a given track using the
    Constrained Clustering method described in:

    Levy, M., & Sandler, M. (2008). Structural Segmentation of Musical Audio
    by Constrained Clustering. IEEE Transactions on Audio, Speech, and
    Language Processing, 16(2), 318-326.

    The frames are labeled with the states of an HMM, and the histograms of
    these states around each frame are clustered into segment types, with a
    minimum segment length.

    Since it's based on timbre, it works best with the ``cqt`` or ``mfcc``
    features.
    """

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
