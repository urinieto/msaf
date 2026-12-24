#!/usr/bin/env python
"""Example of a new algorithm, which can be used without adding it to MSAF.

The algorithm is only an example: it places a boundary every few beats.
"""
import argparse

import numpy as np

import msaf
from msaf.algorithms import BoundaryMixin, SegmenterInterface


class RegularSegmenter(BoundaryMixin, SegmenterInterface):
    """Segments of the same length.

    `BoundaryMixin` is for the algorithms that find boundaries, and
    `LabelMixin` for the ones that label segments. Use both if it does both.
    """

    # The class is available in MSAF with this identifier
    algo_id = "regular"

    # Default parameters, which are in self.config
    default_config = {"regular_length": 32}

    def processFlat(self):
        """Returns the boundaries (in frame indices) and the labels."""
        # Features, with a row for each frame (i.e., for each beat by default)
        F = self._preprocess()

        # Find the boundaries, which must include the first and last frames
        n_frames = F.shape[0]
        est_idxs = np.arange(0, n_frames - 1, self.config["regular_length"])
        est_idxs = np.append(est_idxs, n_frames - 1)

        # Algorithms with labels must add them here, with one for each segment
        return self._postprocess(est_idxs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("in_path", help="audio file or dataset")
    args = parser.parse_args()
    results = msaf.process(
        args.in_path, boundaries_id="regular", labels_id="fmc2d", n_jobs=2
    )
    print(results)


if __name__ == "__main__":
    main()
