"""Interface for all the algorithms in MSAF.

An algorithm is a class that inherits from `SegmenterInterface`, and from the
mixins of the tasks that it can do. It's available in MSAF (e.g., in
`msaf.process`) with its `algo_id` as soon as the class is defined.
"""
import logging

import numpy as np

import msaf.utils as U
from msaf.exceptions import WrongAlgorithmID

# All the available algorithms: the class of each identifier
algorithms_registry = {}


class BoundaryMixin:
    """For the algorithms that find the segment boundaries."""


class LabelMixin:
    """For the algorithms that label the segments, given their boundaries in
    `in_bound_idxs`."""


class HierarchicalMixin:
    """For the algorithms that can compute multiple layers of segments, which
    must also implement `processHierarchical`."""

    def processHierarchical(self):
        """Main process to obtain the hierarchical segmentation of a given
        track.

        Returns
        -------
        est_idxs : list
            List with the boundaries of each layer (see `processFlat`).
        est_labels : list
            List with the labels of each layer.
        """
        raise NotImplementedError


class SegmenterInterface:
    """This is the base class of all the algorithms in MSAF.

    The algorithms must also inherit from `BoundaryMixin`, `LabelMixin`, or
    both, and implement `processFlat`. If they can also compute hierarchical
    segmentations, they must inherit from `HierarchicalMixin`, and implement
    `processHierarchical`.

    They must have the following class attributes:

    - `algo_id`: the identifier of the algorithm. Without it, the class isn't
      available as an algorithm (e.g., a base class of several ones).
    - `default_config`: dictionary with the default parameters. When running,
      they're in `self.config`, with the ones that the user changed.
    - `barwise_config`: optional dictionary with the parameters that change
      with the barwise features.
    - `default_barwise`: optional, whether to use the barwise features by
      default (only for the boundary algorithms).
    - `aliases`: optional, other identifiers of the same algorithm.

    `_preprocess` returns the features, and `_postprocess` must be called with
    the results, to make sure that they're correct.
    """

    algo_id = None
    default_config = {}
    barwise_config = {}
    default_barwise = False
    aliases = ()

    def __init_subclass__(cls, **kwargs):
        """Registers the classes that have their own identifier."""
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("algo_id") is not None:
            register_algorithm(cls)

    def __init__(
        self,
        file_struct,
        in_bound_idxs=None,
        feature="pcp",
        annot_beats=False,
        framesync=False,
        multibeat=False,
        barwise=False,
        features=None,
        **config,
    ):
        """Inits the Segmenter.

        Parameters
        ----------
        file_struct: `msaf.io.FileStruct`
            Object with the file paths.
        in_bound_idxs: np.array
            Array containing the frame indices of the previously find
            boundaries. `None` for computing them.
        feature: str
            Identifier of the features (e.g., pcp, mfcc)
        annot_beats: boolean
            Whether to use annotated beats or estimated ones.
        framesync: boolean
            Whether to use frame-synchronous or beat-synchronous features.
        multibeat: boolean
            Whether to use multibeat features.
        barwise: boolean
            Whether to use barwise features.
        features: dict
            Previously computed features. `None` for reading them.
        config: dict
            Configuration for the given algorithm (see module's __config.py__).
        """
        self.file_struct = file_struct
        self.audio_file = file_struct.audio_file
        self.in_bound_idxs = in_bound_idxs
        self.feature_str = feature
        self.annot_beats = annot_beats
        self.framesync = framesync
        self.multibeat = multibeat
        self.barwise = barwise
        self.config = config
        self.features = features

    def processFlat(self):
        """Main process to obtain the flat segmentation of a given track.

        Returns
        -------
        est_idxs : np.array(N)
            Estimated boundaries, in frame indices, including the first and
            the last frames. If there are boundaries in `in_bound_idxs`, they
            must be these ones.
        est_labels : np.array(N-1)
            Estimated labels, or -1 if the algorithm doesn't label.
        """
        raise NotImplementedError("This method does not return flat segmentations.")

    def _preprocess(self):
        """This method obtains the actual features."""
        try:
            F = self.features.features
        except KeyError:
            raise RuntimeError(
                "Feature %s in not supported by MSAF" % (self.feature_str)
            )

        return F

    def _postprocess(self, est_idxs, est_labels=None):
        """Post processes the estimations from the algorithm, removing empty
        segments and making sure the lengths of the boundaries and labels
        match. Without labels, all of them are -1."""
        if est_labels is None:
            est_labels = np.ones(len(est_idxs) - 1) * -1

        # Make sure we are using the previously input bounds, if any
        if self.in_bound_idxs is not None:
            F = self._preprocess()
            est_labels = U.synchronize_labels(
                self.in_bound_idxs, est_idxs, est_labels, F.shape[0]
            )
            est_idxs = self.in_bound_idxs

        # Remove empty segments if needed
        est_idxs, est_labels = U.remove_empty_segments(est_idxs, est_labels)

        assert len(est_idxs) - 1 == len(
            est_labels
        ), "Number of boundaries " "(%d) and number of labels(%d) don't match" % (
            len(est_idxs),
            len(est_labels),
        )

        # Make sure the indices are integers
        est_idxs = np.asarray(est_idxs, dtype=int)

        return est_idxs, est_labels


def register_algorithm(cls):
    """Makes an algorithm available by its identifier (and its aliases).

    It's called automatically when the class is defined.
    """
    for algo_id in (cls.algo_id, *cls.aliases):
        previous = algorithms_registry.get(algo_id)
        if previous is not None and previous.__module__ != cls.__module__:
            logging.warning(
                "The %s algorithm of %s replaces the one of %s",
                algo_id,
                cls.__module__,
                previous.__module__,
            )
        algorithms_registry[algo_id] = cls


def get_algorithm(algo_id, task=None):
    """Gets the class of an algorithm.

    Parameters
    ----------
    algo_id: str
        Identifier of the algorithm (e.g., "foote").
    task: class
        Mixin that the algorithm must have (e.g., `BoundaryMixin`), or `None`.

    Returns
    -------
    algorithm: class
        The class of the algorithm.

    Raises
    ------
    WrongAlgorithmID
        If the algorithm doesn't exist, or it can't do the given task.
    """
    names = {
        BoundaryMixin: "identify boundaries",
        LabelMixin: "label segments",
        HierarchicalMixin: "compute hierarchical segmentations",
    }
    try:
        algorithm = algorithms_registry[algo_id]
    except KeyError:
        raise WrongAlgorithmID(
            "Algorithm {} can not be found in msaf! The available ones are: {}".format(
                algo_id, ", ".join(sorted(algorithms_registry))
            )
        ) from None
    if task is not None and not issubclass(algorithm, task):
        raise WrongAlgorithmID(f"Algorithm {algo_id} can not {names[task]}!")
    return algorithm


def get_algorithm_ids(task):
    """Gets the identifiers of all the algorithms that have the given mixin,
    without their aliases."""
    return [
        algo_id
        for algo_id, algorithm in algorithms_registry.items()
        if algo_id == algorithm.algo_id and issubclass(algorithm, task)
    ]
