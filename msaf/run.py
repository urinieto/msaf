"""This module contains multiple functions in order to run MSAF algorithms."""
import logging
import os
from copy import copy, deepcopy

import numpy as np

import msaf
import msaf.algorithms as algorithms
from msaf import input_output as io
from msaf import plotting, utils
from msaf.base import FeatureTypes
from msaf.exceptions import NoAudioFileError, NoHierBoundaryError
from msaf.features import Features


def get_boundaries_module(boundaries_id):
    """Obtains the boundaries module given a boundary algorithm identificator.

    Parameters
    ----------
    boundaries_id: str
        Boundary algorithm identificator (e.g., foote, sf).

    Returns
    -------
    module: object
        Object containing the selected boundary module.
        None for "ground truth".
    """
    if boundaries_id == "gt":
        return None
    try:
        module = eval(algorithms.__name__ + "." + boundaries_id)
    except AttributeError:
        raise RuntimeError("Algorithm %s can not be found in msaf!" % boundaries_id)
    if not module.is_boundary_type:
        raise RuntimeError("Algorithm %s can not identify boundaries!" % boundaries_id)
    return module


def get_labels_module(labels_id):
    """Obtains the label module given a label algorithm identificator.

    Parameters
    ----------
    labels_id: str
        Label algorithm identificator (e.g., fmc2d, cnmf).

    Returns
    -------
    module: object
        Object containing the selected label module.
        None for not computing the labeling part of music segmentation.
    """
    if labels_id is None:
        return None
    try:
        module = eval(algorithms.__name__ + "." + labels_id)
    except AttributeError:
        raise RuntimeError("Algorithm %s can not be found in msaf!" % labels_id)
    if not module.is_label_type:
        raise RuntimeError("Algorithm %s can not label segments!" % labels_id)
    return module


def run_hierarchical(
    audio_file, bounds_module, labels_module, frame_times, config, annotator_id=0
):
    """Runs hierarchical algorithms with the specified identifiers on the
    audio_file.

    See run_algorithm for more information.
    """
    # Sanity check
    if bounds_module is None:
        raise NoHierBoundaryError(
            "A boundary algorithm is needed when using " "hierarchical segmentation."
        )

    # Get features to make code nicer
    features = config["features"].features

    # Compute boundaries
    S = bounds_module.Segmenter(audio_file, **config)
    est_idxs, est_labels = S.processHierarchical()

    # Compute labels if needed
    if labels_module is not None and bounds_module.__name__ != labels_module.__name__:
        # Compute labels for each level in the hierarchy
        flat_config = deepcopy(config)
        flat_config["hier"] = False
        for i, level_idxs in enumerate(est_idxs):
            S = labels_module.Segmenter(
                audio_file, in_bound_idxs=level_idxs, **flat_config
            )
            est_labels[i] = S.processFlat()[1]

    # Make sure the first and last boundaries are included for each
    # level in the hierarchy
    est_times = []
    cleaned_est_labels = []
    first_idx = first_beat_idx(config["features"])
    for level in range(len(est_idxs)):
        level_idxs, level_labels = add_first_beat_boundary(
            est_idxs[level], est_labels[level], first_idx
        )
        est_level_times, est_level_labels = utils.process_segmentation_level(
            level_idxs,
            level_labels,
            features.shape[0],
            frame_times,
            config["features"].dur,
        )
        est_times.append(est_level_times)
        cleaned_est_labels.append(est_level_labels)
    est_labels = cleaned_est_labels

    return est_times, est_labels


def first_beat_idx(features):
    """Index of the first frame of the features that starts at a beat.

    The first beat-synchronous frame covers the audio before the first beat,
    which is usually a silence that the references annotate as a segment of
    its own, so the second one is the first that starts at a beat. It is 0
    for the other types of features.
    """
    beatsync_types = (
        FeatureTypes.est_beatsync,
        FeatureTypes.ann_beatsync,
        FeatureTypes.est_barwise,
        FeatureTypes.ann_barwise,
    )
    if features.feat_type in beatsync_types and len(features.frame_times) > 1:
        return 1
    return 0


def add_first_beat_boundary(est_idxs, est_labels, first_idx):
    """Makes the frames before the first beat (see `first_beat_idx`) a
    segment of their own, with a new label, if they aren't already.

    Parameters
    ----------
    est_idxs: np.array(K)
        Estimated boundaries in frame indices, starting at 0.
    est_labels: np.array(K-1)
        Estimated labels.
    first_idx: int
        Index of the first frame that starts at a beat.

    Returns
    -------
    est_idxs: np.array
        Estimated boundaries, including `first_idx`.
    est_labels: np.array
        Estimated labels, with the new label of the first segment.
    """
    est_idxs, est_labels = np.asarray(est_idxs), np.asarray(est_labels)
    if first_idx == 0 or first_idx in est_idxs or est_idxs[-1] <= first_idx:
        return est_idxs, est_labels
    est_idxs = np.insert(est_idxs, 1, first_idx)
    est_labels = np.insert(est_labels, 0, np.max(est_labels) + 1)
    return est_idxs, est_labels


def labels_to_reference(ref_times, frame_times, est_idxs, est_labels, first_idx=0):
    """Assigns the labels estimated on frame-aligned boundaries to the
    segments of the reference boundaries.

    Parameters
    ----------
    ref_times: np.array(M)
        Reference boundaries in seconds, including the start and end.
    frame_times: np.array(N)
        Time stamp for each frame.
    est_idxs: np.array(K)
        Reference boundaries aligned to the frames (see `io.align_times`),
        in frame indices, starting at 0.
    est_labels: np.array(K-1)
        Labels estimated for the segments between `est_idxs`.
    first_idx: int
        Index of the first frame that starts at a beat (see `first_beat_idx`).

    Returns
    -------
    ref_est_labels: np.array(M-1)
        Estimated label for each reference segment, which is the label of the
        aligned segment where it starts. Segments that don't contain the start
        of any frame, or only that of the frames before the first beat (e.g.,
        a short silence before the first beat), get a new label each, since
        the label algorithm couldn't see them.
    """
    est_labels = np.asarray(est_labels)
    # Same alignment as io.align_times, but keeping one index per boundary
    bound_idxs = np.maximum(np.searchsorted(frame_times, ref_times), first_idx)
    seg_idxs = np.searchsorted(est_idxs, bound_idxs[:-1], side="right") - 1
    ref_est_labels = est_labels[np.clip(seg_idxs, 0, len(est_labels) - 1)]
    empty = bound_idxs[:-1] == bound_idxs[1:]
    ref_est_labels[empty] = est_labels.max() + 1 + np.arange(empty.sum())
    return ref_est_labels


def run_flat(
    file_struct, bounds_module, labels_module, frame_times, config, annotator_id
):
    """Runs the flat algorithms with the specified identifiers on the
    audio_file.

    See run_algorithm for more information.
    """
    # Get features to make code nicer
    features = config["features"].features

    # Segment using the specified boundaries and labels
    # Case when boundaries and labels algorithms are the same
    if (
        bounds_module is not None
        and labels_module is not None
        and bounds_module.__name__ == labels_module.__name__
    ):
        S = bounds_module.Segmenter(file_struct, **config)
        est_idxs, est_labels = S.processFlat()
    # Different boundary and label algorithms
    else:
        # Identify segment boundaries
        if bounds_module is not None:
            S = bounds_module.Segmenter(file_struct, in_labels=[], **config)
            est_idxs, est_labels = S.processFlat()
        else:
            try:
                # Ground-truth boundaries
                ref_times, ref_labels = io.read_references(
                    file_struct.audio_file, annotator_id=annotator_id
                )
            except OSError:
                logging.warning(
                    "No references found for file: %s" % file_struct.audio_file
                )
                return [], []
            ref_times = np.asarray(ref_times)
            if labels_module is None:
                # Nothing to estimate: return the reference segmentation, with
                # its labels as integers like the label algorithms
                _, ref_labels = np.unique(ref_labels, return_inverse=True)
                return ref_times, ref_labels
            # Label the segments between the boundaries aligned to the frames,
            # but return the reference boundaries themselves (#57)
            est_idxs = np.unique(
                np.concatenate(
                    (
                        [0],
                        io.align_times(ref_times, frame_times),
                        [features.shape[0] - 1],
                    )
                )
            )
            if len(est_idxs) == 2:
                est_labels = np.array([0])
            else:
                S = labels_module.Segmenter(
                    file_struct, in_bound_idxs=est_idxs, **config
                )
                est_labels = S.processFlat()[1]
            return ref_times, labels_to_reference(
                ref_times,
                frame_times,
                est_idxs,
                est_labels,
                first_beat_idx(config["features"]),
            )

        # Label segments
        if labels_module is not None:
            if len(est_idxs) == 2:
                est_labels = np.array([0])
            else:
                S = labels_module.Segmenter(
                    file_struct, in_bound_idxs=est_idxs, **config
                )
                est_labels = S.processFlat()[1]

    # Make sure the first and last boundaries are included
    est_idxs, est_labels = add_first_beat_boundary(
        est_idxs, est_labels, first_beat_idx(config["features"])
    )
    est_times, est_labels = utils.process_segmentation_level(
        est_idxs, est_labels, features.shape[0], frame_times, config["features"].dur
    )

    return est_times, est_labels


def run_algorithms(file_struct, boundaries_id, labels_id, config, annotator_id=0):
    """Runs the algorithms with the specified identifiers on the audio_file.

    Parameters
    ----------
    file_struct: `msaf.io.FileStruct`
        Object with the file paths.
    boundaries_id: str
        Identifier of the boundaries algorithm to use ("gt" for ground truth).
    labels_id: str
        Identifier of the labels algorithm to use (None for not labeling).
    config: dict
        Dictionary containing the custom parameters of the algorithms to use.
    annotator_id: int
        Annotator identificator in the ground truth.

    Returns
    -------
    est_times: np.array or list
        List of estimated times for the segment boundaries.
        If `list`, it will be a list of np.arrays, sorted by segmentation
        layer.
    est_labels: np.array or list
        List of all the labels associated segments.
        If `list`, it will be a list of np.arrays, sorted by segmentation
        layer.
    """
    # Check that there are enough audio frames
    if config["features"].features.shape[0] <= msaf.config.minimum_frames:
        logging.warning(
            "Audio file too short, or too many few beats "
            "estimated. Returning empty estimations."
        )
        return np.asarray([0, config["features"].dur]), np.asarray([0], dtype=int)

    # Get the corresponding modules
    bounds_module = get_boundaries_module(boundaries_id)
    labels_module = get_labels_module(labels_id)

    # Get the correct frame times
    frame_times = config["features"].frame_times

    # Segment audio based on type of segmentation
    run_fun = run_hierarchical if config["hier"] else run_flat
    est_times, est_labels = run_fun(
        file_struct, bounds_module, labels_module, frame_times, config, annotator_id
    )

    return est_times, est_labels


def process_track(file_struct, boundaries_id, labels_id, config, annotator_id=0):
    """Prepares the parameters, runs the algorithms, and saves results.

    Parameters
    ----------
    file_struct: `msaf.io.FileStruct`
        FileStruct containing the paths of the input files (audio file,
        features file, reference file, output estimation file).
    boundaries_id: str
        Identifier of the boundaries algorithm to use ("gt" for ground truth).
    labels_id: str
        Identifier of the labels algorithm to use (None for not labeling).
    config: dict
        Dictionary containing the custom parameters of the algorithms to use.
    annotator_id: int
        Annotator identificator in the ground truth.

    Returns
    -------
    est_times: np.array
        List of estimated times for the segment boundaries.
    est_labels: np.array
        List of all the labels associated segments.
    """
    logging.info("Segmenting %s" % file_struct.audio_file)

    # Don't modify the config, which other tracks may share, nor keep the audio
    # and the features of every track of a collection in memory
    config = dict(config)
    file_struct = copy(file_struct)
    file_struct.clear_memory()

    # Get features
    config["features"] = Features.select_features(
        config["feature"],
        file_struct,
        config["annot_beats"],
        config["framesync"],
        multibeat=config.get("multibeat", False),
        barwise=config.get("barwise", False),
    )

    # Get estimations
    est_times, est_labels = run_algorithms(
        file_struct, boundaries_id, labels_id, config, annotator_id=annotator_id
    )

    # Save
    logging.info("Writing results in: %s" % file_struct.est_file)
    io.save_estimations(
        file_struct, est_times, est_labels, boundaries_id, labels_id, **config
    )

    return est_times, est_labels


def process(
    in_path,
    annot_beats=False,
    feature="pcp",
    framesync=False,
    boundaries_id=msaf.config.default_bound_id,
    labels_id=msaf.config.default_label_id,
    hier=False,
    sonify_bounds=False,
    plot=False,
    n_jobs=4,
    annotator_id=0,
    config=None,
    out_bounds="out_bounds.wav",
    out_sr=22050,
    multibeat=False,
    cache_dir=None,
    barwise=None,
    sr=None,
):
    """Main process to segment a file or a collection of files.

    Parameters
    ----------
    in_path: str or np.array
        Input path. If a directory, MSAF will function in collection mode.
        If audio file, MSAF will be in single file mode.
        It can also be an audio signal that is already loaded (e.g., with
        `librosa.load`), with its sampling rate in `sr`. In this case, the
        features and the estimations aren't saved, and the references can't be
        used.
    annot_beats: bool
        Whether to use annotated beats or not.
    feature: str
        String representing the feature to be used (e.g. pcp, mfcc, tonnetz)
    framesync: str
        Whether to use framesync features or not (default: False -> beatsync)
    boundaries_id: str
        Identifier of the boundaries algorithm (use "gt" for groundtruth)
    labels_id: str
        Identifier of the labels algorithm (use None to not compute labels)
    hier : bool
        Whether to compute a hierarchical or flat segmentation.
    sonify_bounds: bool
        Whether to write an output audio file with the annotated boundaries
        or not (only available in Single File Mode).
    plot: bool
        Whether to plot the boundaries and labels against the ground truth.
    n_jobs: int
        Number of processes to run in parallel. Only available in collection
        mode.
    annotator_id: int
        Annotator identificator in the ground truth.
    config: dict
        Dictionary containing custom configuration parameters for the
        algorithms.  If None, the default parameters are used.
    out_bounds: str
        Path to the output for the sonified boundaries (only in single file
        mode, when sonify_bounds is True.
    out_sr : int
        Sampling rate for the sonified bounds.
    multibeat : bool
        Whether to use multibeat.
    cache_dir : str
        Directory where the features are saved, so that they're only computed
        once for each audio file. If `None`, `msaf.config.cache_dir` is used,
        which is empty by default: the features aren't saved.
    barwise : bool
        Whether to use barwise features: one row per bar, made of the features
        of `msaf.config.frames_per_bar` subdivisions of it. The downbeats are
        estimated with Beat This!, which must be installed, or read from the
        references if `annot_beats` is `True`. If `None`, they're only used
        with the boundary algorithms designed for them (`cbm`).
    sr : int
        Sampling rate of the audio signal, only if `in_path` isn't a path.

    Returns
    -------
    results : list
        List containing tuples of (est_times, est_labels) of estimated
        boundary times and estimated labels.
        If labels_id is None, est_labels will be a list of -1.
    """
    is_audio = isinstance(in_path, np.ndarray)
    if is_audio and sr is None:
        raise ValueError("The sampling rate (sr) of the audio is needed")
    if not is_audio and sr is not None:
        raise ValueError(
            "sr is the sampling rate of an audio signal, but in_path isn't one"
        )
    if is_audio and boundaries_id == "gt":
        raise ValueError("The reference boundaries need the path of an audio file")

    # Seed random to reproduce results
    np.random.seed(123)

    # Set up configuration based on algorithms parameters
    if config is None:
        config = io.get_configuration(
            feature,
            annot_beats,
            framesync,
            boundaries_id,
            labels_id,
            multibeat=multibeat,
            barwise=barwise,
        )
        config["features"] = None
    if barwise is None:
        barwise = config.get("barwise", False)

    # Save multi-segment (hierarchical) configuration
    config["hier"] = hier
    if not is_audio and not os.path.exists(in_path):
        raise NoAudioFileError("File or directory does not exists, %s" % in_path)
    if is_audio or os.path.isfile(in_path):
        # Single file mode
        if is_audio:
            file_struct = io.AudioStruct(in_path, sr)
        else:
            file_struct = io.FileStruct(in_path, cache_dir)

        # Get features
        config["features"] = Features.select_features(
            feature,
            file_struct,
            annot_beats,
            framesync,
            multibeat=multibeat,
            barwise=barwise,
        )

        # And run the algorithms
        est_times, est_labels = run_algorithms(
            file_struct, boundaries_id, labels_id, config, annotator_id=annotator_id
        )

        if sonify_bounds:
            logging.info("Sonifying boundaries in %s..." % out_bounds)
            audio_hq = file_struct.load_audio(out_sr)
            utils.sonify_clicks(audio_hq, est_times, out_bounds, out_sr)

        if plot:
            plotting.plot_one_track(
                file_struct,
                est_times,
                est_labels,
                boundaries_id,
                labels_id,
                annotator_id=annotator_id,
            )

        # TODO: Only save if needed
        # Save estimations
        if not is_audio:
            msaf.utils.ensure_dir(os.path.dirname(file_struct.est_file))
            io.save_estimations(
                file_struct, est_times, est_labels, boundaries_id, labels_id, **config
            )

        return est_times, est_labels
    else:
        # Collection mode
        file_structs = io.get_dataset_files(in_path, cache_dir)

        return utils.parallel_map(
            process_track,
            file_structs,
            boundaries_id,
            labels_id,
            config,
            annotator_id=annotator_id,
            n_jobs=n_jobs,
            verbose=2,
        )
