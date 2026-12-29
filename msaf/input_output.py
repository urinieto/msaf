"""These set of functions help the algorithms of MSAF to read and write files
of the Segmentation Dataset."""
import datetime
import glob
import json
import logging
import os
import re
from collections import defaultdict

import jams
import librosa
import numpy as np

import msaf
from msaf import utils
from msaf.algorithms import interface
from msaf.exceptions import ConfigurationError, NoEstimationsError

# Put dataset config in a global var
ds_config = msaf.config.dataset

# Configuration keys set by MSAF, which can't be algorithm parameters
RESERVED_CONFIG_KEYS = {
    "annot_beats",
    "barwise",
    "feature",
    "features",
    "file_struct",
    "frames_per_bar",
    "frames_per_beat",
    "framesync",
    "hier",
    "in_bound_idxs",
    "in_labels",
    "multibeat",
}


class FileStruct:
    def __init__(self, audio_file, cache_dir=None):
        """Creates the entire file structure given the audio file.

        Parameters
        ----------
        audio_file: str
            Path to the audio file.
        cache_dir: str
            Directory where the features are saved and read from. If `None`,
            `msaf.config.cache_dir` is used. If it's empty (as it is by
            default in the config), the features aren't saved.
        """
        self.ds_path = os.path.dirname(os.path.dirname(audio_file))
        self.audio_file = audio_file
        self.est_file = self._get_dataset_file(
            ds_config.estimations_dir, ds_config.estimations_ext
        )
        if cache_dir is None:
            cache_dir = msaf.config.cache_dir
        self.features_file = None
        if cache_dir:
            self.features_file = os.path.join(
                os.path.expanduser(cache_dir),
                self._get_base_file(ds_config.features_ext),
            )
        self.ref_file = self._get_dataset_file(
            ds_config.references_dir, ds_config.references_ext
        )
        self.clear_memory()

    def clear_memory(self):
        """Forgets the audio, beats, and features kept in memory.

        They're kept so that different features of the same file (e.g., the
        ones that an algorithm needs besides the selected ones) don't have to
        load the audio, separate it, and estimate its beats again.
        """
        self._memory = {}

    def clear_audio(self):
        """Forgets the audio, which is most of the memory, but keeps the beats
        and the features. If it's needed again, it's loaded again."""
        for key in list(self._memory):
            if key[0] in ("audio", "hpss"):
                self._memory.pop(key, None)

    def remember(self, key, compute):
        """Returns the value of the given key if it's in memory. Otherwise, it
        computes it by calling `compute`, and keeps it."""
        if key not in self._memory:
            self._memory[key] = compute()
        return self._memory[key]

    def load_audio(self, sr):
        """Loads the audio file.

        Parameters
        ----------
        sr: int
            The desired sampling rate.

        Returns
        -------
        audio: np.array
            The mono audio signal.
        """
        # Check existence explicitly: librosa >= 1.0 no longer falls back to
        # audioread, so a missing file raises a soundfile error instead of
        # FileNotFoundError.
        if not os.path.isfile(self.audio_file):
            raise FileNotFoundError(f"Audio file not found: {self.audio_file}")
        audio, _ = librosa.load(self.audio_file, sr=sr)
        return audio

    def _get_base_file(self, ext):
        """Gets the name of the audio file with another extension."""
        audio_file_ext = "." + self.audio_file.split(".")[-1]
        return os.path.basename(self.audio_file).replace(audio_file_ext, ext)

    def _get_dataset_file(self, dir, ext):
        """Gets the desired dataset file."""
        return os.path.join(self.ds_path, dir, self._get_base_file(ext))

    def __repr__(self):
        """Prints the file structure."""
        return (
            "FileStruct(\n\tds_path=%s,\n\taudio_file=%s,\n\test_file=%s,"
            "\n\tfeatures_file=%s,\n\tref_file=%s\n)"
            % (
                self.ds_path,
                self.audio_file,
                self.est_file,
                self.features_file,
                self.ref_file,
            )
        )


class AudioStruct(FileStruct):
    """Replaces `FileStruct` when the audio is already loaded: there are no
    files, so the features and the estimations aren't saved, and there are no
    references."""

    def __init__(self, audio, sr):
        """Creates the structure given the audio signal.

        Parameters
        ----------
        audio: np.array
            Audio signal, as returned by `librosa.load`: floating point, with
            shape `(n_samples,)`, or `(n_channels, n_samples)`.
        sr: int
            Sampling rate of the audio signal.
        """
        librosa.util.valid_audio(audio)
        if audio.ndim > 1 and audio.shape[0] > audio.shape[-1]:
            raise ValueError(
                "The shape of the audio must be (n_channels, n_samples), but "
                "it's %s. Please transpose it." % (audio.shape,)
            )
        self.audio = librosa.to_mono(audio)
        self.sr = sr
        self.ds_path = self.audio_file = self.est_file = self.ref_file = ""
        self.features_file = None
        self.clear_memory()

    def load_audio(self, sr):
        """Returns the audio with the desired sampling rate."""
        return librosa.resample(self.audio, orig_sr=self.sr, target_sr=sr)

    def __repr__(self):
        return f"AudioStruct(audio=<{len(self.audio)} samples>, sr={self.sr})"


def read_estimations(est_file, boundaries_id, labels_id=None, **params):
    """Reads the estimations (boundaries and/or labels) from a jams file
    containing the estimations of an algorithm.

    Parameters
    ----------
    est_file : str
        Path to the estimated file (JAMS file).
    boundaries_id : str
        Identifier of the algorithm used to compute the boundaries.
    labels_id : str
        Identifier of the algorithm used to compute the labels.
    params : dict
        Additional search parameters. E.g. {"feature" : "pcp"}.

    Returns
    -------
    boundaries : np.array((N,2))
        Array containing the estimated boundaries in intervals.
    labels : np.array(N)
        Array containing the estimated labels.
        Empty array if labels_id is None.
    """
    # Open file and read jams
    jam = jams.load(est_file)

    # Find correct estimation
    est = find_estimation(jam, boundaries_id, labels_id, params)
    if est is None:
        raise NoEstimationsError("No estimations for file: %s" % est_file)

    # Get data values
    all_boundaries, all_labels = est.to_interval_values()

    if params["hier"]:
        hier_bounds = defaultdict(list)
        hier_labels = defaultdict(list)
        for bounds, labels in zip(all_boundaries, all_labels):
            level = labels["level"]
            hier_bounds[level].append(bounds)
            hier_labels[level].append(labels["label"])
        # Order
        all_boundaries = []
        all_labels = []
        for key in sorted(list(hier_bounds.keys())):
            all_boundaries.append(np.asarray(hier_bounds[key]))
            all_labels.append(np.asarray(hier_labels[key]))

    return all_boundaries, all_labels


def load_references(ref_file):
    """Loads a reference JAMS file, validating it according to
    `msaf.config.dataset.references_validation`.

    Parameters
    ----------
    ref_file: str
        Path to the reference JAMS file.

    Returns
    -------
    jam: jams.JAMS
        The loaded references.
    """
    validation = msaf.config.dataset.references_validation
    return jams.load(
        ref_file, validate=validation != "none", strict=validation == "strict"
    )


def read_references(audio_path, annotator_id=0):
    """Reads the boundary times and the labels.

    Parameters
    ----------
    audio_path : str
        Path to the audio file

    Returns
    -------
    ref_times : list
        List of boundary times
    ref_labels : list
        List of labels

    Raises
    ------
    IOError: if `audio_path` doesn't exist.
    """
    # Dataset path
    ds_path = os.path.dirname(os.path.dirname(audio_path))

    # Read references
    jam_path = os.path.join(
        ds_path,
        ds_config.references_dir,
        os.path.splitext(os.path.basename(audio_path))[0] + ds_config.references_ext,
    )

    jam = load_references(jam_path)
    ann = jam.search(namespace="segment_.*")[annotator_id]
    ref_inters, ref_labels = ann.to_interval_values()

    # Intervals to times
    ref_times = utils.intervals_to_times(ref_inters)

    return ref_times, ref_labels


def align_times(times, frames):
    """Aligns the times to the closest frame times (e.g. beats).

    Parameters
    ----------
    times: np.ndarray
        Times in seconds to be aligned.
    frames: np.ndarray
        Frame times in seconds.

    Returns
    -------
    aligned_times: np.ndarray
        Aligned times.
    """
    dist = np.minimum.outer(times, frames)
    bound_frames = np.argmax(np.maximum(0, dist), axis=1)
    aligned_times = np.unique(bound_frames)
    return aligned_times


def find_estimation(jam, boundaries_id, labels_id, params):
    """Finds the correct estimation from all the estimations contained in a
    JAMS file given the specified arguments.

    Parameters
    ----------
    jam : jams.JAMS
        JAMS object.
    boundaries_id : str
        Identifier of the algorithm used to compute the boundaries.
    labels_id : str
        Identifier of the algorithm used to compute the labels.
    params : dict
        Additional search parameters. E.g. {"feature" : "pcp"}.

    Returns
    -------
    ann : jams.Annotation
        Found estimation.
        `None` if it couldn't be found.
    """
    # Use handy JAMS search interface
    namespace = "multi_segment" if params["hier"] else "segment_open"
    # TODO: This is a workaround to issue in JAMS. Should be
    # resolved in JAMS 0.2.3, but for now, this works too.
    ann = (
        jam.search(namespace=namespace)
        .search(**{"Sandbox.boundaries_id": boundaries_id})
        .search(
            **{
                "Sandbox.labels_id": lambda x: (
                    isinstance(labels_id, str)
                    and isinstance(x, str)
                    and re.match(labels_id, x) is not None
                )
                or x is None
            }
        )
    )
    for key, val in zip(params.keys(), params.values()):
        if isinstance(val, str):
            ann = ann.search(**{"Sandbox.%s" % key: val})
        elif isinstance(val, msaf.base.MetaFeatures):
            ann = ann.search(**{"Sandbox.%s" % key: lambda x: x == val.get_id()})
        else:
            ann = ann.search(**{"Sandbox.%s" % key: lambda x: x == val})

    # Check estimations found
    if len(ann) > 1:
        logging.warning("More than one estimation with same parameters.")

    if len(ann) > 0:
        ann = ann[0]

    # If we couldn't find anything, let's return None
    if not ann:
        ann = None

    return ann


def save_estimations(file_struct, times, labels, boundaries_id, labels_id, **params):
    """Saves the segment estimations in a JAMS file.

    Parameters
    ----------
    file_struct : FileStruct
        Object with the different file paths of the current file.
    times : np.array or list
        Estimated boundary times.
        If `list`, estimated hierarchical boundaries.
    labels : np.array(N, 2)
        Estimated labels (None in case we are only storing boundary
        evaluations).
    boundaries_id : str
        Boundary algorithm identifier.
    labels_id : str
        Labels algorithm identifier.
    params : dict
        Dictionary with additional parameters for both algorithms.
    """
    # Remove features if they exist
    features = params.pop("features", None)

    # Get duration
    if features is not None and features.dur is not None:
        dur = features.dur
    else:
        dur = get_duration(file_struct.features_file)

    # Convert to intervals and sanity check
    if "numpy" in str(type(times)):
        # Flat check
        inters = utils.times_to_intervals(times)
        assert len(inters) == len(
            labels
        ), "Number of boundary intervals " "(%d) and labels (%d) do not match" % (
            len(inters),
            len(labels),
        )
        # Put into lists to simplify the writing process later
        inters = [inters]
        labels = [labels]
    else:
        # Hierarchical check
        inters = []
        for level in range(len(times)):
            est_inters = utils.times_to_intervals(times[level])
            inters.append(est_inters)
            assert len(inters[level]) == len(labels[level]), (
                "Number of boundary intervals (%d) and labels (%d) do not "
                "match in level %d" % (len(inters[level]), len(labels[level]), level)
            )

    # Create new estimation
    namespace = "multi_segment" if params["hier"] else "segment_open"
    ann = jams.Annotation(namespace=namespace)

    # Find estimation in file
    if os.path.isfile(file_struct.est_file):
        jam = jams.load(file_struct.est_file, validate=False)
        curr_ann = find_estimation(jam, boundaries_id, labels_id, params)
        if curr_ann is not None:
            curr_ann.data = ann.data  # cleanup all data
            ann = curr_ann  # This will overwrite the existing estimation
        else:
            jam.annotations.append(ann)
    else:
        # Create new JAMS if it doesn't exist
        jam = jams.JAMS()
        jam.file_metadata.duration = dur
        jam.annotations.append(ann)

    # Save metadata and parameters
    ann.annotation_metadata.version = msaf.__version__
    ann.annotation_metadata.data_source = "MSAF"
    sandbox = {}
    sandbox["boundaries_id"] = boundaries_id
    sandbox["labels_id"] = labels_id
    sandbox["timestamp"] = datetime.datetime.today().strftime("%Y/%m/%d %H:%M:%S")
    for key, value in params.items():
        if isinstance(value, msaf.base.MetaFeatures):
            value = value.get_id()
        sandbox[key] = value
    ann.sandbox = sandbox

    # Save actual data
    for i, (level_inters, level_labels) in enumerate(zip(inters, labels)):
        for bound_inter, label in zip(level_inters, level_labels):
            dur = float(bound_inter[1]) - float(bound_inter[0])
            label = chr(int(label) + 65)
            if params["hier"]:
                value = {"label": label, "level": i}
            else:
                value = label
            ann.append(time=bound_inter[0], duration=dur, value=value)

    # Write results
    jam.save(file_struct.est_file)


def get_all_boundary_algorithms():
    """Gets all the possible boundary algorithms in MSAF.

    Returns
    -------
    algo_ids : list
        List of all the IDs of boundary algorithms (strings).
    """
    return interface.get_algorithm_ids(interface.BoundaryMixin)


def get_all_label_algorithms():
    """Gets all the possible label (structural grouping) algorithms in MSAF.

    Returns
    -------
    algo_ids : list
        List of all the IDs of label algorithms (strings).
    """
    return interface.get_algorithm_ids(interface.LabelMixin)


def get_configuration(
    feature,
    annot_beats,
    framesync,
    boundaries_id,
    labels_id,
    multibeat=False,
    barwise=None,
):
    """Gets the configuration dictionary from the current parameters of the
    algorithms to be evaluated.

    If `barwise` is `None`, the barwise features are only used if they're the
    default ones of the boundary algorithm (`default_barwise`), and no other
    type of features is selected."""
    if barwise is None:
        barwise = False
        if boundaries_id != "gt" and not framesync and not multibeat:
            barwise = interface.get_algorithm(boundaries_id).default_barwise
    config = {}
    config["annot_beats"] = annot_beats
    config["feature"] = feature
    config["framesync"] = framesync
    if multibeat:
        # Only set when used, so that estimations saved without multibeat
        # (e.g., by older versions of MSAF) still match the configuration
        config["multibeat"] = True
        config["frames_per_beat"] = msaf.config.frames_per_beat
    if barwise:
        # Same as with multibeat
        config["barwise"] = True
        config["frames_per_bar"] = msaf.config.frames_per_bar
    bound_config = {}
    if boundaries_id != "gt":
        bound_config = _get_algorithm_config(boundaries_id, barwise)
        config.update(bound_config)
    if labels_id is not None:
        label_config = _get_algorithm_config(labels_id, barwise)

        # Both algorithms share the same configuration, so a parameter in both
        # would overwrite the other (#52)
        if boundaries_id == "gt" or interface.get_algorithm(
            labels_id
        ) is not interface.get_algorithm(boundaries_id):
            overlap = set(bound_config).intersection(label_config)
            if overlap:
                raise ConfigurationError(
                    "Parameter(s) {} exist in both the {} and {} algorithms, "
                    "so one would overwrite the other. Please rename them in "
                    "one of the algorithms.".format(
                        sorted(overlap), boundaries_id, labels_id
                    )
                )
        config.update(label_config)
    return config


def _get_algorithm_config(algo_id, barwise=False):
    """Gets the parameters of the given algorithm, making sure they don't
    overwrite the ones set by MSAF.

    With barwise features, the parameters in the optional `barwise_config` of
    the algorithm replace the default ones (e.g., lengths in frames, which are
    bars instead of beats)."""
    algorithm = interface.get_algorithm(algo_id)
    algo_config = dict(algorithm.default_config)
    if barwise:
        algo_config.update(algorithm.barwise_config)
    reserved = RESERVED_CONFIG_KEYS.intersection(algo_config)
    if reserved:
        raise ConfigurationError(
            "Parameter(s) {} of the {} algorithm are used by MSAF. Please "
            "rename them.".format(sorted(reserved), algo_id)
        )
    return algo_config


def get_dataset_files(in_path, cache_dir=None):
    """Gets the files of the given dataset.

    Parameters
    ----------
    in_path: str
        Path to the dataset.
    cache_dir: str
        Directory where the features are saved (see `FileStruct`).

    Returns
    -------
    file_structs: list
        List of `FileStruct`, sorted by the name of the audio file.
    """
    # Get audio files
    audio_files = []
    for ext in ds_config.audio_exts:
        audio_files += glob.glob(os.path.join(in_path, ds_config.audio_dir, "*" + ext))

    # Make sure directories exist
    utils.ensure_dir(os.path.join(in_path, ds_config.estimations_dir))
    utils.ensure_dir(os.path.join(in_path, ds_config.references_dir))

    # Get the file structs
    file_structs = []
    for audio_file in audio_files:
        file_structs.append(FileStruct(audio_file, cache_dir))

    # Sort by audio file name
    file_structs = sorted(file_structs, key=lambda file_struct: file_struct.audio_file)

    return file_structs


def read_hier_references(jams_file, annotation_id=0, exclude_levels=[]):
    """Reads hierarchical references from a jams file.

    Parameters
    ----------
    jams_file : str
        Path to the jams file.
    annotation_id : int > 0
        Identifier of the annotator to read from.
    exclude_levels: list
        List of levels to exclude. Empty list to include all levels.

    Returns
    -------
    hier_bounds : list
        List of the segment boundary times in seconds for each level.
    hier_labels : list
        List of the segment labels for each level.
    hier_levels : list
        List of strings for the level identifiers.
    """
    hier_bounds = []
    hier_labels = []
    hier_levels = []
    jam = load_references(jams_file)
    namespaces = [
        "segment_salami_upper",
        "segment_salami_function",
        "segment_open",
        "segment_tut",
        "segment_salami_lower",
    ]

    # Remove levels if needed
    for exclude in exclude_levels:
        if exclude in namespaces:
            namespaces.remove(exclude)

    # Build hierarchy references
    for ns in namespaces:
        ann = jam.search(namespace=ns)
        if not ann:
            continue
        ref_inters, ref_labels = ann[annotation_id].to_interval_values()
        hier_bounds.append(utils.intervals_to_times(ref_inters))
        hier_labels.append(ref_labels)
        hier_levels.append(ns)

    return hier_bounds, hier_labels, hier_levels


def get_duration(features_file):
    """Reads the duration of a given features file.

    Parameters
    ----------
    features_file: str
        Path to the JSON file containing the features.

    Returns
    -------
    dur: float
        Duration of the analyzed file.
    """
    with open(features_file) as f:
        feats = json.load(f)
    return float(feats["globals"]["dur"])


def write_mirex(times, labels, out_file):
    """Writes results to file using the standard MIREX format.

    Parameters
    ----------
    times: np.array
        Times in seconds of the boundaries.
    labels: np.array
        Labels associated to the segments defined by the boundaries.
    out_file: str
        Output file path to save the results.
    """
    inters = msaf.utils.times_to_intervals(times)
    assert len(inters) == len(labels)
    out_str = ""
    for inter, label in zip(inters, labels):
        out_str += f"{inter[0]:.3f}\t{inter[1]:.3f}\t{label}\n"
    with open(out_file, "w") as f:
        f.write(out_str[:-1])
