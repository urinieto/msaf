"""Useful functions that are common in MSAF."""
import os

import librosa
import mir_eval
import numpy as np
import pooch
import scipy.io.wavfile
from joblib import Parallel, delayed

import msaf
from msaf.exceptions import WeightsDownloadError


def download_weights(url, sha256):
    """Downloads the weights of a model, if they weren't already.

    They're saved in `msaf.config.weights_dir`, or in the cache directory of
    the user if it's empty, which is the default.

    Parameters
    ----------
    url: str
        Address of the file.
    sha256: str
        Hash of the file, to check that it's the right one.

    Returns
    -------
    path: str
        Path to the downloaded file.
    """
    weights_dir = msaf.config.weights_dir or pooch.os_cache("msaf")
    file_name = url.split("/")[-1]
    try:
        return pooch.retrieve(url, f"sha256:{sha256}", file_name, weights_dir)
    except OSError as error:  # Also the ones of the connection
        raise WeightsDownloadError(
            f"Couldn't download the weights of the model. Without an internet "
            f"connection, download {url} from another computer, and save it in "
            f"{weights_dir} (msaf.config.weights_dir). The error was: {error}"
        ) from error


def lognormalize(F, floor=0.1, min_db=-80):
    """Log-normalizes features such that each vector is between min_db to 0."""
    assert min_db < 0
    F = min_max_normalize(F, floor=floor)
    F = np.abs(min_db) * np.log10(F)  # Normalize from min_db to 0
    return F


def min_max_normalize(F, floor=0.001):
    """Normalizes features such that each vector is between floor to 1."""
    # Not in place, since F could be the features shared by other algorithms
    F = F - F.min() + floor
    F = F / F.max(axis=0)
    return F


def normalize(X, norm_type, floor=None, min_db=-80):
    """Normalizes the given matrix of features.

    Parameters
    ----------
    X: np.array
        Each row represents a feature vector.
    norm_type: {"min_max", "log", np.inf, -np.inf, 0, float > 0, None}
        - `"min_max"`: Min/max scaling is performed
        - `"log"`: Logarithmic scaling is performed
        - `np.inf`: Maximum absolute value
        - `-np.inf`: Minimum absolute value
        - `0`: Number of non-zeros
        - float: Corresponding l_p norm.
        - None : No normalization is performed
    floor: float
        Value of the minimum after the min/max scaling (for `"min_max"` and
        `"log"`). `None` for the default: 0 for `"min_max"` and 0.1 for
        `"log"` (which needs it to be positive).
    min_db: float
        Minimum value of the logarithmic scaling (for `"log"`).

    Returns
    -------
    norm_X: np.array
        Normalized `X` according the the input parameters.
    """
    if isinstance(norm_type, str):
        if norm_type == "min_max":
            return min_max_normalize(X, floor=0.0 if floor is None else floor)
        if norm_type == "log":
            return lognormalize(X, floor=0.1 if floor is None else floor, min_db=min_db)
    return librosa.util.normalize(X, norm=norm_type, axis=1)


def ensure_dir(directory):
    """Makes sure that the given directory exists."""
    if not os.path.exists(directory):
        os.makedirs(directory)


def times_to_intervals(times):
    """Given a set of times, convert them into intervals.

    Parameters
    ----------
    times: np.array(N)
        A set of times.

    Returns
    -------
    inters: np.array(N-1, 2)
        A set of intervals.
    """
    return np.asarray(list(zip(times[:-1], times[1:])))


def intervals_to_times(inters):
    """Given a set of intervals, convert them into times.

    Parameters
    ----------
    inters: np.array(N-1, 2)
        A set of intervals.

    Returns
    -------
    times: np.array(N)
        A set of times.
    """
    return np.concatenate((inters.flatten()[::2], [inters[-1, -1]]), axis=0)


def join_intervals(inters, tol=1e-3):
    """Makes each interval end exactly where the next one starts, if they're
    closer than `tol` seconds.

    JAMS files have the start and the duration of each segment, so their ends
    have rounding errors. Without this, `mir_eval` finds two boundaries there.

    Parameters
    ----------
    inters: np.array(N, 2)
        A set of intervals.
    tol: float
        Maximum distance, in seconds. Larger gaps don't change.

    Returns
    -------
    inters: np.array(N, 2)
        A new set of intervals.
    """
    inters = np.array(inters, dtype=float)
    close = np.abs(inters[1:, 0] - inters[:-1, 1]) < tol
    inters[:-1, 1][close] = inters[1:, 0][close]
    return inters


def get_num_frames(dur, anal):
    """Given the duration of a track and a dictionary containing analysis info,
    return the number of frames."""
    total_samples = dur * anal["sample_rate"]
    return int(total_samples / anal["hop_size"])


def get_time_frames(dur, anal):
    """Gets the time frames and puts them in a numpy array."""
    n_frames = get_num_frames(dur, anal)
    return np.linspace(0, dur, num=n_frames)


def remove_empty_segments(times, labels):
    """Removes empty segments if needed."""
    assert len(times) - 1 == len(labels)
    inters = times_to_intervals(times)
    new_inters = []
    new_labels = []
    for inter, label in zip(inters, labels):
        if inter[0] < inter[1]:
            new_inters.append(inter)
            new_labels.append(label)
    return intervals_to_times(np.asarray(new_inters)), new_labels


def sonify_clicks(audio, clicks, out_file, fs, offset=0):
    """Sonifies the estimated times into the output file.

    Parameters
    ----------
    audio: np.array
        Audio samples of the input track.
    clicks: np.array
        Click positions in seconds.
    out_file: str
        Path to the output file.
    fs: int
        Sample rate.
    offset: float
        Offset of the clicks with respect to the audio.
    """
    # Generate clicks (this should be done by mir_eval, but its
    # latest release is not compatible with latest numpy)
    times = clicks + offset
    # 1 kHz tone, 100ms
    click = np.sin(2 * np.pi * np.arange(fs * 0.1) * 1000 / (1.0 * fs))
    # Exponential decay
    click *= np.exp(-np.arange(fs * 0.1) / (fs * 0.01))
    length = int(times.max() * fs + click.shape[0] + 1)
    audio_clicks = mir_eval.sonify.clicks(times, fs, length=length)

    # Create array to store the audio plus the clicks
    out_audio = np.zeros(max(len(audio), len(audio_clicks)))

    # Assign the audio and the clicks
    out_audio[: len(audio)] = audio
    out_audio[: len(audio_clicks)] += audio_clicks

    # Peak normalize the mix
    out_audio /= np.abs(out_audio).max()

    # Convert audio to 16-bit signed integer
    amplitude = np.iinfo(np.int16).max
    data = (amplitude * out_audio).astype(np.int16)

    # Write to file
    scipy.io.wavfile.write(out_file, fs, data)


def synchronize_labels(new_bound_idxs, old_bound_idxs, old_labels, N):
    """Synchronizes the labels from the old_bound_idxs to the new_bound_idxs.

    Each new segment gets the old label that covers most of its frames.

    Parameters
    ----------
    new_bound_idxs: np.array
        New indices to synchronize with.
    old_bound_idxs: np.array
        Old indices, same shape as labels + 1.
    old_labels: np.array
        Labels associated to the old_bound_idxs.
    N: int
        Total number of frames.

    Returns
    -------
    new_labels: np.array
        New labels, synchronized to the new boundary indices.
    """
    assert len(old_bound_idxs) - 1 == len(old_labels)

    # Label of each frame, as indices of the unique labels (the last boundary
    # is the last frame, which belongs to the last segment)
    unique_labels, label_idxs = np.unique(old_labels, return_inverse=True)
    frame_labels = np.full(N, label_idxs[-1])
    for i, label_idx in enumerate(label_idxs):
        frame_labels[old_bound_idxs[i] : old_bound_idxs[i + 1]] = label_idx

    # Most common label of each new segment (including the last frame in the
    # last segment)
    new_labels = []
    for i in range(len(new_bound_idxs) - 1):
        start = new_bound_idxs[i]
        end = new_bound_idxs[i + 1] + (i == len(new_bound_idxs) - 2)
        seg = frame_labels[start : max(end, start + 1)]
        counts = np.bincount(seg, minlength=len(unique_labels))
        new_labels.append(unique_labels[np.argmax(counts)])

    return np.asarray(new_labels)


def process_segmentation_level(est_idxs, est_labels, N, frame_times, dur):
    """Processes a level of segmentation, and converts it into times.

    Parameters
    ----------
    est_idxs: np.array
        Estimated boundaries in frame indices.
    est_labels: np.array
        Estimated labels.
    N: int
        Number of frames in the whole track.
    frame_times: np.array
        Time stamp for each frame.
    dur: float
        Duration of the audio track.

    Returns
    -------
    est_times: np.array
        Estimated segment boundaries in seconds.
    est_labels: np.array
        Estimated labels for each segment.
    """
    assert est_idxs[0] == 0 and est_idxs[-1] == N - 1
    assert len(est_idxs) - 1 == len(est_labels)

    # The last index marks the end of the track, so it maps to the duration
    # (the last frame time is up to one frame before it). Add a silence at the
    # start, if needed.
    est_times = np.concatenate(([0], frame_times[est_idxs[:-1]], [dur]))
    silence_label = np.max(est_labels) + 1
    est_labels = np.concatenate(([silence_label], est_labels))

    # Remove empty segments if needed
    est_times, est_labels = remove_empty_segments(est_times, est_labels)

    # Make sure that the first and last times are 0 and duration, respectively
    assert np.allclose([est_times[0]], [0]) and np.allclose([est_times[-1]], [dur])

    return est_times, est_labels


def align_end_hierarchies(hier1, hier2, thres=0.5):
    """Align the end of the hierarchies such that they end at the same exact
    second as long they have the same duration within a certain threshold.

    Parameters
    ----------
    hier1: list
        List containing hierarchical segment boundaries.
    hier2: list
        List containing hierarchical segment boundaries.
    thres: float > 0
        Threshold to decide whether two values are the same.
    """
    # Make sure we have correctly formatted hierarchies
    dur_h1 = hier1[0][-1]
    for hier in hier1:
        assert hier[-1] == dur_h1, "hier1 is not correctly " "formatted {} {}".format(
            hier[-1], dur_h1
        )
    dur_h2 = hier2[0][-1]
    for hier in hier2:
        assert hier[-1] == dur_h2, "hier2 is not correctly formatted"

    # If durations are different, do nothing
    if abs(dur_h1 - dur_h2) > thres:
        return

    # Align h1 with h2
    for hier in hier1:
        hier[-1] = dur_h2


def compile_librosa():
    """Runs all the functions that librosa compiles to compute the features, so
    that they're stored on disk. It takes a few seconds the first time."""
    sr = 22050
    noise = np.random.RandomState(0).normal(scale=0.1, size=3 * sr)
    _, percussive = librosa.effects.hpss(noise.astype(np.float32))
    librosa.beat.beat_track(y=percussive, sr=sr)


def parallel_map(func, items, *args, n_jobs=1, verbose=0, **kwargs):
    """Calls a function on each item in parallel, except for the first one.

    Before starting the workers, it compiles the functions of librosa (see
    `compile_librosa`) and processes the first item. If multiple processes
    compile and store the same functions at the same time, they can corrupt
    them, and then every later call to them crashes. The first item isn't
    enough by itself, since its features may already be saved.

    Parameters
    ----------
    func: function
        Function to call, with an item as its first argument.
    items: list
        Items to process.
    *args, **kwargs:
        Other arguments of the function.
    n_jobs: int
        Number of processes to run in parallel.
    verbose: int
        Verbosity of joblib.

    Returns
    -------
    results: list
        The result of each item, in the same order.
    """
    items = list(items)
    if not items:
        return []
    if len(items) > 1 and n_jobs != 1:
        compile_librosa()
    first = func(items[0], *args, **kwargs)
    rest = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(func)(item, *args, **kwargs) for item in items[1:]
    )
    return [first] + rest
