"""Convolutional Neural Network segmenter."""

import numpy as np
from scipy import ndimage

from msaf.algorithms.interface import BoundaryMixin, SegmenterInterface
from msaf.exceptions import NoAudioFileError

from . import model
from .config import config


def pick_peaks(probs, fps, config):
    """Finds the boundaries: the peaks that are the maximum of the window
    around them, and high enough over the average.

    Parameters
    ----------
    probs: np.array(N)
        How likely it is that there's a boundary in each frame.
    fps: float
        Frames per second.
    config: dict
        Parameters of the algorithm.

    Returns
    -------
    peaks: np.array
        Indices of the frames with a boundary.
    """
    probs = np.asarray(probs, dtype=float)
    n = len(probs)
    half_win = int(config["cnn_peak_window"] * fps)
    highest = ndimage.maximum_filter1d(probs, 2 * half_win + 1, mode="constant")
    peaks = np.flatnonzero((probs == highest) & (probs > 0))
    cumsum = np.concatenate(([0], np.cumsum(probs)))
    starts = np.maximum(peaks - int(config["cnn_mean_before"] * fps), 0)
    ends = np.minimum(peaks + int(config["cnn_mean_after"] * fps) + 1, n)
    means = (cumsum[ends] - cumsum[starts]) / (ends - starts)
    return peaks[probs[peaks] - means > config["cnn_peak_thres"]]


class Segmenter(BoundaryMixin, SegmenterInterface):
    """
    This script identifies the boundaries of a given track using
    convolutional neural networks, which look at the 32 seconds around each
    moment of the song. It's based on these methods:

    Ullrich, K., Schlüter, J., & Grill, T. (2014). Boundary Detection in Music
    Structure Analysis Using Convolutional Neural Networks. In Proc. of the
    15th International Society for Music Information Retrieval Conference
    (pp. 417–422). Taipei, Taiwan.

    Grill, T., & Schlüter, J. (2015). Music Boundary Detection Using Neural
    Networks on Spectrograms and Self-Similarity Lag Matrices. In Proc. of the
    23rd European Signal Processing Conference (pp. 1296–1300). Nice, France.

    The networks are the ones of the first paper, with the self-similarity
    lag matrices of the second one as additional inputs: how much each moment
    repeats the timbre and the harmony of the previous ones.

    They always analyze the audio, independently of the features selected,
    which are only used to place the boundaries (e.g., on the beats), and by
    the label algorithms. Therefore, the audio is needed even if the features
    are saved.

    The first time, it downloads the weights of the networks (16 MB), which are
    saved in ``msaf.config.weights_dir``, or in the cache directory of the user
    by default.
    """

    algo_id = "cnn"
    default_config = config

    def _load_audio(self):
        """Loads the audio with the sampling rate of the networks."""
        try:
            return self.file_struct.remember(
                ("audio", self.file_struct.audio_file, model.SR),
                lambda: self.file_struct.load_audio(model.SR),
            )
        except FileNotFoundError:
            raise NoAudioFileError(
                "The cnn algorithm needs the audio file, but couldn't find it in %s"
                % self.file_struct.audio_file
            )

    def _compute_probs(self):
        """How likely it is that there's a boundary in each frame of the
        networks: the average of all of them, or only the selected one."""
        networks = model.load_models()
        if self.config["cnn_model"] is not None:
            networks = [networks[self.config["cnn_model"]]]
        inputs = model.compute_inputs(self._load_audio())
        if len(inputs) == 0:
            return np.empty(0)
        return np.mean([model.run_network(n, inputs) for n in networks], axis=0)

    def processFlat(self):
        """Main process.

        Returns
        -------
        est_idxs : np.array(N)
            Estimated indices for the segment boundaries in frames.
        est_labels : np.array(N-1)
            Estimated labels for the segments.
        """
        n_frames = self._preprocess().shape[0]
        frame_times = self.features.frame_times

        # They only depend on the audio, so they're useful for other features
        probs = self.file_struct.remember(
            ("cnn", self.file_struct.audio_file, self.config["cnn_model"]),
            self._compute_probs,
        )
        bounds = np.empty(0)
        if len(probs) > 0:
            fps = model.SR / model.HOP / model.POOL
            bounds = model.frames_to_time(pick_peaks(probs, fps, self.config))

        # Closest frames of the selected features
        est_idxs = np.abs(frame_times[None, :] - bounds[:, None]).argmin(axis=1)
        est_idxs = np.unique(np.concatenate(([0], est_idxs, [n_frames - 1])))

        return self._postprocess(est_idxs)
