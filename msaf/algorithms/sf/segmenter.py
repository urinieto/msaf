"""Structural Features segmenter."""

import librosa
import numpy as np
from scipy import ndimage

import msaf
import msaf.utils as U
from msaf.algorithms.interface import SegmenterInterface


def average_frames(F, times, hop):
    """Averages consecutive frames of F (frames x dims) so that their hop
    is as close as possible to `hop` seconds.

    Returns the averaged features, the time of each new frame (the time of
    its first original frame), and the new hop in seconds.
    """
    frame_hop = np.median(np.diff(times)) if len(times) > 1 else hop
    r = max(1, int(round(hop / frame_hop)))
    n = len(F) // r
    F = F[: n * r].reshape(n, r, -1).mean(axis=1)
    return F, times[: n * r : r], frame_hop * r


def embedded_space(X, m):
    """Delay coordinates: each frame is concatenated with its `m - 1`
    previous frames, from the frame `m - 1` on."""
    N = len(X)
    return np.hstack([X[m - 1 - j : N - j] for j in range(m)])


def circular_time_lag(R):
    """Circular time-lag matrix of the recurrence plot R, such that
    L[i, j] = R[(i + j) % N, j]."""
    L = np.empty(R.shape, dtype=np.float32)
    for j in range(R.shape[1]):
        L[:, j] = np.roll(R[:, j], -j)
    return L


def gaussian_window(n):
    """Gaussian window of n samples with a variance of 0.16 (over [-1, 1]),
    which is close to zero at its borders, normalized to sum to one."""
    n = max(1, int(round(n)))
    g = np.exp(-(np.linspace(-1, 1, n) ** 2) / (2 * 0.16)) if n > 1 else np.ones(1)
    return g / g.sum()


def structural_features(L, lag_size, time_size):
    """Smooths the time-lag matrix L (lag x time) with a Gaussian kernel of
    `lag_size` x `time_size` samples (the lag axis is circular)."""
    P = ndimage.convolve1d(L, gaussian_window(lag_size), axis=0, mode="wrap")
    return ndimage.convolve1d(P, gaussian_window(time_size), axis=1, mode="constant")


def compute_nc(SF):
    """Novelty curve: distance between consecutive structural features (the
    columns of SF), normalized between 0 and 1."""
    nc = np.linalg.norm(np.diff(SF, axis=1), axis=0)
    nc -= nc.min()
    return nc / nc.max() if nc.max() > 0 else nc


def pick_peaks(nc, thres, half_win):
    """Peaks of the novelty curve: values above `thres` that are the maximum
    of the window of `half_win` samples around them."""
    peaks = []
    for i in range(len(nc)):
        win = nc[max(0, i - half_win) : i + half_win + 1]
        if nc[i] > thres and nc[i] == win.max():
            peaks.append(i)
    return np.asarray(peaks, dtype=int)


def segment(F, hop, config):
    """Finds the boundaries of the features F (frames x dims, with a
    constant hop in seconds) with structural features.

    Returns
    -------
    bounds: np.array
        Indices of the frames of F where the segments start (excluding 0).
    """
    m = int(round(config["m_embedded"] / hop)) + 1
    if len(F) - (m - 1) < msaf.config.minimum_frames:
        return np.array([], dtype=int)

    # Embedding of the past context, and recurrence plot from the mutual
    # nearest neighbors
    X = embedded_space(F, m)
    N = len(X)
    R = librosa.segment.recurrence_matrix(
        X.T, k=max(1, int(config["k_nearest"] * N)), width=1, sym=True
    )

    # Structural features: the smoothed circular time-lag matrix
    SF = structural_features(
        circular_time_lag(R),
        config["lag_kernel"] / hop,
        config["time_kernel"] / hop,
    )

    # Peaks of the novelty curve
    nc = compute_nc(SF)
    peaks = pick_peaks(
        nc, config["peak_thres"], int(round(config["peak_window"] / hop / 2))
    )

    # Back to the frames of F: X[i] is centered at frame i + (m - 1) / 2,
    # and the novelty at i is the change from X[i] to X[i + 1]
    bounds = peaks + (m - 1) // 2 + 1
    return bounds[(bounds > 0) & (bounds < len(F))]


class Segmenter(SegmenterInterface):
    """
    This script identifies the boundaries of a given track using the
    Structural Features method:

    Serrà, J., Müller, M., Grosche, P., & Arcos, J. L. (2014). Unsupervised
    Music Structure Annotation by Time Series Structure Features and Segment
    Similarity. IEEE Transactions on Multimedia, 16(5), 1229–1240.

    The features are analyzed at a fixed hop of about 139 ms (``sf_hop``),
    as in the paper, independently of the type of features selected (e.g.,
    beat-synchronous); the boundaries are then placed on the closest frames
    of the selected features.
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
        n_frames = self._preprocess().shape[0]
        frame_times = self.features.frame_times

        # Analyze the frame-synchronous features at a fixed hop
        F, times, hop = average_frames(
            self.features.framesync_features,
            self.features.framesync_times,
            self.config["sf_hop"],
        )
        F = U.normalize(F, norm_type=self.config["bound_norm_feats"], floor=0.1)
        bounds = segment(F, hop, self.config)

        # Closest frames of the selected features
        est_idxs = np.abs(frame_times[None, :] - times[bounds, None]).argmin(axis=1)
        est_idxs = np.unique(np.concatenate(([0], est_idxs, [n_frames - 1])))

        # Empty labels
        est_labels = np.ones(len(est_idxs) - 1) * -1

        # Post process estimations
        return self._postprocess(est_idxs, est_labels)
