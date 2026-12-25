"""Inputs and convolutional networks of the CNN algorithm.

The networks were trained with PyTorch, but they're small enough to run them
with NumPy, so that MSAF doesn't need it.
"""
import functools

import librosa
import numpy as np

from msaf.utils import download_weights

# Weights of the networks, which are downloaded the first time they're needed
WEIGHTS_FILE = "cnn-weights-v1.npz"
WEIGHTS_URL = (
    "https://github.com/urinieto/msaf/releases/download/cnn-weights-v1/" + WEIGHTS_FILE
)
WEIGHTS_SHA256 = "e579fe6d7c9c8a7d3b7eecca85144f016c866de6c7d7f672acb598ee2f2d49a8"

# Audio analysis. The parameters are the ones of the training: the networks
# only work with them
SR = 22050
N_FFT = 1024
HOP = 512
N_BANDS = 80
# Frames of the mel spectrogram in each frame of the networks
POOL = 12
# Frames per second of the pitch classes
CHROMA_FPS = 5
# Longest distance between the frames that are compared, in frames
MAX_LAG = 320
# Frames that are compared at once: each one and the previous ones
N_STACK = 7
# Frames that a network sees around each one, before and after it
CONTEXT = 57
# Size of the max-pooling, in time and frequency
POOL_TIME, POOL_BANDS = 3, 6


def frames_to_time(frames):
    """Times (in seconds) of the center of the frames of the networks."""
    return (np.asarray(frames) * POOL + (POOL - 1) / 2) * HOP / SR


def compute_lags(feats, quantile=0.1, block=1024):
    """Computes how much each frame repeats the previous ones.

    It's the self-similarity lag matrix of Grill & Schlüter (2015): the
    distances are relative to the ones of the most similar frames.

    Parameters
    ----------
    feats: np.array(N, F)
        The features of each frame.
    quantile: float
        Fraction of the frames that are considered similar to each one.
    block: int
        Number of frames computed at once, to use less memory in long tracks.

    Returns
    -------
    lags: np.array(N, 2 * N_BANDS)
        Similarity (from 0 to 1) with each of the previous `N_BANDS` frames,
        and with the previous `MAX_LAG` ones, in `N_BANDS` groups.
    """
    n = len(feats)
    feats = feats - feats.mean(axis=0)
    padded = np.concatenate((np.repeat(feats[:1], N_STACK - 1, axis=0), feats))
    stacked = np.concatenate(
        [padded[i : i + n] for i in range(N_STACK)], axis=1, dtype=np.float32
    )
    stacked /= np.linalg.norm(stacked, axis=1, keepdims=True) + 1e-6

    lags = np.arange(1, MAX_LAG + 1)
    n_similar = max(1, int(quantile * n))
    dists = np.zeros((n, MAX_LAG), dtype=np.float32)
    scale = np.zeros(n, dtype=np.float32)
    for start in range(0, n, block):
        rows = np.arange(start, min(start + block, n))
        block_dists = 1 - stacked[rows] @ stacked.T
        dists[rows] = block_dists[
            np.arange(len(rows))[:, None], np.maximum(rows[:, None] - lags, 0)
        ]
        block_dists[np.arange(len(rows)), rows] = 9  # Not similar to itself
        scale[rows] = np.partition(block_dists, n_similar - 1)[:, n_similar - 1]

    previous = np.arange(n)[:, None] - lags
    scales = (scale[:, None] + scale[np.maximum(previous, 0)]) / 2
    ratio = 4 * (1 - dists / np.maximum(scales, 1e-3))
    similarity = np.where(previous >= 0, 1 / (1 + np.exp(-ratio)), 0)
    grouped = similarity.reshape(n, N_BANDS, -1).max(axis=2)
    return np.concatenate((similarity[:, :N_BANDS], grouped), axis=1)


def compute_inputs(audio):
    """Computes the inputs of the networks.

    Parameters
    ----------
    audio: np.array
        The audio signal, with a sampling rate of `SR`.

    Returns
    -------
    inputs: np.array(N, 5 * N_BANDS)
        For each frame: the mel spectrogram, the repetitions of the timbre
        (close and far ones), and the ones of the harmony.
    """
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP,
        n_mels=N_BANDS,
        fmin=80,
        fmax=SR / 2,
        power=1.0,
    )
    mel = np.log1p(mel)
    n = mel.shape[1] // POOL
    mel = mel[:, : n * POOL].reshape(N_BANDS, n, POOL)
    if n == 0:
        return np.zeros((0, 5 * N_BANDS), dtype=np.float32)

    # Timbre: MFCCs, without the first one (the loudness)
    phases = (np.arange(N_BANDS) + 0.5) * np.arange(1, 40)[:, None]
    timbre = mel.mean(axis=2).T @ np.cos(np.pi / N_BANDS * phases).T

    # Harmony: pitch classes, at the times of the frames
    chroma = librosa.feature.chroma_stft(
        y=audio, sr=SR, n_fft=8192, hop_length=SR // CHROMA_FPS, norm=None, tuning=0
    )
    chroma = np.log1p(chroma)
    times = frames_to_time(np.arange(n)) * CHROMA_FPS
    harmony = np.stack(
        [np.interp(times, np.arange(chroma.shape[1]), pitch) for pitch in chroma],
        axis=1,
    )
    harmony /= np.linalg.norm(harmony, axis=1, keepdims=True) + 1e-3

    return np.concatenate(
        (mel.max(axis=2).T, compute_lags(timbre), compute_lags(harmony)),
        axis=1,
        dtype=np.float32,
    )


def _convolve(x, weights, bias, dilation=1):
    """Convolution of x (time, bands, channels) with the weights (filters,
    channels, time, bands), without padding."""
    n_filters, n_channels, n_times, n_bands = weights.shape
    span = (n_times - 1) * dilation + 1
    windows = np.lib.stride_tricks.sliding_window_view(x, (span, n_bands), (0, 1))
    windows = windows[..., ::dilation, :]  # time, bands, channels, times, bands
    out = (
        windows.reshape(-1, n_channels * n_times * n_bands)
        @ weights.reshape(n_filters, -1).T
    )
    return out.reshape(*windows.shape[:2], n_filters) + bias


def _max_pool(x):
    """Maximum of each group of bands, and of the frames that follow each one
    (without skipping any, unlike in the training)."""
    n_bands = x.shape[1] // POOL_BANDS
    x = x[:, : n_bands * POOL_BANDS]
    x = x.reshape(len(x), n_bands, POOL_BANDS, -1).max(axis=2)
    return np.max([x[i : len(x) - POOL_TIME + 1 + i] for i in range(POOL_TIME)], axis=0)


def run_network(model, inputs):
    """Runs a network on all the frames of a track.

    It's the same as running it on the window around each frame, but each
    convolution is only computed once.

    Parameters
    ----------
    model: dict
        The parameters of the network, from `load_models`.
    inputs: np.array(N, F)
        The inputs, from `compute_inputs`.

    Returns
    -------
    probs: np.array(N)
        How likely it is that there's a boundary in each frame.
    """
    # Before and after the track, there's its background noise
    margin = np.zeros((CONTEXT, inputs.shape[1]), dtype=np.float32)
    margin[:, :N_BANDS] = np.percentile(inputs[:, :N_BANDS], 5, axis=0)
    x = np.concatenate((margin, inputs, margin))
    x = (x - model["mean"]) / model["std"]

    maps = []
    for i in range(x.shape[1] // N_BANDS):
        y = x[:, i * N_BANDS : (i + 1) * N_BANDS, None]
        y = np.tanh(_convolve(y, model[f"conv1_{i}"], model[f"conv1_bias_{i}"]))
        y = _convolve(
            _max_pool(y), model[f"conv2_{i}"], model[f"conv2_bias_{i}"], POOL_TIME
        )
        maps.append(np.tanh(y).reshape(len(y), -1))
    maps = np.concatenate(maps, axis=1)

    # First dense layer, as the product of two smaller matrices
    n = len(inputs)
    hidden = sum(
        maps[i * POOL_TIME : i * POOL_TIME + n] @ weights
        for i, weights in enumerate(model["dense1_in"])
    )
    hidden = hidden @ model["dense1_out"] + model["dense1_bias"]
    hidden = 1 / (1 + np.exp(-hidden))
    return 1 / (1 + np.exp(-(hidden @ model["dense2"] + model["dense2_bias"])))


@functools.lru_cache(maxsize=1)
def load_models():
    """Loads the networks: a list with the parameters of each one.

    The first time, their weights are downloaded.

    The matrices are saved with 8 bits per value, with the scale of each
    column in `<name>_scale`.
    """
    weights_file = download_weights(WEIGHTS_URL, WEIGHTS_SHA256)
    with np.load(weights_file) as data:
        params = {name: data[name] for name in data.files}
    models = [{} for _ in range(int(params.pop("n_models")))]
    for name, value in params.items():
        if name.endswith("_scale"):
            continue
        idx, name = name.split("/")
        value = value.astype(np.float32)
        scale = params.get(f"{idx}/{name}_scale")
        models[int(idx)][name] = value if scale is None else value * scale
    return models
