"""Convolutional network of the StructEmbs features.

The network was trained with PyTorch, but it's small enough to run it with
NumPy, so that MSAF doesn't need it.
"""
import functools

import librosa
import numpy as np

from msaf.utils import download_weights

# Weights of the network, which are downloaded the first time they're needed
WEIGHTS_FILE = "structembs-weights-v1.npz"
WEIGHTS_URL = (
    "https://github.com/urinieto/msaf/releases/download/structembs-weights-v1/"
    + WEIGHTS_FILE
)
WEIGHTS_SHA256 = "69f4c0c5c1e1f1daa9e202209802cfa7663aaa95fb4081bb52c33b080c9323dc"

# Audio analysis. The parameters are the ones of the training: the network only
# works with them
SR = 22050
HOP = 256
F_MIN = 40
N_BINS = 72
# Steps of the input of the network in each beat, and beats that it sees
STEPS_PER_BEAT = 64
N_BEATS = 4
# Steps of the input in each step of the last convolution
POOL_TIME = 8
# Beats per second when they can't be estimated
DEFAULT_BEAT_RATE = 2


def compute_cqt(audio, sr):
    """Computes the Constant-Q Transform, in decibels, scaled from 0 to 1.

    Parameters
    ----------
    audio: np.array
        The audio signal.
    sr: int
        Its sampling rate.

    Returns
    -------
    cqt: np.array(N, N_BINS)
        The transform, with `SR / HOP` frames per second.
    """
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    cqt = librosa.cqt(audio, sr=SR, hop_length=HOP, fmin=F_MIN, n_bins=N_BINS)
    cqt = librosa.amplitude_to_db(np.abs(cqt), ref=np.max)
    return np.clip(cqt / 80 + 1, 0, 1).astype(np.float32).T


def sample_beats(cqt, beat_times):
    """Samples the transform at `STEPS_PER_BEAT` evenly spaced times of each
    beat, so that it doesn't depend on the tempo.

    Parameters
    ----------
    cqt: np.array(N, N_BINS)
        The transform, from `compute_cqt`.
    beat_times: np.array(B)
        The times of the beats, at least two, in seconds.

    Returns
    -------
    inputs: np.array((B + N_BEATS - 1) * STEPS_PER_BEAT, N_BINS)
        The input of the network. The `N_BEATS` beats around the beat `i` start
        at the step `i * STEPS_PER_BEAT`.
    """
    # Continue the beats before the first one, and after the last one
    margin = N_BEATS // 2
    before = beat_times[0] - np.arange(margin, 0, -1) * (beat_times[1] - beat_times[0])
    after = beat_times[-1] + np.arange(1, margin + 1) * (
        beat_times[-1] - beat_times[-2]
    )
    beats = np.concatenate((before, beat_times, after))
    steps = np.arange(STEPS_PER_BEAT) / STEPS_PER_BEAT
    times = (beats[:-1, None] + np.diff(beats)[:, None] * steps).flatten()

    # Linear interpolation
    positions = np.clip(times * SR / HOP, 0, len(cqt) - 1)
    frames = positions.astype(int)
    weights = (positions - frames)[:, None].astype(np.float32)
    following = np.minimum(frames + 1, len(cqt) - 1)
    return cqt[frames] * (1 - weights) + cqt[following] * weights


def _convolve(x, weights, bias, block=256):
    """Convolution of x (time, bands, channels) with the weights (filters,
    channels, bands, time), with a rectifier. The output has the size of x."""
    n_filters, n_channels, n_bands, n_times = weights.shape
    pad_time, pad_bands = n_times - 1, n_bands - 1
    x = np.pad(
        x,
        (
            (pad_time // 2, pad_time - pad_time // 2),
            (pad_bands // 2, pad_bands - pad_bands // 2),
            (0, 0),
        ),
    )
    windows = np.lib.stride_tricks.sliding_window_view(x, (n_bands, n_times), (1, 0))
    out = np.empty((*windows.shape[:2], n_filters), dtype=np.float32)
    weights = weights.reshape(n_filters, -1).T
    # In blocks, since the windows need much more memory than the output
    for start in range(0, len(out), block):
        rows = windows[start : start + block]
        products = rows.reshape(-1, len(weights)) @ weights + bias
        out[start : start + block] = products.reshape(len(rows), -1, n_filters)
    return np.maximum(out, 0, out=out)


def _max_pool(x, n_times, n_bands):
    """Maximum of each group of `n_times` steps and `n_bands` bands."""
    shape = (len(x) // n_times, n_times, x.shape[1] // n_bands, n_bands, x.shape[2])
    return x.reshape(shape).max(axis=(1, 3))


def _run_convolutions(model, x):
    """Convolutional layers, whose output has a step for each `POOL_TIME`."""
    x = _max_pool(_convolve(x, model["conv1"], model["conv1_bias"]), 2, 2)
    x = _max_pool(_convolve(x, model["conv2"], model["conv2_bias"]), 4, 3)
    return _convolve(x, model["conv3"], model["conv3_bias"])


def run_network(model, inputs, block=4096):
    """Runs the network on a whole track.

    Parameters
    ----------
    model: dict
        The parameters of the network, from `load_model`.
    inputs: np.array((B + N_BEATS - 1) * STEPS_PER_BEAT, N_BINS)
        The inputs, from `sample_beats`.
    block: int
        Number of steps that the convolutions process at a time, a multiple of
        `POOL_TIME`. It only affects the memory and the speed.

    Returns
    -------
    embeddings: np.array(B, 128)
        The embedding of each beat, with a norm of one.
    """
    x = ((inputs - model["mean"]) / model["std"])[:, :, None]
    # The convolutions run once on the whole track, instead of on the window of
    # each beat, which is four times faster. They run in blocks to save memory,
    # with the steps around them that affect their output
    margin = sum(
        model[name].shape[-1] // 2 * pooled
        for name, pooled in (("conv1", 1), ("conv2", 2), ("conv3", POOL_TIME))
    )
    margin = -(-margin // POOL_TIME) * POOL_TIME
    blocks = []
    for start in range(0, len(x), block):
        first = max(0, start - margin)
        out = _run_convolutions(model, x[first : start + block + margin])
        begin = (start - first) // POOL_TIME
        blocks.append(out[begin : begin + block // POOL_TIME].copy())
    x = np.concatenate(blocks)

    # The dense layers see the beats around each one
    hop = STEPS_PER_BEAT // POOL_TIME
    x = x.reshape(len(x), -1)
    n = len(x) // hop - N_BEATS + 1
    x = sum(
        x[i : i + n * hop : hop] @ weights for i, weights in enumerate(model["dense1"])
    )
    x = np.maximum(x + model["dense1_bias"], 0)
    x = np.maximum(x @ model["dense2"] + model["dense2_bias"], 0)
    x = x @ model["dense3"] + model["dense3_bias"]
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def compute_embeddings(audio, sr, beat_times):
    """Computes the embedding of each beat.

    Parameters
    ----------
    audio: np.array
        The audio signal.
    sr: int
        Its sampling rate.
    beat_times: np.array
        The times of the beats, in seconds. If there are less than two, they're
        replaced by evenly spaced times.

    Returns
    -------
    embeddings: np.array(B, 128)
        The embeddings.
    times: np.array(B)
        The time of each embedding, in seconds.
    """
    if len(beat_times) < 2:
        n_beats = max(2, int(len(audio) / sr * DEFAULT_BEAT_RATE) + 1)
        beat_times = np.arange(n_beats) / DEFAULT_BEAT_RATE
    inputs = sample_beats(compute_cqt(audio, sr), beat_times)
    return run_network(load_model(), inputs), beat_times


@functools.lru_cache(maxsize=1)
def load_model():
    """Loads the parameters of the network.

    The first time, its weights are downloaded.

    The largest matrix is saved with 8 bits per value, with the scale of each
    column in `dense1_scale`.
    """
    with np.load(download_weights(WEIGHTS_URL, WEIGHTS_SHA256)) as data:
        model = {name: data[name] for name in data.files}
    model["dense1"] = model["dense1"] * model.pop("dense1_scale")
    return model
