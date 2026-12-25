"""Tests of the StructEmbs features."""
import os

import librosa
import numpy as np
import pytest
from scipy.signal import correlate

import msaf
from msaf import structembs
from msaf.base import FeatureTypes
from msaf.features import StructEmbs

SONG = os.path.join("fixtures", "Sargon_test", "audio", "Mindless_cut.mp3")


def convolve(x, weights, bias):
    """Straightforward version of the convolutions, with x (channels, bands,
    time)."""
    x = np.pad(x, ((0, 0), (2, 3), (1, 2)))
    y = [correlate(x, w, mode="valid")[0] + b for w, b in zip(weights, bias)]
    return np.maximum(y, 0)


def pool(x, n_bands, n_times):
    c, b, t = x.shape
    return x.reshape(c, b // n_bands, n_bands, t // n_times, n_times).max(axis=(2, 4))


def test_run_network():
    """The same as computing the dense layers on the beats around each one."""
    model = structembs.load_model()
    inputs = np.random.RandomState(0).rand(5 * 64, 72).astype(np.float32)
    result = structembs.run_network(model, inputs)
    assert result.shape == (2, 128)

    x = ((inputs - model["mean"]) / model["std"]).T[None]
    x = pool(convolve(x, model["conv1"], model["conv1_bias"]), 2, 2)
    x = pool(convolve(x, model["conv2"], model["conv2_bias"]), 3, 4)
    x = convolve(x, model["conv3"], model["conv3_bias"])
    for beat in range(2):
        window = x[:, :, beat * 8 : beat * 8 + 32]
        y = np.einsum("cbt,tbch->h", window, model["dense1"].reshape(32, 12, 256, 128))
        y = np.maximum(y + model["dense1_bias"], 0)
        y = np.maximum(y @ model["dense2"] + model["dense2_bias"], 0)
        y = y @ model["dense3"] + model["dense3_bias"]
        np.testing.assert_allclose(result[beat], y / np.linalg.norm(y), atol=1e-4)


def test_sample_beats():
    """The steps are evenly spaced in each beat, whatever its length."""
    fps = structembs.SR / structembs.HOP
    ramp = np.repeat(np.arange(1000, dtype=np.float32)[:, None], 72, axis=1)
    beats = np.array([200, 264, 392]) / fps
    inputs = structembs.sample_beats(ramp, beats)
    assert inputs.shape == ((3 + 3) * 64, 72)
    # Two beats before the first one, with its length
    np.testing.assert_allclose(inputs[:192, 0], np.arange(72, 264), atol=1e-2)
    np.testing.assert_allclose(inputs[192:, 0], np.arange(264, 648, 2), atol=1e-2)
    # Outside of the track, the first and last frames are repeated
    inputs = structembs.sample_beats(ramp[:300], beats)
    assert np.all(inputs[-64:] == 299)


def test_compute_cqt_resamples():
    audio, sr = librosa.load(SONG, sr=44100, duration=5)
    cqt = structembs.compute_cqt(audio, sr)
    audio = librosa.resample(audio, orig_sr=sr, target_sr=structembs.SR)
    np.testing.assert_allclose(cqt, structembs.compute_cqt(audio, structembs.SR))
    assert cqt.shape == (1 + len(audio) // structembs.HOP, structembs.N_BINS)
    assert 0 <= cqt.min() and cqt.max() == 1


@pytest.mark.parametrize("beat_times", [[], [0.7]])
def test_without_beats(beat_times):
    audio = 0.1 * np.random.RandomState(0).randn(5 * 22050)
    result, times = structembs.compute_embeddings(audio, 22050, np.array(beat_times))
    np.testing.assert_allclose(times, np.arange(11) / 2)
    assert result.shape == (11, 128)
    assert np.all(np.isfinite(result))


def test_features():
    file_struct = msaf.io.FileStruct(SONG)
    feats = StructEmbs(file_struct, FeatureTypes.framesync)
    pcp = msaf.features.PCP(file_struct, FeatureTypes.framesync)
    assert feats.features.shape == (len(pcp.features), 128)
    # At a beat, it's the embedding of the beat
    beat_times, beat_frames = feats.estimate_beats()
    expected, _ = structembs.compute_embeddings(feats._audio, feats.sr, beat_times)
    np.testing.assert_allclose(feats.features[beat_frames], expected, atol=1e-6)


@pytest.mark.parametrize(
    "boundaries_id, labels_id", [("foote", "fmc2d"), ("sf", None), ("cnmf", "cnmf")]
)
def test_process(tmp_path, boundaries_id, labels_id):
    """The results are the same with the saved features."""
    params = dict(boundaries_id=boundaries_id, labels_id=labels_id)
    params.update(feature="structembs", cache_dir=str(tmp_path))
    times, labels = msaf.process(SONG, **params)
    assert len(times) > 2
    assert len(labels) == len(times) - 1
    saved_times, saved_labels = msaf.process(SONG, **params)
    np.testing.assert_array_equal(times, saved_times)
    assert labels == saved_labels


def test_blocks():
    """The size of the blocks doesn't change the embeddings."""
    model = structembs.load_model()
    n_steps = (40 + structembs.N_BEATS - 1) * structembs.STEPS_PER_BEAT
    inputs = np.random.RandomState(0).randn(n_steps, structembs.N_BINS)
    inputs = (inputs * model["std"] + model["mean"]).astype(np.float32)
    whole = structembs.run_network(model, inputs, block=n_steps)
    for block in (structembs.POOL_TIME * 5, 512):
        blocks = structembs.run_network(model, inputs, block=block)
        np.testing.assert_allclose(blocks, whole, atol=1e-5)
