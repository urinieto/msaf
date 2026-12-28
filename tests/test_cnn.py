"""Tests of the Convolutional Neural Network algorithm."""
import os
import shutil

import librosa
import numpy as np
import pytest
from scipy.signal import correlate

import msaf
from msaf.algorithms.cnn import config, model, pick_peaks
from msaf.exceptions import NoAudioFileError

SONG = os.path.join("fixtures", "Sargon_test", "audio", "Mindless_cut.mp3")


def run_window(params, window):
    """Runs a network on the window of a single frame, layer by layer."""
    x = (window - params["mean"]) / params["std"]
    maps = []
    for i in range(5):
        for layer in ("conv1", "conv2"):
            y = x[None, :, i * 80 : (i + 1) * 80] if layer == "conv1" else pooled
            y = np.array(
                [
                    correlate(y, weights, mode="valid")[0] + bias
                    for weights, bias in zip(
                        params[f"{layer}_{i}"], params[f"{layer}_bias_{i}"]
                    )
                ]
            )
            y = np.tanh(y)
            if layer == "conv1":
                pooled = y[:, :108, :72].reshape(16, 36, 3, 12, 6).max(axis=(2, 4))
        maps.append(y.transpose(1, 2, 0).reshape(31, -1))
    maps = np.concatenate(maps, axis=1)
    hidden = np.einsum("tf,tfh->h", maps, params["dense1_in"]) @ params["dense1_out"]
    hidden = 1 / (1 + np.exp(-hidden - params["dense1_bias"]))
    return 1 / (1 + np.exp(-hidden @ params["dense2"] - params["dense2_bias"]))


def test_run_network():
    """Running a network on the whole track is the same as on each window."""
    params = model.load_models()[0]
    inputs = np.random.RandomState(0).rand(150, 400).astype(np.float32)
    probs = model.run_network(params, inputs)
    assert probs.shape == (150,)
    for frame in (57, 75, 92):
        window = inputs[frame - 57 : frame + 58]
        assert probs[frame] == pytest.approx(run_window(params, window), abs=1e-4)


def test_models():
    models = model.load_models()
    assert len(models) == 5
    assert not np.allclose(models[0]["dense1_in"], models[1]["dense1_in"])


@pytest.mark.parametrize("block", [30, 1024])
def test_compute_lags(block):
    """The repetitions are in the lag of the distance to the previous one."""
    section = np.random.RandomState(0).randn(100, 12)
    lags = model.compute_lags(np.tile(section, (3, 1)), block=block)
    assert lags.shape == (300, 160)
    assert 0 <= lags.min() and lags.max() <= 1
    # Repeats what was 100 and 200 frames before, in groups of 4 lags
    repeated = lags[210:, 80:]
    assert np.all(repeated[:, [99 // 4, 199 // 4]] > 0.9)
    others = np.delete(repeated, [99 // 4, 199 // 4], axis=1)
    assert np.all(others < 0.9)
    # There's nothing before the start of the track
    assert np.all(lags[0] == 0)


def test_pick_peaks():
    fps = 3.6
    probs = np.full(300, 0.1)
    probs[[50, 60, 150, 250]] = [0.9, 0.8, 0.3, 0.7]
    # The second one is too close to the first one, and the third one too low
    np.testing.assert_array_equal(pick_peaks(probs, fps, config), [50, 250])
    params = dict(config, cnn_peak_thres=0.1, cnn_peak_window=2)
    np.testing.assert_array_equal(pick_peaks(probs, fps, params), [50, 60, 150, 250])


def test_process():
    times, labels = msaf.process(SONG, boundaries_id="cnn", labels_id="fmc2d")
    assert times[0] == 0
    assert times[-1] == pytest.approx(librosa.get_duration(path=SONG), abs=0.1)
    assert 2 < len(times) < 30
    assert len(labels) == len(times) - 1


def test_parameters(tmp_path):
    """The boundaries depend on the network and on the threshold."""

    def process(**params):
        full = msaf.io.get_configuration("pcp", False, True, "cnn", None)
        full.update(params, features=None)
        return msaf.process(
            SONG,
            framesync=True,
            boundaries_id="cnn",
            labels_id=None,
            config=full,
            cache_dir=str(tmp_path),
        )[0]

    assert len(process(cnn_peak_thres=0.1)) > len(process(cnn_peak_thres=0.4))
    results = [process(cnn_model=i, cnn_peak_thres=0.1) for i in range(5)]
    assert len({tuple(times) for times in results}) > 1


def test_loaded_audio():
    """The results are the same as with the file."""
    audio, sr = librosa.load(SONG, sr=None, mono=False)
    times, _ = msaf.process(audio, sr=sr, boundaries_id="cnn")
    expected, _ = msaf.process(SONG, boundaries_id="cnn")
    np.testing.assert_allclose(times, expected)


def test_needs_audio(tmp_path):
    """Even if the features are saved."""
    song = tmp_path / "song.mp3"
    shutil.copy(SONG, song)
    file_struct = msaf.io.FileStruct(str(song), str(tmp_path / "cache"))
    settings = ("pcp", False, False, "cnn", None)

    def process():
        config = dict(msaf.io.get_configuration(*settings), hier=False)
        return msaf.run.process_track(file_struct, "cnn", None, config)

    os.makedirs(os.path.dirname(file_struct.est_file), exist_ok=True)
    assert len(process()[0]) > 2
    song.unlink()
    with pytest.raises(NoAudioFileError, match="cnn algorithm needs the audio"):
        process()


@pytest.mark.parametrize("seconds", [3, 5])
def test_short_audio(seconds):
    audio = np.random.RandomState(0).randn(int(seconds * 22050)).astype(np.float32)
    params = dict(boundaries_id="cnn", framesync=True, labels_id=None)
    times, _ = msaf.process(audio, sr=22050, **params)
    np.testing.assert_allclose(times[[0, -1]], [0, seconds], atol=0.06)


@pytest.mark.parametrize("n_samples, n_frames", [(1000, 0), (7000, 1), (22050, 3)])
def test_very_short_inputs(n_samples, n_frames):
    inputs = model.compute_inputs(np.ones(n_samples, dtype=np.float32))
    assert inputs.shape == (n_frames, 400)
    assert np.all(np.isfinite(inputs))


def test_no_frames(monkeypatch):
    """The algorithm doesn't find any boundaries without frames to analyze."""
    song = np.random.RandomState(0).randn(5 * 22050)
    monkeypatch.setattr(
        model, "compute_inputs", lambda audio: np.zeros((0, 5 * model.N_BANDS))
    )
    times, _ = msaf.process(
        song, sr=22050, boundaries_id="cnn", feature="pcp", framesync=True
    )
    np.testing.assert_allclose(times, [0, 5])
