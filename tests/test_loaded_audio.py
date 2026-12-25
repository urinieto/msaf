"""Tests of msaf.process with audio that is already loaded."""
import os

import librosa
import numpy as np
import pytest

import msaf
from msaf.exceptions import FeatureTypeNotFound

SONG = os.path.join("fixtures", "Sargon_test", "audio", "Mindless_cut.mp3")


@pytest.fixture(scope="module")
def loaded():
    """The song at its original sampling rate, in stereo."""
    return librosa.load(SONG, sr=None, mono=False)


@pytest.fixture
def in_tmp_dir(tmp_path, monkeypatch):
    """Runs the test in an empty directory, to check that it stays empty."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


# scluster and olda use other features besides the selected ones
@pytest.mark.parametrize("bounds_id", ["sf", "scluster", "olda"])
def test_same_results(loaded, bounds_id, tmp_path):
    audio, sr = loaded
    params = dict(boundaries_id=bounds_id, labels_id="fmc2d")
    path = tmp_path / "audio" / "song.mp3"
    path.parent.mkdir()
    path.write_bytes(open(SONG, "rb").read())
    expected = msaf.process(str(path), **params)
    times, labels = msaf.process(audio, sr=sr, **params)
    np.testing.assert_allclose(times, expected[0])
    np.testing.assert_array_equal(labels, expected[1])
    assert len(times) > 2


def test_nothing_is_saved(loaded, in_tmp_dir, monkeypatch):
    audio, sr = loaded
    monkeypatch.setattr(msaf.config, "cache_dir", str(in_tmp_dir / "cache"))
    original = audio.copy()
    msaf.process(audio, sr=sr, boundaries_id="foote")
    assert list(in_tmp_dir.iterdir()) == []
    np.testing.assert_array_equal(audio, original)


def test_sonify_and_plot(loaded, in_tmp_dir):
    pytest.importorskip("matplotlib").use("Agg")
    audio, sr = loaded
    msaf.process(
        audio, sr=sr, boundaries_id="foote", sonify_bounds=True, plot=True, out_sr=16000
    )
    clicks, out_sr = librosa.load("out_bounds.wav", sr=None)
    assert out_sr == 16000
    assert len(clicks) / out_sr == pytest.approx(audio.shape[1] / sr, abs=0.2)


def test_downbeats(loaded, monkeypatch):
    """The downbeats are estimated from the loaded audio."""

    def estimate(audio, sr, model):
        assert sr == msaf.config.sample_rate
        return np.arange(0.5, len(audio) / sr, 1.7)

    monkeypatch.setattr(msaf.base, "estimate_downbeats", estimate)
    times, _ = msaf.process(loaded[0], sr=loaded[1], boundaries_id="cbm")
    assert len(times) > 2


def test_wrong_parameters(loaded):
    audio, sr = loaded
    with pytest.raises(ValueError, match="sampling rate"):
        msaf.process(audio)
    with pytest.raises(ValueError, match="sampling rate"):
        msaf.process(SONG, sr=sr)
    with pytest.raises(ValueError, match="transpose"):
        msaf.process(audio.T, sr=sr)
    with pytest.raises(librosa.ParameterError):
        msaf.process((audio * 1000).astype(int), sr=sr)
    with pytest.raises(ValueError, match="reference boundaries"):
        msaf.process(audio, sr=sr, boundaries_id="gt", labels_id="fmc2d")


def test_annotated_beats(loaded):
    with pytest.raises(FeatureTypeNotFound):
        msaf.process(loaded[0], sr=loaded[1], annot_beats=True)


def test_repr():
    audio = msaf.io.AudioStruct(np.zeros(100), 22050)
    assert repr(audio) == "AudioStruct(audio=<100 samples>, sr=22050)"
