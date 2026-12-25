"""Tests of the barwise features."""
import os
import shutil
import sys
import types

import jams
import numpy as np
import pytest

import msaf
from msaf.base import Features, FeatureTypes
from msaf.exceptions import (
    DownbeatEstimatorNotFound,
    FeatureTypeNotFound,
    NoAudioFileError,
)
from msaf.features import MFCC, PCP
from msaf.input_output import FileStruct

SONG = os.path.join("fixtures", "Sargon_test", "audio", "Mindless_cut.mp3")
DOWNBEATS = np.arange(0.5, 62, 1.7)


@pytest.fixture
def song(tmp_path):
    """A copy of a song, in its own dataset, with annotated downbeats."""
    path = tmp_path / "audio" / "song.mp3"
    path.parent.mkdir()
    shutil.copyfile(SONG, path)
    write_beats(tmp_path / "references", DOWNBEATS)
    return str(path)


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    """Features shared by the tests that only need them to run something."""
    return str(tmp_path_factory.mktemp("cache"))


def write_beats(directory, downbeats, positions=(1, 2, 3, 4)):
    directory.mkdir(exist_ok=True)
    jam = jams.JAMS()
    jam.file_metadata.duration = 64
    ann = jams.Annotation(namespace="beat")
    for downbeat in downbeats:
        for i, position in enumerate(positions):
            ann.append(time=downbeat + i * 0.425, duration=0, value=position)
    jam.annotations.append(ann)
    jam.save(str(directory / "song.jams"))


@pytest.fixture
def estimator(monkeypatch):
    """Replaces Beat This!, and counts how many times it's used."""
    calls = []

    def estimate(audio, sr, model):
        calls.append(model)
        return DOWNBEATS

    monkeypatch.setattr(msaf.base, "estimate_downbeats", estimate)
    return calls


def test_ann_barwise(song):
    pcp = PCP(FileStruct(song), FeatureTypes.ann_barwise)
    n_frames, n_feats = pcp.framesync_features.shape
    # The audio before the first downbeat is also a row
    assert pcp.features.shape == (len(DOWNBEATS) + 1, 16 * n_feats)
    np.testing.assert_allclose(pcp.frame_times, np.concatenate(([0], DOWNBEATS)))


def test_barwise_values(song, monkeypatch):
    """Each row contains the subdivisions of a bar, averaged."""
    monkeypatch.setattr(msaf.config, "frames_per_bar", 2)
    pcp = PCP(FileStruct(song), FeatureTypes.framesync)
    pcp._framesync_features = np.arange(40.0).reshape(20, 2)
    to_time = pcp.hop_length / pcp.sr
    # Bars: 0-4, 4-8, 8-9 (shorter than frames_per_bar), and 9-20
    downbeats = np.array([4, 8, 9, 9.2, 30]) * to_time + 1e-4
    feats, times = pcp._compute_barwise_features(downbeats)
    np.testing.assert_allclose(times, [0] + list(downbeats[:3]))
    np.testing.assert_allclose(
        feats,
        [[1, 2, 5, 6], [9, 10, 13, 14], [16, 17, 16, 17], [22, 23, 33, 34]],
    )


@pytest.mark.parametrize("downbeats", [[], [0.0], [1000.0]])
def test_no_downbeats(song, downbeats):
    """Without downbeats inside the track, there's only one bar."""
    pcp = PCP(FileStruct(song), FeatureTypes.framesync)
    pcp.features
    feats, times = pcp._compute_barwise_features(np.array(downbeats))
    assert feats.shape == (1, 16 * 12)
    np.testing.assert_array_equal(times, [0])


def test_annotations_without_positions(song, tmp_path):
    write_beats(tmp_path / "references", DOWNBEATS, positions=[None])
    with pytest.raises(FeatureTypeNotFound):
        PCP(FileStruct(song), FeatureTypes.ann_barwise).features
    os.remove(tmp_path / "references" / "song.jams")
    with pytest.raises(FeatureTypeNotFound):
        PCP(FileStruct(song), FeatureTypes.ann_barwise).features


def test_est_barwise_cache(song, tmp_path, estimator, monkeypatch):
    """The downbeats are only estimated when they're needed, and only once."""
    cache = str(tmp_path / "cache")
    fs = FileStruct(song, cache)
    PCP(fs, FeatureTypes.est_beatsync).features
    assert estimator == []
    barwise = PCP(fs, FeatureTypes.est_barwise).features
    MFCC(fs, FeatureTypes.est_barwise).features
    assert estimator == ["small0"]
    # Read from the file, which still has the other features
    cached = PCP(FileStruct(song, cache), FeatureTypes.est_barwise)
    np.testing.assert_array_equal(cached.features, barwise)
    np.testing.assert_allclose(cached.frame_times, np.concatenate(([0], DOWNBEATS)))
    MFCC(FileStruct(song, cache), FeatureTypes.est_barwise).read_features()
    assert estimator == ["small0"]
    # With another model, they're estimated again
    monkeypatch.setattr(msaf.config, "downbeat_model", "final0")
    PCP(FileStruct(song, cache), FeatureTypes.est_barwise).features
    assert estimator == ["small0", "final0"]


def test_estimator_not_installed(song, monkeypatch):
    msaf.downbeats._get_model.cache_clear()
    monkeypatch.setitem(sys.modules, "beat_this.inference", None)
    with pytest.raises(DownbeatEstimatorNotFound, match="Beat This!"):
        PCP(FileStruct(song), FeatureTypes.est_barwise).features


@pytest.mark.parametrize("other", ["framesync", "multibeat"])
def test_incompatible_types(song, other):
    params = {"framesync": False, "multibeat": False, other: True}
    with pytest.raises(FeatureTypeNotFound):
        Features.select_features("pcp", FileStruct(song), False, barwise=True, **params)


@pytest.mark.parametrize("bounds_id", msaf.io.get_all_boundary_algorithms())
def test_process_boundaries(song, cache, estimator, bounds_id):
    params = dict(boundaries_id=bounds_id, barwise=True, cache_dir=cache)
    if bounds_id == "olda":
        with pytest.raises(FeatureTypeNotFound):
            msaf.process(song, **params)
        return
    times, labels = msaf.process(song, **params)
    assert times[0] == 0
    assert len(times) == len(labels) + 1
    # All the boundaries are at a downbeat, besides the end
    assert np.all(np.isin(times[1:-1], DOWNBEATS))


@pytest.mark.parametrize("labels_id", msaf.io.get_all_label_algorithms())
def test_process_labels(song, cache, labels_id):
    params = dict(boundaries_id="foote", labels_id=labels_id, cache_dir=cache)
    times, labels = msaf.process(song, annot_beats=True, barwise=True, **params)
    assert len(times) == len(labels) + 1


def test_barwise_configuration():
    """The algorithms can have other parameters with barwise features, without
    changing the default ones."""
    config = msaf.io.get_configuration("pcp", False, False, "foote", None, barwise=True)
    assert config["barwise"] is True
    assert config["frames_per_bar"] == 16
    assert config["M_gaussian"] == 16
    config = msaf.io.get_configuration("pcp", False, False, "foote", None)
    assert "barwise" not in config
    assert config["M_gaussian"] == 66


def test_cbm_default(song, cache, estimator):
    """cbm uses the barwise features unless other ones are selected."""

    def is_barwise(bounds_id, framesync=False, **kwargs):
        config = msaf.io.get_configuration(
            "pcp", False, framesync, bounds_id, None, **kwargs
        )
        return config.get("barwise", False)

    for bounds_id in msaf.io.get_all_boundary_algorithms() + ["gt"]:
        assert is_barwise(bounds_id) == (bounds_id == "cbm")
    assert not is_barwise("cbm", barwise=False)
    assert not is_barwise("cbm", framesync=True)
    assert not is_barwise("cbm", multibeat=True)

    params = dict(
        boundaries_id="cbm", labels_id="fmc2d", feature="pcp", cache_dir=cache
    )
    default = msaf.process(song, **params)
    barwise = msaf.process(song, barwise=True, **params)
    np.testing.assert_array_equal(default[0], barwise[0])
    np.testing.assert_array_equal(default[1], barwise[1])
    assert np.all(np.isin(default[0][1:-1], DOWNBEATS))
    # The evaluation finds the default estimations, and the ones of the beats
    msaf.process(song, barwise=False, **params)
    beats = msaf.io.read_estimations(
        FileStruct(song).est_file,
        **msaf.io.get_configuration("pcp", False, False, "cbm", "fmc2d", barwise=False),
        boundaries_id="cbm",
        labels_id="fmc2d",
        hier=False,
    )
    assert len(beats[0]) > 0


def test_cbm_config(song, cache, estimator):
    """The type of features is read from the config, if there's one."""
    config = msaf.io.get_configuration("pcp", False, False, "cbm", None)
    params = dict(boundaries_id="cbm", labels_id=None, cache_dir=cache)
    times, _ = msaf.process(song, config=config, **params)
    np.testing.assert_array_equal(times, msaf.process(song, **params)[0])


def test_cbm_without_estimator(song, monkeypatch):
    msaf.downbeats._get_model.cache_clear()
    monkeypatch.setitem(sys.modules, "beat_this.inference", None)
    with pytest.raises(DownbeatEstimatorNotFound, match="barwise=False"):
        msaf.process(song, boundaries_id="cbm")
    times, _ = msaf.process(song, boundaries_id="cbm", barwise=False)
    assert len(times) > 2


def test_barwise_keys_exist():
    """barwise_config only changes parameters that the algorithm has."""
    ids = msaf.io.get_all_boundary_algorithms() + msaf.io.get_all_label_algorithms()
    for algo_id in ids:
        algorithm = msaf.algorithms.get_algorithm(algo_id)
        assert set(algorithm.barwise_config) <= set(algorithm.default_config)


def test_estimate_downbeats(monkeypatch):
    """Beat This! is loaded once, and only its downbeats are used."""
    loaded = []

    class Audio2Beats:
        def __init__(self, checkpoint_path, device, dbn):
            loaded.append((checkpoint_path, device, dbn))

        def __call__(self, audio, sr):
            return np.arange(0, len(audio) / sr, 0.5), np.arange(0, len(audio) / sr, 2)

    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False)
    )
    inference = types.SimpleNamespace(Audio2Beats=Audio2Beats)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "beat_this", types.ModuleType("beat_this"))
    monkeypatch.setitem(sys.modules, "beat_this.inference", inference)
    msaf.downbeats._get_model.cache_clear()
    try:
        for _ in range(2):
            downbeats = msaf.downbeats.estimate_downbeats(
                np.zeros(8000), 1000, "small0"
            )
            np.testing.assert_allclose(downbeats, [0, 2, 4, 6])
    finally:
        msaf.downbeats._get_model.cache_clear()
    assert loaded == [("small0", "cpu", False)]


def test_no_audio(tmp_path):
    with pytest.raises(NoAudioFileError):
        PCP(FileStruct(str(tmp_path / "no.mp3")), FeatureTypes.est_barwise).features


def test_downbeats_not_saved(song, tmp_path, estimator, monkeypatch, caplog):
    """The features are still returned if the downbeats can't be saved."""
    monkeypatch.setattr(msaf.config, "cache_dir", str(tmp_path / "cache"))
    PCP(FileStruct(song), FeatureTypes.est_beatsync).features

    def write(self, out_json):
        raise PermissionError("read-only")

    monkeypatch.setattr(Features, "_write_json", write)
    assert len(PCP(FileStruct(song), FeatureTypes.est_barwise).features) > 0
    assert "Couldn't save the downbeats" in caplog.text
