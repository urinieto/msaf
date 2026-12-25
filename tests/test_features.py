import json
import os
import shutil
import warnings
from enum import Enum

import jams
import librosa
import numpy as np
import pytest
from pytest import raises

# Msaf imports
import msaf
from msaf.base import FeatureTypes
from msaf.exceptions import (
    FeatureParamsError,
    FeaturesNotFound,
    FeatureTypeNotFound,
    NoAudioFileError,
)
from msaf.features import CQT, MFCC, PCP, Features, LogMel, Mel, Tempogram, Tonnetz
from msaf.input_output import FileStruct

# Global vars
audio_file = os.path.join("fixtures", "chirp.mp3")
file_struct = FileStruct(audio_file)
file_struct.ref_file = os.path.join("fixtures", "chirp.jams")
msaf.utils.ensure_dir("features")
features_file = os.path.join("features", "chirp.json")
file_struct.features_file = features_file
try:
    os.remove(features_file)
except OSError:
    pass


def test_registry():
    """All the features should be in the features register."""
    assert CQT.get_id() in msaf.base.features_registry.keys()
    assert PCP.get_id() in msaf.base.features_registry.keys()
    assert Tonnetz.get_id() in msaf.base.features_registry.keys()
    assert MFCC.get_id() in msaf.base.features_registry.keys()
    assert Tempogram.get_id() in msaf.base.features_registry.keys()


def run_framesync(features_class):
    """Runs the framesync features for the given features class with the
    default parameters, and checks that it correctly saved the information in
    the json file."""
    feat_type = FeatureTypes.framesync
    feats = features_class(file_struct, feat_type).features
    assert os.path.isfile(file_struct.features_file)
    with open(file_struct.features_file) as f:
        data = json.load(f)
    assert features_class.get_id() in data.keys()
    assert "framesync" in data[features_class.get_id()].keys()
    assert "est_beatsync" in data[features_class.get_id()].keys()
    assert "ann_beatsync" in data[features_class.get_id()].keys()
    assert "est_multibeat" in data[features_class.get_id()].keys()
    assert "ann_multibeat" in data[features_class.get_id()].keys()
    read_feats = np.array(data[features_class.get_id()]["framesync"])
    assert np.array_equal(feats, read_feats)


def run_ref_power(features_class):
    feats = features_class(file_struct, FeatureTypes.framesync, ref_power="max")
    assert feats.ref_power == np.amax
    feats = features_class(file_struct, FeatureTypes.framesync, ref_power="min")
    assert feats.ref_power == np.amin
    feats = features_class(file_struct, FeatureTypes.framesync, ref_power="median")
    assert feats.ref_power == np.median


def test_standard_cqt():
    """CQT features should run and create the proper entry in the json file."""
    run_framesync(CQT)


def test_ref_power_cqt():
    """Test for different possible parameters for the ref_power of the cqt."""
    run_ref_power(CQT)


def test_wrong_ref_power_cqt():
    """Test for wrong parameters for ref_power of the cqt."""
    with raises(FeatureParamsError):
        CQT(file_struct, FeatureTypes.framesync, ref_power="caca")


def test_standard_pcp():
    """PCP features should run and create the proper entry in the json file."""
    run_framesync(PCP)


def test_standard_mfcc():
    """MFCC features should run and create the proper entry in the json
    file."""
    run_framesync(MFCC)


def test_standard_tonnetz():
    """Tonnetz features should run and create the proper entry in the json
    file."""
    run_framesync(Tonnetz)


def test_ref_power_mfcc():
    """Test for different possible parameters for the ref_power of the mfcc."""
    run_ref_power(MFCC)


def test_wrong_ref_power_mfcc():
    """Test for wrong parameters for ref_power of the mfcc."""
    with raises(FeatureParamsError):
        MFCC(file_struct, FeatureTypes.framesync, ref_power="caca")


def test_standard_tempogram():
    """Tempogram features should run and create the proper entry in the json
    file."""
    run_framesync(Tempogram)


def test_metadata():
    """The metadata of the json file should be correct."""
    # Note: The json file should have been created with previous tests
    with open(file_struct.features_file) as f:
        data = json.load(f)
    assert "metadata" in data.keys()
    metadata = data["metadata"]
    assert "timestamp" in metadata.keys()
    assert metadata["versions"]["numpy"] == np.__version__
    assert metadata["versions"]["msaf"] == msaf.__version__
    assert metadata["versions"]["librosa"] == librosa.__version__


def test_change_local_cqt_paramaters():
    """The features should be correctly updated if parameters of CQT are
    updated."""
    feat_type = FeatureTypes.framesync
    CQT(file_struct, feat_type, n_bins=70).features
    assert os.path.isfile(file_struct.features_file)
    with open(file_struct.features_file) as f:
        data = json.load(f)
    assert CQT.get_id() in data.keys()

    # These should be here from previous tests
    assert MFCC.get_id() in data.keys()
    assert Tonnetz.get_id() in data.keys()
    assert Tempogram.get_id() in data.keys()
    assert PCP.get_id() in data.keys()
    assert "framesync" in data[CQT.get_id()].keys()
    assert "est_beatsync" in data[CQT.get_id()].keys()
    assert "ann_beatsync" in data[CQT.get_id()].keys()


def test_change_global_paramaters():
    """The features should be correctly updated if global parameters
    updated."""
    feat_type = FeatureTypes.framesync
    CQT(file_struct, feat_type, sr=11025).features
    assert os.path.isfile(file_struct.features_file)
    with open(file_struct.features_file) as f:
        data = json.load(f)
    assert CQT.get_id() in data.keys()

    # These should have disappeared, since we now have new global parameters
    assert MFCC.get_id() not in data.keys()
    assert Tonnetz.get_id() not in data.keys()
    assert Tempogram.get_id() not in data.keys()
    assert PCP.get_id() not in data.keys()
    assert "framesync" in data[CQT.get_id()].keys()
    assert "est_beatsync" in data[CQT.get_id()].keys()
    assert "ann_beatsync" in data[CQT.get_id()].keys()


def test_no_audio():
    """The features should be returned even without having an audio file if
    they have been previously been computed."""
    # This file doesn't exist
    no_audio_file_struct = FileStruct("fixtures/chirp_noaudio.mp3")
    no_audio_file_struct.features_file = "features/chirp_noaudio.json"
    feat_type = FeatureTypes.framesync
    CQT(no_audio_file_struct, feat_type, sr=22050).features
    assert os.path.isfile(no_audio_file_struct.features_file)
    with open(no_audio_file_struct.features_file) as f:
        data = json.load(f)
    assert CQT.get_id() in data.keys()


def test_no_audio_no_params():
    """The features should raise a NoFileAudioError if different parameters
    want to be explored and no audio file is found."""
    # This file doesn't exist
    no_audio_file_struct = FileStruct("fixtures/chirp_noaudio.mp3")
    no_audio_file_struct.features_file = "features/chirp_noaudio.json"
    feat_type = FeatureTypes.framesync
    with raises(NoAudioFileError):
        CQT(no_audio_file_struct, feat_type, sr=11025).features


def test_no_audio_no_features():
    """The features should raise a NoFileAudioError if no features nor audio
    files are found."""
    # This file doesn't exist
    no_audio_file_struct = FileStruct("fixtures/caca.mp3")
    feat_type = FeatureTypes.framesync
    with raises(NoAudioFileError):
        CQT(no_audio_file_struct, feat_type, sr=11025).features


def test_ann_features():
    """Testing the annotated beat synchornized features."""
    CQT(file_struct, FeatureTypes.ann_beatsync, sr=11025).features


def test_wrong_ann_features():
    """Trying to get annotated features when no annotated beats are found."""
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    my_file_struct.features_file = os.path.join("features", "no_file.json")
    cqt = CQT(my_file_struct, FeatureTypes.ann_beatsync, sr=11025)
    with raises(FeatureTypeNotFound):
        cqt.features


def test_wrong_ann_frame_times():
    """Trying to get annotated frametimes when no annotated beats are found."""
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    my_file_struct.features_file = os.path.join("features", "no_file.json")
    cqt = CQT(my_file_struct, FeatureTypes.ann_beatsync, sr=11025)
    with raises(FeatureTypeNotFound):
        cqt.frame_times


def test_wrong_type_features():
    """Trying to use custom type for features."""
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    my_file_struct.features_file = os.path.join("features", "no_file.json")
    FeatureTypes2 = Enum("FeatureTypes", "framesync1 est_beatsync ann_beatsync")
    cqt = CQT(my_file_struct, FeatureTypes2.framesync1, sr=11025)
    with raises(FeatureTypeNotFound):
        cqt.features


def test_wrong_type_frame_times():
    """Trying to use custom type for frame times."""
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    my_file_struct.features_file = os.path.join("features", "no_file.json")
    FeatureTypes2 = Enum("FeatureTypes", "framesync1 est_beatsync ann_beatsync")
    cqt = CQT(my_file_struct, FeatureTypes2.framesync1, sr=11025)
    with raises(FeatureTypeNotFound):
        cqt.frame_times


def test_read_ann_beats_old_jams():
    """Trying to read an old jams file."""
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    my_file_struct.ref_file = os.path.join("fixtures", "old_jams.jams")
    pcp = PCP(my_file_struct, FeatureTypes.ann_beatsync, sr=11025)
    times, frames = pcp.read_ann_beats()
    assert times is None
    assert frames is None


def _invalid_references(tmp_path):
    """Copy of the chirp references with an annotation that doesn't follow
    its schema (like the SALAMI labels of some SPAM references)."""
    with open(os.path.join("fixtures", "chirp.jams")) as f:
        jam = json.load(f)
    segments = json.loads(json.dumps(jam["annotations"][0]))
    segments["namespace"] = "segment_salami_lower"
    segments["data"] = [
        {"time": 0.0, "duration": 1.0, "value": "ZZZZZ", "confidence": None}
    ]
    jam["annotations"].append(segments)
    ref_file = tmp_path / "chirp.jams"
    with open(ref_file, "w") as f:
        json.dump(jam, f)
    return str(ref_file)


@pytest.mark.parametrize("validation", ["warn", "none"])
def test_read_ann_beats_invalid_annotation(tmp_path, monkeypatch, validation):
    """Invalid annotations don't prevent reading the beats, and only warn
    when validating."""
    monkeypatch.setattr(msaf.config.dataset, "references_validation", validation)
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    my_file_struct.ref_file = _invalid_references(tmp_path)
    pcp = PCP(my_file_struct, FeatureTypes.ann_beatsync, sr=11025)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        times, frames = pcp.read_ann_beats()
    schema_warnings = [x for x in w if "ZZZZZ" in str(x.message)]
    assert len(schema_warnings) == (validation == "warn")
    ref_times, _ = PCP(
        file_struct, FeatureTypes.ann_beatsync, sr=11025
    ).read_ann_beats()
    np.testing.assert_array_equal(times, ref_times)


def test_read_ann_beats_invalid_annotation_strict(tmp_path, monkeypatch):
    """Invalid annotations raise an error with strict validation."""
    monkeypatch.setattr(msaf.config.dataset, "references_validation", "strict")
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    my_file_struct.ref_file = _invalid_references(tmp_path)
    pcp = PCP(my_file_struct, FeatureTypes.ann_beatsync, sr=11025)
    with raises(jams.SchemaError):
        pcp.read_ann_beats()


def test_frame_times_old_jams():
    """Trying to use invalid jams file."""
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    my_file_struct.ref_file = os.path.join("fixtures", "old_jams.jams")
    pcp = PCP(my_file_struct, FeatureTypes.ann_beatsync, sr=11025)
    with raises(FeatureTypeNotFound):
        pcp.frame_times


def test_frame_times_framesync():
    """Checking frame times of framesync type of features."""
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    pcp = PCP(my_file_struct, FeatureTypes.framesync, sr=11025)
    times = pcp.frame_times
    assert isinstance(times, np.ndarray)


def test_frame_times_no_annotations():
    """Checking frame times when there are no beat annotations."""
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    my_file_struct.ref_file = os.path.join("fixtures", "old_jams.jams")
    pcp = PCP(my_file_struct, FeatureTypes.ann_beatsync, sr=11025)
    with raises(FeatureTypeNotFound):
        pcp.frame_times


def test_wrong_frame_times():
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    pcp = PCP(my_file_struct, FeatureTypes.ann_beatsync, sr=11025)
    pcp.feat_types = "wrong"
    with raises(FeatureTypeNotFound):
        pcp.frame_times


def test_global_get_id():
    with raises(NotImplementedError):
        Features.get_id()


def test_global_compute_features():
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    feats = Features(my_file_struct, 11025, 1024, FeatureTypes.framesync)
    with raises(NotImplementedError):
        feats.compute_features()


def test_select_features():
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    feature = Features.select_features("pcp", my_file_struct, False, True)
    assert isinstance(feature, PCP)
    assert feature.feat_type == FeatureTypes.framesync

    feature = Features.select_features("mfcc", my_file_struct, False, False)
    assert isinstance(feature, MFCC)
    assert feature.feat_type == FeatureTypes.est_beatsync

    feature = Features.select_features("cqt", my_file_struct, True, False)
    assert isinstance(feature, CQT)
    assert feature.feat_type == FeatureTypes.ann_beatsync

    feature = Features.select_features(
        "mfcc", my_file_struct, False, False, multibeat=True
    )
    assert isinstance(feature, MFCC)
    assert feature.feat_type == FeatureTypes.est_multibeat

    feature = Features.select_features(
        "cqt", my_file_struct, True, False, multibeat=True
    )
    assert isinstance(feature, CQT)
    assert feature.feat_type == FeatureTypes.ann_multibeat


def test_wrong_select_features():
    with raises(FeatureTypeNotFound):
        Features.select_features("cqt", None, True, True)


def test_read_features_wrong_fun():
    my_file_struct = FileStruct("01_-_Come_Together.wav")
    my_file_struct.features_file = os.path.join("fixtures", "01_-_Come_Together.json")
    mfcc = MFCC(my_file_struct, FeatureTypes.est_beatsync, sr=22050)
    mfcc.ref_power = np.mean
    with raises(FeatureParamsError):
        mfcc.read_features()


@pytest.mark.parametrize(
    "beat_frames, starts",
    [
        ([3, 6], [0, 3, 6]),
        ([0, 3, 6], [0, 3, 6]),
        ([3, 6, 9], [0, 3, 6, 9]),
        ([3, 6, 6, 20], [0, 3, 6]),
        ([], []),
    ],
)
def test_beatsync_times(beat_frames, starts):
    """Each beat-synchronous time is the start of the frames averaged into
    the corresponding beat-synchronous frame."""
    pcp = PCP(file_struct, FeatureTypes.est_beatsync, sr=11025)
    pcp._framesync_features = np.random.random((10, 12))
    beat_frames = np.asarray(beat_frames, dtype=int)
    beat_times = librosa.frames_to_time(beat_frames, sr=11025, hop_length=1024)
    # Times of the beats between frames, to check that these are kept
    beat_times = beat_times + 0.01

    feats = pcp.compute_beat_sync_features(beat_frames, pad=True)
    times = pcp._compute_beatsync_times(beat_times, beat_frames)

    assert len(times) == len(feats)
    expected = librosa.frames_to_time(np.asarray(starts), sr=11025, hop_length=1024)
    expected[1:] += 0.01
    assert np.allclose(times, expected)
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else 10
        assert np.allclose(feats[i], pcp._framesync_features[start:end].mean(axis=0))


@pytest.mark.parametrize(
    "audio, feat_type, beats_attr",
    [
        (
            os.path.join("fixtures", "Sargon_test", "audio", "Mindless_cut.mp3"),
            FeatureTypes.est_beatsync,
            "_est_beats_times",
        ),
        (
            os.path.join("fixtures", "chirp.mp3"),
            FeatureTypes.ann_beatsync,
            "_ann_beats_times",
        ),
    ],
)
def test_frame_times_beatsync(tmp_path, audio, feat_type, beats_attr):
    """The beat-synchronous frames start at 0 and then at each beat, both
    when computing the features and when reading them from a file."""
    my_file_struct = FileStruct(audio)
    my_file_struct.ref_file = os.path.join("fixtures", "chirp.jams")
    my_file_struct.features_file = str(tmp_path / "features.json")
    for _ in range(2):  # Compute, then read
        pcp = PCP(my_file_struct, feat_type, sr=11025)
        feats, times = pcp.features, pcp.frame_times
        beats = getattr(pcp, beats_attr)
        assert len(times) == len(feats) > 0
        assert times[0] == 0
        assert np.allclose(times[1:], beats[beats > 0][: len(times) - 1])


@pytest.fixture
def song(tmp_path):
    """A copy of a song, in its own dataset."""
    path = tmp_path / "audio" / "song.mp3"
    path.parent.mkdir()
    shutil.copyfile(
        os.path.join("fixtures", "Sargon_test", "audio", "Mindless_cut.mp3"), path
    )
    return str(path)


def count_calls(monkeypatch, module, name):
    """Counts how many times a function is called."""
    calls = []
    function = getattr(module, name)

    def wrapper(*args, **kwargs):
        calls.append(name)
        return function(*args, **kwargs)

    monkeypatch.setattr(module, name, wrapper)
    return calls


def all_files(path):
    return sorted(p.name for p in path.rglob("*") if p.is_file())


def test_features_are_not_saved_by_default(song, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert FileStruct(song).features_file is None
    msaf.process(song, boundaries_id="foote")
    msaf.process(str(tmp_path), boundaries_id="foote", n_jobs=1)
    assert all_files(tmp_path) == ["song.jams", "song.mp3"]
    assert not (tmp_path / "features").exists()


@pytest.mark.parametrize("collection", [False, True])
def test_cache_dir(song, tmp_path, monkeypatch, collection):
    """The features are only computed once, and the results are the same with
    and without a cache."""
    loads = count_calls(monkeypatch, librosa, "load")
    cache = tmp_path / "new" / "cache"
    params = dict(boundaries_id="scluster", labels_id="scluster", n_jobs=1)

    def run(**kwargs):
        res = msaf.process(str(tmp_path) if collection else song, **params, **kwargs)
        return res[0] if collection else res

    times, labels = run()
    # scluster uses PCP and MFCC, which share the audio
    assert len(loads) == 1
    for n_loads in (2, 2):  # Computes them, and then reads them
        cached_times, cached_labels = run(cache_dir=str(cache))
        assert len(loads) == n_loads
        assert np.array_equal(times, cached_times)
        assert np.array_equal(labels, cached_labels)
    assert all_files(cache) == ["song.json"]


def test_cache_dir_config(song, tmp_path, monkeypatch):
    monkeypatch.setattr(msaf.config, "cache_dir", str(tmp_path / "cache"))
    assert FileStruct(song).features_file == str(tmp_path / "cache" / "song.json")
    # The argument has priority
    assert FileStruct(song, "other").features_file == os.path.join("other", "song.json")
    assert FileStruct(song, "").features_file is None


def test_cache_of_another_audio(song, tmp_path):
    """Two audio files with the same name don't share their features."""
    cache = str(tmp_path / "cache")
    other = tmp_path / "other" / "song.mp3"
    other.parent.mkdir()
    shutil.copyfile(audio_file, other)
    for path in (song, str(other), song):
        cached = MFCC(FileStruct(path, cache), FeatureTypes.framesync).features
        computed = MFCC(FileStruct(path), FeatureTypes.framesync).features
        assert np.array_equal(cached, computed)


def test_broken_cache(song, tmp_path):
    """Incomplete files are computed again."""
    fs = FileStruct(song, str(tmp_path))
    with open(fs.features_file, "w") as f:
        f.write('{"globals": {"dur"')
    MFCC(fs, FeatureTypes.framesync).features
    MFCC(FileStruct(song, str(tmp_path)), FeatureTypes.framesync).read_features()


def test_unwritable_cache(song, tmp_path, caplog):
    """The features are still computed if they can't be saved."""
    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("")
    feats = MFCC(FileStruct(song, str(not_a_dir)), FeatureTypes.framesync).features
    assert feats.shape[1] == 14
    assert "Couldn't save the features" in caplog.text


def test_features_in_memory(song, monkeypatch):
    """The features of the same file share the audio and the beats, but not
    the features with other parameters."""
    calls = [
        count_calls(monkeypatch, librosa, "load"),
        count_calls(monkeypatch, librosa.beat, "beat_track"),
        count_calls(monkeypatch, librosa.effects, "hpss"),
        count_calls(monkeypatch, librosa.feature, "mfcc"),
    ]
    fs = FileStruct(song)
    mfcc = MFCC(fs, FeatureTypes.est_beatsync)
    first = mfcc.features
    PCP(fs, FeatureTypes.framesync).features
    assert [len(c) for c in calls] == [1, 1, 1, 1]
    # Modifying the features doesn't affect the ones in memory
    mfcc.framesync_features[:] = 0
    assert np.array_equal(MFCC(fs, FeatureTypes.est_beatsync).features, first)
    assert len(calls[3]) == 1
    assert MFCC(fs, FeatureTypes.framesync, n_mfcc=5).features.shape[1] == 5
    assert [len(c) for c in calls] == [1, 1, 1, 2]
    fs.clear_memory()
    MFCC(fs, FeatureTypes.framesync).features
    assert [len(c) for c in calls] == [2, 2, 2, 3]


def test_log_mel_beatsync(song):
    """The log-Mel features have the same frames as the Mel ones."""
    fs = FileStruct(song)
    for feat_type in (FeatureTypes.framesync, FeatureTypes.est_beatsync):
        mel, log_mel = Mel(fs, feat_type), LogMel(fs, feat_type)
        assert log_mel.features.shape == mel.features.shape
    log_mel = LogMel(fs, FeatureTypes.framesync).features
    mel = Mel(fs, FeatureTypes.framesync).features
    assert np.allclose(log_mel, librosa.power_to_db(mel))


def test_wrong_ann_multibeat_features():
    """Multibeat features of annotated beats, when there aren't any."""
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    my_file_struct.ref_file = os.path.join("fixtures", "no_references.jams")
    pcp = PCP(my_file_struct, FeatureTypes.ann_multibeat, sr=11025)
    with raises(FeatureTypeNotFound, match="no annotated beats"):
        pcp.features


def test_select_unknown_features():
    my_file_struct = FileStruct(os.path.join("fixtures", "chirp.mp3"))
    with raises(FeaturesNotFound, match="caca"):
        Features.select_features("caca", my_file_struct, False, True)


def test_features_with_unhashable_parameters(song):
    """They're computed again, as they can't be compared."""
    pcp = PCP(FileStruct(song), FeatureTypes.framesync)
    pcp.some_array = [1, 2]
    calls = []
    for _ in range(2):
        pcp._remember_features(lambda: calls.append(1))
    assert len(calls) == 2
