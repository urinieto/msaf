import logging
import os
import types

import numpy as np
import numpy.testing as npt
import pytest

import msaf
from msaf.algorithms.olda import segmenter as olda

audio_file = os.path.join("fixtures", "chirp.mp3")


def _segmenter(monkeypatch, F, dur, **config):
    """OLDA segmenter whose features are F (dims x frames) and dur."""
    monkeypatch.setattr(olda, "features", lambda *args, **kwargs: (F, dur))
    config.setdefault("transform", None)
    return olda.Segmenter(msaf.io.FileStruct(audio_file), **config)


def test_more_segments_than_frames():
    """A long duration with few frames asks for more segments than frames."""
    F = np.random.default_rng(0).normal(size=(20, 4))
    kmin, kmax = olda.get_num_segs(60)
    assert kmax > F.shape[1]
    est_idxs = olda.get_segments(F, kmin=kmin, kmax=kmax)
    assert est_idxs[0] == 0 and est_idxs[-1] == F.shape[1] - 1


@pytest.mark.parametrize("hier", [False, True])
def test_long_duration_few_frames(monkeypatch, hier):
    F = np.random.default_rng(0).normal(size=(olda.load_transform(None).shape[0], 4))
    S = _segmenter(monkeypatch, F, 60)
    est_idxs, _ = S.processHierarchical() if hier else S.processFlat()
    layers = est_idxs if hier else [est_idxs]
    for idxs in layers:
        assert idxs[0] == 0 and idxs[-1] == F.shape[1] - 1


@pytest.mark.parametrize("hier", [False, True])
def test_too_few_frames(monkeypatch, caplog, hier):
    F = np.ones((olda.load_transform(None).shape[0], 1))
    S = _segmenter(monkeypatch, F, 0.5)
    with caplog.at_level(logging.WARNING):
        est_idxs, _ = S.processHierarchical() if hier else S.processFlat()
    assert "too few to segment" in caplog.text
    npt.assert_array_equal(est_idxs[0] if hier else est_idxs, [0, 0])


@pytest.mark.parametrize("hier", [False, True])
def test_errors_are_not_hidden(monkeypatch, tmp_path, hier):
    """A wrong transform raises instead of being reported as a short file (#72)."""
    transform = tmp_path / "wrong_transform.npy"
    np.save(transform, np.eye(3))
    F = np.random.default_rng(0).normal(size=(olda.load_transform(None).shape[0], 50))
    S = _segmenter(monkeypatch, F, 60, transform=str(transform))
    with pytest.raises(ValueError):
        S.processHierarchical() if hier else S.processFlat()


@pytest.mark.parametrize("n_frames", [12, 40])
def test_features_short_track(monkeypatch, n_frames):
    """Short tracks have fewer repetition components than N_REP, which are
    padded so that the features match the dimensions of the transform."""
    rng = np.random.default_rng(0)
    dur = n_frames * 0.5
    feats = {
        "pcp": rng.random((n_frames, olda.N_CHROMA)),
        "mfcc": rng.normal(size=(n_frames, olda.N_MFCC)),
    }
    cached = {k: v.copy() for k, v in feats.items()}

    def select_features(feature, *args, **kwargs):
        return types.SimpleNamespace(
            features=feats[feature],
            frame_times=np.arange(n_frames) * 0.5,
            dur=dur,
        )

    monkeypatch.setattr(olda.Features, "select_features", select_features)
    X, _ = olda.features(msaf.io.FileStruct(audio_file))
    assert X.shape == (olda.load_transform(None).shape[0], n_frames)
    # The cached features are not modified
    for k in feats:
        npt.assert_array_equal(feats[k], cached[k])
