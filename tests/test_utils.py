import copy
import functools
import hashlib
import os
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import librosa
import numpy as np
import pytest
import numpy.testing as npt

import msaf
from msaf import utils
from msaf.exceptions import WeightsDownloadError

# Global vars
audio_file = os.path.join("fixtures", "chirp.mp3")
sr = msaf.config.sample_rate
audio, fs = librosa.load(audio_file, sr=sr)
y_harmonic, y_percussive = librosa.effects.hpss(audio)


def test_synchronize_labels():
    old_bound_idxs = [
        0,
        82,
        150,
        268,
        342,
        353,
        463,
        535,
        616,
        771,
        833,
        920,
        979,
        1005,
    ]
    new_bound_idxs = [0, 229, 337, 854, 929, 994, 1004]
    labels = [4, 6, 2, 0, 0, 2, 5, 3, 0, 5, 1, 5, 1]
    N = 1005
    new_labels = msaf.utils.synchronize_labels(
        new_bound_idxs, old_bound_idxs, labels, N
    )
    assert len(new_labels) == len(new_bound_idxs) - 1
    assert set(new_labels) <= set(labels)


def test_synchronize_labels_majority():
    """Each new segment gets the label of most of its frames, instead of the
    median of the labels (which could be a label that doesn't exist)."""
    old_bound_idxs = [0, 5, 10]
    labels = [0, 2]
    N = 11
    # Frames 0-4 are 0, and 5-10 are 2 (the last frame is in the last segment)
    npt.assert_array_equal(
        msaf.utils.synchronize_labels([0, 10], old_bound_idxs, labels, N), [2]
    )
    npt.assert_array_equal(
        msaf.utils.synchronize_labels([0, 3, 10], old_bound_idxs, labels, N),
        [0, 2],
    )
    # Labels that aren't numbers
    npt.assert_array_equal(
        msaf.utils.synchronize_labels([0, 3, 10], old_bound_idxs, ["A", "B"], N),
        ["A", "B"],
    )


def test_get_num_frames():
    dur = 320.2
    anal = {"sample_rate": 22050, "hop_size": 512}
    n_frames = msaf.utils.get_num_frames(dur, anal)
    assert n_frames == int(dur * anal["sample_rate"] / anal["hop_size"])


def test_get_time_frames():
    dur = 1
    anal = {"sample_rate": 22050, "hop_size": 512}
    n_frames = msaf.utils.get_time_frames(dur, anal)
    assert n_frames.shape[0] == 43
    assert n_frames[0] == 0.0
    assert n_frames[-1] == 1.0


def test_align_end_hierarchies():
    def _test_equal_hier(hier_orig, hier_new):
        for layer_orig, layer_new in zip(hier_orig, hier_new):
            assert layer_orig == layer_new

    hier1 = [[0, 10, 20, 30], [0, 30]]
    hier2 = [[0, 5, 40, 50], [0, 50]]
    hier1_orig = copy.deepcopy(hier1)
    hier2_orig = copy.deepcopy(hier2)

    msaf.utils.align_end_hierarchies(hier1, hier2)

    _test_equal_hier(hier1_orig, hier1)
    _test_equal_hier(hier2_orig, hier2)


def test_lognormalize():
    # Just check that we're not overwriting data
    X = np.random.random((300, 10))
    X_orig = X.copy()
    Y = msaf.utils.lognormalize(X)
    assert not np.array_equal(X, Y)
    np.testing.assert_array_equal(X, X_orig)


def test_min_max_normalize():
    # Just check that we're not overwriting data
    X = np.random.random((300, 10))
    X_orig = X.copy()
    Y = msaf.utils.min_max_normalize(X)
    assert not np.array_equal(X, Y)
    np.testing.assert_array_equal(X, X_orig)


@pytest.mark.parametrize("norm_type", ["min_max", "log", np.inf, None])
def test_normalize(norm_type):
    """The features are not modified (they can be shared by the boundary
    and label algorithms), and the result is finite."""
    X = np.random.random((300, 10)) * 80 - 80  # Like a CQT in dB
    X_orig = X.copy()
    Y = msaf.utils.normalize(X, norm_type)
    np.testing.assert_array_equal(X, X_orig)
    assert Y.shape == X.shape and np.all(np.isfinite(Y))


def test_process_segmentation_level():
    """The last index maps to the end of the track, so no segment shorter
    than a frame is added at the end (#104)."""
    dur = 2.51
    # Beat-synchronous: the first frame time is after 0
    frame_times = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
    est_times, est_labels = msaf.utils.process_segmentation_level(
        np.array([0, 2, 4]), np.array([0, 1]), 5, frame_times, dur
    )
    npt.assert_array_equal(est_times, [0, 0.5, 1.5, dur])
    npt.assert_array_equal(est_labels, [2, 0, 1])

    # Frame-synchronous: the first frame time is 0
    frame_times = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    est_times, est_labels = msaf.utils.process_segmentation_level(
        np.array([0, 3, 5]), np.array([0, 1]), 6, frame_times, dur
    )
    npt.assert_array_equal(est_times, [0, 1.5, dur])
    npt.assert_array_equal(est_labels, [0, 1])


def _pid(item, offset, scale=1):
    return os.getpid(), (item + offset) * scale


def test_parallel_map():
    """The first item runs before the workers start, so that the functions that
    librosa compiles and stores aren't written by many processes at once."""
    pids, values = zip(*msaf.utils.parallel_map(_pid, range(6), 1, scale=2, n_jobs=2))
    assert list(values) == [2, 4, 6, 8, 10, 12]
    assert pids[0] == os.getpid()
    assert os.getpid() not in pids[1:]

    assert msaf.utils.parallel_map(_pid, [], 1) == []
    assert [v for _, v in msaf.utils.parallel_map(_pid, [3], 0, n_jobs=2)] == [3]


def test_librosa_is_compiled_before_the_workers(tmp_path):
    """The functions are compiled even if the first item doesn't use them
    (e.g., because its features are saved)."""
    code = """
import os
import subprocess
import sys
from msaf.utils import parallel_map

def n_compiled(_):
    files = [f for _, _, fs in os.walk(os.environ["NUMBA_CACHE_DIR"]) for f in fs]
    return sum(f.startswith("beat.") and f.endswith(".nbi") for f in files)

print(parallel_map(n_compiled, [0, 1], n_jobs=2)[0])
"""
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path))
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(msaf.__file__))
    output = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    assert int(output) > 0


@pytest.fixture
def server(tmp_path):
    """Serves the files of a directory, and returns it with its address."""
    folder = tmp_path / "server"
    folder.mkdir()
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(folder))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield folder, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def test_download_weights(server, tmp_path, monkeypatch):
    folder, address = server
    weights = folder / "weights.npz"
    weights.write_bytes(b"weights")
    sha256 = hashlib.sha256(b"weights").hexdigest()
    monkeypatch.setattr(msaf.config, "weights_dir", str(tmp_path / "saved"))
    path = utils.download_weights(f"{address}/weights.npz", sha256)
    assert path == str(tmp_path / "saved" / "weights.npz")
    with open(path, "rb") as f:
        assert f.read() == b"weights"

    # It's only downloaded once
    weights.unlink()
    assert utils.download_weights(f"{address}/weights.npz", sha256) == path

    # Files that don't exist, or that aren't the expected ones
    with pytest.raises(WeightsDownloadError, match="other.npz from another computer"):
        utils.download_weights(f"{address}/other.npz", sha256)
    (folder / "other.npz").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="hash"):
        utils.download_weights(f"{address}/other.npz", sha256)
    assert not (tmp_path / "saved" / "other.npz").exists()


def test_join_intervals():
    inters = np.array([[0, 10.00001], [10, 19.99999], [20, 30], [30.02, 40]])
    joined = utils.join_intervals(inters)
    # Only the rounding errors change
    npt.assert_array_equal(joined, [[0, 10], [10, 20], [20, 30], [30.02, 40]])
    assert inters[0, 1] == 10.00001
    npt.assert_array_equal(utils.join_intervals([[0, 10]]), [[0, 10]])
