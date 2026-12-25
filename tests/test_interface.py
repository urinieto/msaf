"""Tests of the interface of the algorithms."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import msaf
from msaf.algorithms import BoundaryMixin, LabelMixin, SegmenterInterface, interface
from msaf.exceptions import NoHierBoundaryError, WrongAlgorithmID

SONG = os.path.join("fixtures", "Sargon_test", "audio", "Mindless_cut.mp3")
# In the repository, whether MSAF is installed or not
EXAMPLES = [
    os.path.abspath(os.path.join(path, "..", "examples", "custom_segmenter.py"))
    for path in (os.getcwd(), os.path.dirname(msaf.__file__))
]
EXAMPLE = next(filter(os.path.isfile, EXAMPLES), None)


@pytest.fixture
def registry(monkeypatch):
    """A copy of the registry, so that the new algorithms are only available
    during the test."""
    copy = dict(interface.algorithms_registry)
    monkeypatch.setattr(interface, "algorithms_registry", copy)
    return copy


def test_all_algorithms():
    assert set(msaf.get_all_boundary_algorithms()) == {
        *(
            "cbm",
            "cc",
            "cnmf",
            "cnn",
            "foote",
            "olda",
            "scluster",
            "sf",
            "siplca",
            "vmo",
        )
    }
    assert set(msaf.get_all_label_algorithms()) == {
        *("cc", "cnmf", "fmc2d", "scluster", "siplca", "vmo")
    }
    hierarchical = interface.get_algorithm_ids(interface.HierarchicalMixin)
    assert set(hierarchical) == {"olda", "scluster", "vmo"}


def test_custom_algorithm(registry):
    """An algorithm is available when it's defined."""

    class TwoSegments(BoundaryMixin, SegmenterInterface):
        algo_id = "two_segments"
        default_config = {"split": 0.5}

        def processFlat(self):
            n_frames = len(self._preprocess())
            split = int(n_frames * self.config["split"])
            return self._postprocess(np.array([0, split, n_frames - 1]))

    assert "two_segments" in msaf.get_all_boundary_algorithms()
    assert "two_segments" not in msaf.get_all_label_algorithms()
    params = dict(boundaries_id="two_segments", framesync=True)
    times, labels = msaf.process(SONG, labels_id=None, **params)
    assert times[1] == pytest.approx(times[-1] / 2, abs=0.1)
    np.testing.assert_array_equal(labels, [-1, -1])
    _, labels = msaf.process(SONG, labels_id="fmc2d", **params)
    assert len(labels) == 2 and min(labels) >= 0


def test_base_class_is_not_registered(registry):
    before = set(registry)

    class Base(BoundaryMixin, SegmenterInterface):
        pass

    class Child(Base):
        algo_id = "child"

    class Grandchild(Child):
        """Without its own identifier, it doesn't replace its parent."""

    assert set(registry) == before | {"child"}
    assert registry["child"] is Child


def test_alias():
    """The previous name of cc is still available, but not listed."""
    assert interface.get_algorithm("levy") is interface.get_algorithm("cc")
    assert "levy" not in msaf.get_all_boundary_algorithms()
    # Both are the same algorithm, so their parameters don't overlap
    config = msaf.io.get_configuration("pcp", False, False, "levy", "cc")
    assert config == msaf.io.get_configuration("pcp", False, False, "cc", "cc")


def test_wrong_algorithms():
    with pytest.raises(WrongAlgorithmID, match="available ones are: cbm, cc"):
        msaf.process(SONG, boundaries_id="fake")
    with pytest.raises(WrongAlgorithmID, match="can not identify boundaries"):
        interface.get_algorithm("fmc2d", BoundaryMixin)
    with pytest.raises(WrongAlgorithmID, match="can not label segments"):
        interface.get_algorithm("foote", LabelMixin)
    with pytest.raises(NoHierBoundaryError, match="foote"):
        msaf.process(SONG, boundaries_id="foote", hier=True)


def test_replacing_an_algorithm(registry, caplog):
    class Other(BoundaryMixin, SegmenterInterface):
        algo_id = "foote"

    assert interface.get_algorithm("foote") is Other
    assert "replaces" in caplog.text


@pytest.mark.skipif(EXAMPLE is None, reason="needs the examples")
def test_example_in_parallel(tmp_path):
    """An algorithm defined in a script also works in the other processes."""
    (tmp_path / "audio").mkdir()
    for name in ("a.mp3", "b.mp3", "c.mp3"):
        shutil.copyfile(SONG, tmp_path / "audio" / name)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(msaf.__file__))
    result = subprocess.run(
        [sys.executable, EXAMPLE, str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert len(list((tmp_path / "estimations").iterdir())) == 3
