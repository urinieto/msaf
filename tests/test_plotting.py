"""Tests of the plots."""
import os
import shutil

import matplotlib
import numpy as np
import numpy.testing as npt
import pytest

import msaf
from msaf import plotting
from msaf.algorithms.interface import algorithms_registry

matplotlib.use("Agg")

REF_TIMES = np.array([0.0, 4.0, 10.0])
EST_TIMES = np.array([0.0, 5.0, 10.0])


@pytest.fixture(autouse=True)
def plt():
    import matplotlib.pyplot as plt

    plt.close("all")
    yield plt
    plt.close("all")


def names(plt):
    return [label.get_text() for label in plt.gca().get_yticklabels()]


def lines(plt, color):
    """Times of the vertical lines of the given color."""
    return [
        line.get_xdata()[0] for line in plt.gca().lines if line.get_color() == color
    ]


def test_all_algorithms_have_a_name():
    algo_ids = {
        algo_id
        for algo_id, algorithm in algorithms_registry.items()
        # Not the ones defined in other tests
        if algorithm.__module__.startswith("msaf.")
    }
    assert "scluster" in algo_ids
    assert algo_ids <= set(plotting.translate_ids)


def test_plot_boundaries(plt, tmp_path):
    algo_ids = ["scluster", "my_algorithm"]
    output_file = tmp_path / "plot.png"
    plotting.plot_boundaries(
        [REF_TIMES, EST_TIMES, EST_TIMES[[0, 2]]],
        "some/song.jams",
        algo_ids=algo_ids,
        output_file=str(output_file),
    )
    assert names(plt) == ["GT", "SCluster", "my_algorithm"]
    assert plt.gca().get_title() == "song"
    npt.assert_allclose(lines(plt, "g"), REF_TIMES)
    npt.assert_allclose(lines(plt, "b"), [0, 5, 10, 0, 10])
    assert output_file.stat().st_size > 0
    # The input isn't modified
    assert algo_ids == ["scluster", "my_algorithm"]


def test_plot_labels(plt):
    all_labels = [["verse", "chorus"], ["a", "a"]]
    plotting.plot_labels(
        all_labels, REF_TIMES, "song.jams", algo_ids=["fmc2d"], title="Title"
    )
    assert names(plt) == ["GT", "2D-FMC"]
    assert plt.gca().get_title() == "Title"
    # Same color for the same label, for each algorithm
    colors = [patch.get_facecolor() for patch in plt.gca().patches]
    assert len(colors) == 4
    assert colors[0] != colors[1]
    assert colors[2] == colors[3]
    assert all_labels == [["verse", "chorus"], ["a", "a"]]


def test_plot_single_label(plt):
    plotting.plot_labels([["a", "a"], ["b", "b"]], REF_TIMES, "s.jams", ["fmc2d"])
    assert len({patch.get_facecolor() for patch in plt.gca().patches}) == 1


@pytest.fixture
def estimations(tmp_path):
    """Estimations of two algorithms, saved by MSAF."""
    audio = tmp_path / "audio" / "chirp.mp3"
    audio.parent.mkdir()
    shutil.copyfile(os.path.join("fixtures", "chirp.mp3"), audio)
    file_struct = msaf.io.FileStruct(str(audio))
    os.makedirs(os.path.dirname(file_struct.est_file))
    features = msaf.features.PCP(file_struct, msaf.base.FeatureTypes.framesync)
    features.features  # to compute the duration
    for boundaries_id, labels_id in (("sf", "fmc2d"), ("foote", "scluster")):
        msaf.io.save_estimations(
            file_struct,
            EST_TIMES,
            np.array([0, 1]),
            boundaries_id,
            labels_id,
            features=features,
            hier=False,
        )
    return file_struct


def test_algorithms_of_the_estimations(plt, estimations):
    """By default, all the algorithms in the file."""
    plotting.plot_boundaries([REF_TIMES, EST_TIMES, EST_TIMES], estimations.est_file)
    assert names(plt) == ["GT", "SF", "Ckboard"]
    plt.close("all")
    plotting.plot_labels([["a", "b"]] * 3, REF_TIMES, estimations.est_file)
    assert names(plt) == ["GT", "2D-FMC", "SCluster"]


def test_plot_one_track_without_references(plt, estimations, caplog):
    plotting.plot_one_track(estimations, EST_TIMES, np.array([0, 1]), "sf", "fmc2d")
    assert "No references found" in caplog.text
    assert names(plt) == ["sf + fmc2d"]
    assert len(plt.gca().patches) == 2
