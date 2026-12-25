import os
import shutil

import jams
import matplotlib
import matplotlib.style
import numpy as np
import numpy.testing as npt
import soundfile
from pytest import mark, raises

import msaf
from msaf.exceptions import FeaturesNotFound, NoAudioFileError, NoHierBoundaryError
from msaf.features import Features

matplotlib.use("Agg")
matplotlib.rcParams.update(matplotlib.rcParamsDefault)

# Global vars
audio_file = os.path.join("fixtures", "chirp.mp3")
long_audio_file = os.path.join("fixtures", "Sargon_test", "audio", "Mindless_cut.mp3")
fake_module_name = "fake_name_module"


def test_get_boundaries_algorithm():
    # Check that it returns the classes of all the existing MSAF boundaries algos
    bound_ids = msaf.io.get_all_boundary_algorithms()
    for bound_id in bound_ids:
        bound_algorithm = msaf.run.get_boundaries_algorithm(bound_id)
        assert bound_algorithm.algo_id == bound_id

    # Check that "gt" returns None
    assert msaf.run.get_boundaries_algorithm("gt") is None

    # Check that a AttributeError is raised when calling it with non-existent
    # boundary id
    with raises(RuntimeError):
        msaf.run.get_boundaries_algorithm(fake_module_name)

    # Check that a RuntimeError is raised when calling it with invalid
    # boundary id
    with raises(RuntimeError):
        msaf.run.get_boundaries_algorithm("fmc2d")


def test_get_labels_algorithm():
    # Check that it returns the classes of all the existing MSAF boundaries algos
    label_ids = msaf.io.get_all_label_algorithms()
    for label_id in label_ids:
        label_algorithm = msaf.run.get_labels_algorithm(label_id)
        assert label_algorithm.algo_id == label_id

    # Check that None returns None
    assert msaf.run.get_labels_algorithm(None) is None

    # Check that a AttributeError is raised when calling it with non-existent
    # labels id
    with raises(RuntimeError):
        msaf.run.get_labels_algorithm(fake_module_name)

    # Check that a RuntimeError is raised when calling it with invalid
    # labels id
    with raises(RuntimeError):
        msaf.run.get_labels_algorithm("foote")


def test_run_algorithms():
    """Test running all the algorithms."""
    bound_ids = msaf.io.get_all_boundary_algorithms()
    label_ids = msaf.io.get_all_label_algorithms()

    # Add ground truth to boundary id
    bound_ids += ["gt"]

    # Add None to labels
    label_ids += [None]

    # Config params
    feature = "pcp"
    annot_beats = False
    framesync = False
    multibeat = False
    file_struct = msaf.io.FileStruct(audio_file)

    # Running all algorithms on a file that is too short
    for bound_id in bound_ids:
        for label_id in label_ids:
            print(f"bound_id: {bound_id},\tlabel_id: {label_id}")
            config = msaf.io.get_configuration(
                feature,
                annot_beats,
                framesync,
                bound_id,
                label_id,
                multibeat=multibeat,
                barwise=False,
            )
            config["hier"] = False
            config["features"] = Features.select_features(
                feature, file_struct, annot_beats, framesync
            )
            est_times, est_labels = msaf.run.run_algorithms(
                file_struct, bound_id, label_id, config
            )
            assert len(est_times) == 2
            assert len(est_labels) == 1
            npt.assert_almost_equal(est_times[0], 0.0, decimal=2)
            npt.assert_almost_equal(est_times[-1], config["features"].dur, decimal=2)

    # Compute and save features for long audio file
    file_struct = msaf.io.FileStruct(long_audio_file)

    def _test_run_msaf(bound_id, label_id, hier=False):
        print(f"bound_id: {bound_id},\tlabel_id: {label_id}")
        config = msaf.io.get_configuration(
            feature,
            annot_beats,
            framesync,
            bound_id,
            label_id,
            multibeat=multibeat,
            barwise=False,
        )
        config["hier"] = hier
        config["features"] = Features.select_features(
            feature, file_struct, annot_beats, framesync
        )
        est_times, est_labels = msaf.run.run_algorithms(
            file_struct, bound_id, label_id, config
        )

        # Take the first level if hierarchy algorithm
        if hier:
            est_times = est_times[0]
            est_labels = est_labels[0]

        npt.assert_almost_equal(est_times[0], 0.0, decimal=2)
        assert len(est_times) - 1 == len(est_labels)
        npt.assert_almost_equal(est_times[-1], config["features"].dur, decimal=2)

    # Running all boundary algorithms on a relatively long file
    # Combining boundaries with labels
    for bound_id in bound_ids:
        if bound_id == "gt":
            continue
        for label_id in label_ids:
            _test_run_msaf(bound_id, label_id, False)

    # Test the hierarchical algorithms
    hier_ids = ["olda", "scluster", "vmo"]
    for hier_bounds_id in hier_ids:
        for hier_labels_id in hier_ids:
            if hier_labels_id == "olda":
                hier_labels_id = "fmc2d"
            _test_run_msaf(hier_bounds_id, hier_labels_id, True)


def test_no_bound_hierarchical():
    with raises(NoHierBoundaryError):
        msaf.run.run_hierarchical(None, None, None, None, None)


def test_no_gt_flat_bounds():
    """Make sure the results are empty if there is not ground truth found."""
    feature = "pcp"
    annot_beats = False
    framesync = False
    file_struct = msaf.io.FileStruct(audio_file)

    config = {}
    config["features"] = Features.select_features(
        feature, file_struct, annot_beats, framesync
    )
    est_times, est_labels = msaf.run.run_flat(file_struct, None, None, None, config, 0)
    assert not est_times
    assert not est_labels


def test_process_track():
    bounds_id = "foote"
    labels_id = None
    file_struct = msaf.io.FileStruct(audio_file)
    file_struct.est_file = "tmp.json"

    config = {}
    config["feature"] = "pcp"
    config["annot_beats"] = False
    config["framesync"] = False
    config["hier"] = False
    est_times, est_labels = msaf.run.process_track(
        file_struct, bounds_id, labels_id, config
    )

    assert os.path.isfile(file_struct.est_file)
    os.remove(file_struct.est_file)


def test_process_with_gt():
    bounds_id = "gt"
    labels_id = "fmc2d"
    est_times, est_labels = msaf.run.process(
        long_audio_file, boundaries_id=bounds_id, labels_id=labels_id
    )
    # The reference boundaries are returned as they are (#57)
    ref_times, _ = msaf.io.read_references(long_audio_file)
    npt.assert_array_equal(est_times, ref_times)
    assert len(est_times) == len(est_labels) + 1


def test_labels_to_reference():
    frame_times = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    # The segments 0-0.3 and 0.7-0.9 don't contain any frame, 2.7 aligns to
    # the last frame, and the end of the reference is after the last frame
    ref_times = np.array([0.0, 0.3, 0.7, 0.9, 2.0, 2.7, 3.2])
    est_idxs = np.unique(
        np.concatenate(([0], msaf.io.align_times(ref_times, frame_times), [5]))
    )
    npt.assert_array_equal(est_idxs, [0, 1, 3, 5])
    est_labels = np.array([10, 11, 12])
    ref_est_labels = msaf.run.labels_to_reference(
        ref_times, frame_times, est_idxs, est_labels
    )
    # The segments without frames get new labels
    npt.assert_array_equal(ref_est_labels, [13, 10, 14, 11, 12, 12])


def test_process_with_gt_no_labels():
    """Ground-truth boundaries without labeling return the reference (#104)."""
    ref_times, ref_labels = msaf.io.read_references(long_audio_file)
    est_times, est_labels = msaf.run.process(long_audio_file, boundaries_id="gt")
    npt.assert_array_equal(est_times, ref_times)
    assert len(est_labels) == len(ref_labels)
    # Same grouping of segments as the reference labels
    for i in range(len(ref_labels)):
        for j in range(len(ref_labels)):
            assert (est_labels[i] == est_labels[j]) == (ref_labels[i] == ref_labels[j])


@mark.parametrize("options, boundary", [({}, 0.25), ({"annotator_id": 1}, 0.75)])
def test_process_plots_selected_annotation(tmp_path, options, boundary):
    import matplotlib.pyplot as plt

    audio = tmp_path / "audio" / "chirp.mp3"
    audio.parent.mkdir()
    shutil.copyfile(audio_file, audio)
    references = tmp_path / "references"
    references.mkdir()
    jam = jams.JAMS()
    jam.file_metadata.duration = 1.0
    for split in (0.25, 0.75):
        annotation = jams.Annotation(namespace="segment_open")
        annotation.append(time=0, duration=split, value="A")
        annotation.append(time=split, duration=1 - split, value="B")
        jam.annotations.append(annotation)
    jam.save(str(references / "chirp.jams"))

    plt.close(1)
    try:
        msaf.process(str(audio), plot=True, labels_id=None, **options)
        reference = [
            line.get_xdata()[0] for line in plt.gca().lines if line.get_color() == "g"
        ]
        npt.assert_allclose(reference, [0, boundary, 1])
    finally:
        plt.close(1)


def test_process_wrong_feature():
    feature = "caca"
    with raises(FeaturesNotFound):
        est_times, est_labels = msaf.run.process(long_audio_file, feature=feature)


def test_process_wrong_path():
    wrong_path = "caca.mp3"
    with raises(NoAudioFileError):
        est_times, est_labels = msaf.run.process(wrong_path)


def test_process():
    est_times, est_labels = msaf.run.process(long_audio_file)
    assert est_times[0] == 0
    assert len(est_times) == len(est_labels) + 1


def test_process_sonify():
    out_wav = "out_wav.wav"
    est_times, est_labels = msaf.run.process(
        long_audio_file, sonify_bounds=True, out_bounds=out_wav
    )
    assert os.path.isfile(out_wav)
    os.remove(out_wav)


def test_process_dataset():
    ds_path = os.path.join("fixtures", "Sargon_test")
    res = msaf.run.process(ds_path)
    est_times, est_labels = res[0]
    assert est_times[0] == 0
    assert len(est_times) == len(est_labels) + 1


@mark.parametrize(
    "est_idxs, est_labels, first_idx, exp_idxs, exp_labels",
    [
        # The frames before the first beat become a segment, with a new label
        ([0, 4, 9], [3, 5], 1, [0, 1, 4, 9], [6, 3, 5]),
        # Boundary algorithms without labels
        ([0, 4, 9], [-1, -1], 1, [0, 1, 4, 9], [0, -1, -1]),
        # Already a segment
        ([0, 1, 4, 9], [3, 4, 5], 1, [0, 1, 4, 9], [3, 4, 5]),
        # Not beat-synchronous features
        ([0, 4, 9], [3, 5], 0, [0, 4, 9], [3, 5]),
        # Too short
        ([0, 1], [3], 1, [0, 1], [3]),
    ],
)
def test_add_first_beat_boundary(est_idxs, est_labels, first_idx, exp_idxs, exp_labels):
    idxs, labels = msaf.run.add_first_beat_boundary(est_idxs, est_labels, first_idx)
    npt.assert_array_equal(idxs, exp_idxs)
    npt.assert_array_equal(labels, exp_labels)


def test_labels_to_reference_first_beat():
    """The reference segments before the first beat get new labels."""
    # Beat-synchronous frames: the first one starts at 0, before the first beat
    frame_times = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ref_times = np.array([0.0, 0.3, 1.0, 2.0, 3.0])
    est_idxs = np.unique(
        np.concatenate(([0], msaf.io.align_times(ref_times, frame_times), [5]))
    )
    npt.assert_array_equal(est_idxs, [0, 1, 2, 4, 5])
    est_labels = np.array([10, 11, 12, 13])
    ref_est_labels = msaf.run.labels_to_reference(
        ref_times, frame_times, est_idxs, est_labels, first_idx=1
    )
    npt.assert_array_equal(ref_est_labels, [14, 11, 12, 13])


def test_run_flat_beatsync_times():
    """With beat-synchronous features, the boundaries are at the start of
    their frames, and the first beat is a boundary."""
    file_struct = msaf.io.FileStruct(long_audio_file)
    config = msaf.io.get_configuration("pcp", False, False, "foote", None)
    config["hier"] = False
    config["features"] = Features.select_features("pcp", file_struct, False, False)
    bounds_algorithm = msaf.run.get_boundaries_algorithm("foote")
    frame_times = config["features"].frame_times
    est_times, _ = msaf.run.run_flat(
        file_struct, bounds_algorithm, None, frame_times, config, 0
    )
    assert frame_times[0] == 0
    assert est_times[0] == 0 and est_times[1] == frame_times[1]
    assert np.all(np.isin(est_times[1:-1], frame_times))

    # Same boundaries as the segmenter, at the start of their frames
    S = bounds_algorithm(file_struct, in_labels=[], **config)
    est_idxs, _ = S.processFlat()
    npt.assert_array_equal(
        est_times[1:-1], np.union1d(frame_times[1], frame_times[est_idxs[1:-1]])
    )


@mark.parametrize("dur", [0.2, 1, 3])
def test_very_short_audio(tmp_path, dur):
    """librosa can't track the beats of signals shorter than two beats."""
    sr = 22050
    audio = 0.1 * np.random.RandomState(0).randn(int(dur * sr))
    short_file = str(tmp_path / "short.wav")
    soundfile.write(short_file, audio, sr)
    est_times, est_labels = msaf.run.process(short_file, boundaries_id="foote")
    npt.assert_allclose(est_times, [0, dur], atol=0.01)
    assert len(est_labels) == 1

    # The beats must be inside the signal
    pcp = Features.select_features("pcp", msaf.io.FileStruct(short_file), False, False)
    pcp.features
    assert np.all(pcp._est_beats_times <= dur)


def test_defaults():
    """Without parameters, the boundaries are from cnn, with structembs."""
    est_file = msaf.io.FileStruct(audio_file).est_file
    times, _ = msaf.process(audio_file)
    config = msaf.io.get_configuration("structembs", False, False, "cnn", None)
    config["hier"] = False
    saved = msaf.io.read_estimations(est_file, "cnn", None, **config)
    np.testing.assert_allclose(msaf.utils.intervals_to_times(saved[0]), times)
