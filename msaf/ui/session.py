"""Songs that are open in the page, and what's computed for them."""
import importlib.util
import logging
import os
import shutil
import tempfile
import threading
from copy import copy
from types import SimpleNamespace

import numpy as np

import msaf
from msaf import eval as evaluation
from msaf import input_output as io
from msaf import utils
from msaf.base import Features, features_registry

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".aif", ".aiff", ".au", ".m4a")
SR = 22050
# Points of the waveform, and size of the self-similarity matrices
N_WAVEFORM = 1600
N_SIMILARITY = 480
# Evaluation metrics that are shown
METRICS = ("HitRate_3F", "HitRate_0.5F", "PWF", "Sf")


def find_songs(path):
    """Audio files of a folder and its subfolders, or the path of a file."""
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        raise FileNotFoundError(f"File or folder not found: {path}")
    return sorted(
        os.path.join(folder, name)
        for folder, _, names in os.walk(path)
        for name in names
        if name.lower().endswith(AUDIO_EXTENSIONS) and not name.startswith(".")
    )


def label_name(label):
    """Name of an estimated label: A, B, ..., Z, A1, B1, ..."""
    label = int(label)
    if label < 0:
        return ""
    return chr(65 + label % 26) + (str(label // 26) if label >= 26 else "")


def to_segments(times, labels):
    """List of segments, for the page."""
    return [
        {"start": float(start), "end": float(end), "label": str(label)}
        for start, end, label in zip(times[:-1], times[1:], labels)
    ]


class Song:
    """A song, with its annotations and results.

    The audio, the beats, and the features stay in memory, so that they're only
    computed once.
    """

    def __init__(self, path, cache_dir=None):
        self.path = path
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.file_struct = io.FileStruct(os.path.abspath(path), cache_dir)
        self.results = []
        self._references = None
        self._analysis = None

    def analyze(self):
        """Duration and waveform, from 0 to 1, and annotations."""
        if self._analysis is None:
            self._analysis = self._analyze()
        return self._analysis

    def _analyze(self):
        audio = self.file_struct.remember(
            ("audio", self.file_struct.audio_file, SR),
            lambda: self.file_struct.load_audio(SR),
        )
        size = max(1, -(-len(audio) // N_WAVEFORM))
        padded = np.pad(np.abs(audio), (0, -len(audio) % size))
        peaks = padded.reshape(-1, size).max(axis=1)
        peaks = peaks / max(peaks.max(initial=0), 1e-6)
        return {
            "duration": len(audio) / SR,
            "waveform": np.round(peaks, 3).tolist(),
            "references": [to_segments(*ref) for ref in self.get_references()],
        }

    def get_references(self):
        """Times and labels of each annotation of the segments."""
        if self._references is None:
            self._references = []
            if not os.path.isfile(self.file_struct.ref_file):
                return self._references
            jam = io.load_references(self.file_struct.ref_file)
            for annotation in jam.search(namespace="segment_.*"):
                intervals, labels = annotation.to_interval_values()
                if len(intervals) > 0:
                    times = utils.intervals_to_times(intervals)
                    self._references.append((times, [str(x) for x in labels]))
        return self._references

    def get_beats(self):
        """Times of the estimated beats."""
        features = self._select_features("pcp", False)
        features.features  # Computes them, with the beats
        return [float(time) for time in features._est_beats_times]

    def _select_features(self, feature, barwise):
        return Features.select_features(
            feature, self.file_struct, False, False, barwise=barwise
        )

    def compute_similarity(self, feature):
        """Self-similarity matrix of some features, from 0 to 255, with evenly
        spaced frames."""
        features = self._select_features(feature, False).framesync_features
        n = min(N_SIMILARITY, len(features))
        edges = np.linspace(0, len(features), n + 1).astype(int)
        frames = np.add.reduceat(features, edges[:-1]) / np.diff(edges)[:, None]
        frames = frames - frames.mean(axis=0)
        # Compare each frame with its context, so that repetitions are clearer
        padded = np.pad(frames, ((2, 2), (0, 0)), mode="edge")
        frames = np.hstack([padded[i : i + n] for i in range(5)])
        frames /= np.linalg.norm(frames, axis=1, keepdims=True) + 1e-9
        similarity = frames @ frames.T
        low, high = np.quantile(similarity, (0.05, 0.99))
        scaled = (similarity - low) / max(high - low, 1e-9)
        return np.round(np.clip(scaled, 0, 1) * 255).astype(np.uint8)

    def segment(self, boundaries_id, labels_id, feature, barwise):
        """Runs the algorithms, without saving their estimations, and evaluates
        them if there are annotations."""
        np.random.seed(123)  # As in msaf.process
        config = io.get_configuration(
            feature, False, False, boundaries_id, labels_id, barwise=barwise
        )
        config["hier"] = False
        barwise = config.get("barwise", False)
        features = self._select_features(feature, barwise)
        times, labels = msaf.run.run_algorithms(
            self.file_struct, boundaries_id, labels_id, dict(config, features=features)
        )
        names = [label_name(label) if labels_id else "" for label in labels]
        result = {
            "id": len(self.results),
            "boundaries_id": boundaries_id,
            "labels_id": labels_id,
            "feature": feature,
            "barwise": barwise,
            "segments": to_segments(times, names),
            "scores": self._evaluate(times, labels),
        }
        # To save the results: the features also have the audio, which is large
        config["features"] = SimpleNamespace(dur=features.dur)
        self.results.append((times, labels, boundaries_id, labels_id, config))
        return result

    def _evaluate(self, times, labels):
        """Scores of a result with each of the annotations."""
        scores = []
        for ref_times, ref_labels in self.get_references():
            results = evaluation.compute_results(
                utils.times_to_intervals(ref_times),
                utils.times_to_intervals(np.asarray(times)),
                ref_labels,
                [str(int(label)) for label in labels],
                bins=251,
                est_file=self.name + ".jams",
            )
            scores.append(
                {name: float(results[name]) for name in METRICS if name in results}
            )
        return scores

    def export_jams(self, result_id):
        """Contents of a JAMS file with a result, as the ones that MSAF saves."""
        times, labels, boundaries_id, labels_id, config = self.results[result_id]
        with tempfile.TemporaryDirectory() as folder:
            file_struct = copy(self.file_struct)
            file_struct.est_file = os.path.join(folder, self.name + ".jams")
            io.save_estimations(
                file_struct, times, labels, boundaries_id, labels_id, **config
            )
            with open(file_struct.est_file, "rb") as f:
                return f.read()


class Session:
    """All the songs that are open."""

    def __init__(self, paths=(), cache_dir=None):
        self.cache_dir = cache_dir
        self.songs = []
        # One computation at a time: they use the global random state
        self.lock = threading.Lock()
        self._uploads = tempfile.TemporaryDirectory(prefix="msaf-ui-")
        for path in paths:
            for song in find_songs(path):
                self.add_song(song)

    def add_song(self, path):
        """Opens a song, and returns its identifier."""
        self.songs.append(Song(path, self.cache_dir))
        return len(self.songs) - 1

    def upload_path(self, name):
        """Path where a song from the page will be saved until MSAF closes."""
        name = os.path.basename(name.replace("\\", "/"))
        if not name.lower().endswith(AUDIO_EXTENSIONS):
            raise ValueError(
                "It isn't an audio file. These are supported: "
                + ", ".join(ext[1:] for ext in AUDIO_EXTENSIONS)
            )
        # With the structure of a dataset, since the annotations are looked for
        # next to the folder of the audio
        folder = os.path.join(tempfile.mkdtemp(dir=self._uploads.name), "audio")
        os.mkdir(folder)
        return os.path.join(folder, name)

    def delete_upload(self, path):
        """Deletes a song that couldn't be added."""
        shutil.rmtree(os.path.dirname(os.path.dirname(path)), ignore_errors=True)

    def get_info(self):
        """What the page needs to show its options."""
        return {
            "version": msaf.__version__,
            "boundaries": sorted(io.get_all_boundary_algorithms()),
            "labels": sorted(io.get_all_label_algorithms()),
            "features": sorted(features_registry),
            "default_boundaries": msaf.config.default_bound_id,
            "default_feature": msaf.config.default_feature,
            "bars": importlib.util.find_spec("beat_this") is not None,
            "songs": [song.name for song in self.songs],
        }

    def close(self):
        """Deletes the songs that were added from the page."""
        try:
            self._uploads.cleanup()
        except OSError as error:  # E.g., still open on Windows
            logging.warning("Couldn't delete the temporary songs: %s", error)
