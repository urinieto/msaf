"""Base module containing parent classes for the Features.

In following versions, base classes for algorithms should also be
included here.
"""

import collections
import datetime
import json
import logging
import os
from enum import Enum

import librosa
import numpy as np

import msaf
from msaf.downbeats import estimate_downbeats
from msaf.exceptions import (
    FeatureParamsError,
    FeaturesNotFound,
    FeatureTypeNotFound,
    NoAudioFileError,
    NoFeaturesFileError,
    WrongFeaturesFormatError,
    FramePerBeatTooHigh,
)

# Seven types of features at the moment:
#   - framesync: Frame-wise synchronous.
#   - est_beatsync: Beat-synchronous using estimated beats with librosa
#   - ann_beatsync: Beat-synchronous using annotated beats from ground-truth
#   - est_multibeat: Beatwise, with `frames_per_beat` frames per estimated beat
#   - ann_multibeat: Beatwise, with `frames_per_beat` frames per annotated beat
#   - est_barwise: Barwise, with `frames_per_bar` frames per estimated bar
#   - ann_barwise: Barwise, with `frames_per_bar` frames per annotated bar
FeatureTypes = Enum(
    "FeatureTypes",
    "framesync est_beatsync ann_beatsync est_multibeat ann_multibeat "
    "est_barwise ann_barwise",
)

# Shorter signals are padded with silence to estimate their beats, in seconds
MIN_BEAT_TRACKING_DUR = 4

# All available features
features_registry = {}


class MetaFeatures(type):
    """Meta-class to register the available features."""

    def __new__(meta, name, bases, class_dict):
        cls = type.__new__(meta, name, bases, class_dict)
        # Register classes that inherit from the base class Features
        if "Features" in [base.__name__ for base in bases]:
            features_registry[cls.get_id()] = cls
        return cls


class Features(metaclass=MetaFeatures):
    """This is the base class for all the features in MSAF.

    It contains functions to automatically estimate beats, read
    annotated beats, compute beat-synchronous features, read and write
    features.

    It should be straightforward to add features in MSAF, simply by
    writing classes that inherit from this one.

    The `features` getter does the main job, and it returns a matrix
    `(N, F)`, where `N` is the number of frames an `F` is the number of
    features per frames.
    """

    def __init__(self, file_struct, sr, hop_length, feat_type, frames_per_beat=3):
        """Init function for the base class to make sure all features have at
        least these parameters as attributes.

        Parameters
        ----------
        file_struct: `msaf.input_output.FileStruct`
            Object containing the paths to the files.
        sr: int > 0
            Sampling rate of the audio file.
        hop_length: int > 0
            Hop in frames of the features to be computed.
        feat_type: `FeatureTypes`
            Enum containing the type of feature.
        frames_per_beat: int > 0
            Number of frames per beat used in multibeat features.
        """
        # Set the global parameters
        self.file_struct = file_struct
        self.sr = sr
        self.hop_length = hop_length
        self.feat_type = feat_type
        self.frames_per_beat = frames_per_beat
        self.frames_per_bar = msaf.config.frames_per_bar

        # The following attributes will be populated, if needed,
        # once the `features` getter is called
        self.dur = None  # The duration of the audio file in seconds
        self._features = None  # The actual features
        self._framesync_features = None  # Frame-sync features
        self._est_beatsync_features = None  # Estimated Beat-sync features
        self._ann_beatsync_features = None  # Annotated Beat-sync features
        self._est_multibeat_features = None  # Estimated multibeat features
        self._ann_multibeat_features = None  # Annotated multibeat features
        self._audio_harmonic = None  # Harmonic audio signal
        self._audio_percussive = None  # Percussive audio signal
        self._framesync_times = None  # The times of the framesync features
        self._est_beatsync_times = None  # Estimated beat-sync times
        self._est_beats_times = None  # Estimated beat times
        self._est_beats_frames = None  # Estimated beats in frames
        self._ann_beatsync_times = None  # Annotated beat-sync times
        self._ann_beats_times = None  # Annotated beat times
        self._ann_beats_frames = None  # Annotated beats in frames
        self._est_multibeat_times = None  # Estimated multibeat times
        self._ann_multibeat_times = None  # Annotated multibeat times
        self._est_downbeats_times = None  # Estimated downbeat times
        self._ann_downbeats_times = None  # Annotated downbeat times
        self._barwise_features = None  # Barwise features
        self._barwise_times = None  # Barwise times

        # Differentiate global params from subclass attributes.
        # This is a bit hacky... I accept Pull Requests ^_^
        self._global_param_names = [
            "file_struct",
            "sr",
            "feat_type",
            "hop_length",
            "dur",
            "frames_per_beat",
            "frames_per_bar",
        ]

    def compute_HPSS(self):
        """Computes harmonic-percussive source separation.

        Returns
        -------
        audio_harmonic: np.array
            The harmonic component of the audio signal
        audio_percussive: np.array
            The percussive component of the audio signal
        """
        return self.file_struct.remember(
            ("hpss", self.file_struct.audio_file, self.sr),
            lambda: librosa.effects.hpss(self._audio),
        )

    def _track_beats(self):
        """Runs the beat tracker of librosa on the percussive signal.

        librosa fails if the signal is shorter than two beats, so the short
        ones are padded with silence.

        Returns
        -------
        tempo: float or np.array
            Estimated tempo.
        frames: np.array
            Frame indices of the beats, all of them inside the original signal.
        """
        # Compute harmonic-percussive source separation if needed
        if self._audio_percussive is None:
            self._audio_harmonic, self._audio_percussive = self.compute_HPSS()

        y = self._audio_percussive
        n_frames = 1 + len(y) // self.hop_length
        min_samples = int(MIN_BEAT_TRACKING_DUR * self.sr)
        if len(y) < min_samples:
            y = librosa.util.fix_length(y, size=min_samples)
        tempo, frames = librosa.beat.beat_track(
            y=y, sr=self.sr, hop_length=self.hop_length
        )
        return tempo, frames[frames < n_frames]

    def estimate_beats(self):
        """Estimates the beats using librosa.

        Returns
        -------
        times: np.array
            Times of estimated beats in seconds.
        frames: np.array
            Frame indices of estimated beats.
        """
        # Compute beats
        tempo, frames = self.file_struct.remember(
            ("beats", self.file_struct.audio_file, self.sr, self.hop_length),
            self._track_beats,
        )

        # To times
        times = librosa.frames_to_time(frames, sr=self.sr, hop_length=self.hop_length)

        # TODO: Is this really necessary?
        if len(times) > 0 and times[0] == 0:
            times = times[1:]
            frames = frames[1:]

        return times, frames

    def read_ann_beats(self):
        """Reads the annotated beats if available.

        Returns
        -------
        times: np.array
            Times of annotated beats in seconds.
        frames: np.array
            Frame indices of annotated beats.
        """
        times, frames = (None, None)

        # Read annotations if they exist in correct folder
        if os.path.isfile(self.file_struct.ref_file):
            try:
                jam = msaf.io.load_references(self.file_struct.ref_file)
            except TypeError:
                logging.warning(
                    "Can't read JAMS file %s. Maybe it's not "
                    "compatible with current JAMS version?" % self.file_struct.ref_file
                )
                return times, frames
            beat_annot = jam.search(namespace="beat.*")

            # If beat annotations exist, get times and frames
            if len(beat_annot) > 0:
                beats_inters, _ = beat_annot[0].to_interval_values()
                times = beats_inters[:, 0]
                frames = librosa.time_to_frames(
                    times, sr=self.sr, hop_length=self.hop_length
                )
        return times, frames

    def read_ann_downbeats(self):
        """Reads the annotated downbeats: the beats with position 1.

        Returns
        -------
        times: np.array
            Times of annotated downbeats in seconds. `None` if they aren't
            available (some annotations don't have the positions).
        """
        if not os.path.isfile(self.file_struct.ref_file):
            return None
        jam = msaf.io.load_references(self.file_struct.ref_file)
        for annotation in jam.search(namespace="beat.*"):
            times = [obs.time for obs in annotation.data if obs.value == 1]
            if times:
                return np.array(times, dtype=float)
        return None

    def estimate_downbeats(self):
        """Estimates the downbeats with Beat This!, which must be installed.

        Returns
        -------
        times: np.array
            Times of estimated downbeats in seconds.
        """
        model = msaf.config.downbeat_model
        return self.file_struct.remember(
            ("downbeats", self.file_struct.audio_file, self.sr, model),
            lambda: estimate_downbeats(self._load_audio(), self.sr, model),
        )

    def _compute_barwise_features(self, downbeat_times):
        """Computes the barwise features: one row per bar, made of the
        features of `frames_per_bar` evenly spaced subdivisions of the bar.

        As the beat-synchronous features, they span the whole track: the first
        row contains the audio before the first downbeat, and the last one the
        audio after the last downbeat.

        Parameters
        ----------
        downbeat_times: np.array
            The times of the downbeats (in seconds).

        Returns
        -------
        barwise_feats: np.array(N, frames_per_bar * F)
            The barwise features.
        barwise_times: np.array(N)
            The start time of each row.
        """
        n_frames, n_feats = self._framesync_features.shape
        frames = librosa.time_to_frames(
            downbeat_times, sr=self.sr, hop_length=self.hop_length
        )
        # Keep the downbeats inside the track, in different frames
        frames, idxs = np.unique(frames, return_index=True)
        inside = (frames > 0) & (frames < n_frames)
        times = np.concatenate(([0], np.asarray(downbeat_times)[idxs][inside]))
        edges = np.concatenate(([0], frames[inside], [n_frames]))

        # Average the frames of each subdivision. Subdivisions shorter than a
        # frame (in short bars) get the frame where they start.
        steps = np.arange(self.frames_per_bar + 1)
        lengths = np.diff(edges)[:, None]
        bounds = edges[:-1, None] + lengths * steps // self.frames_per_bar
        starts = bounds[:, :-1].flatten()
        ends = np.maximum(bounds[:, 1:].flatten(), starts + 1)
        feats = np.array(
            [self._framesync_features[s:e].mean(axis=0) for s, e in zip(starts, ends)]
        )
        return feats.reshape(len(times), self.frames_per_bar * n_feats), times

    def _get_barwise(self):
        """Returns the barwise features and their times. They're only computed
        when they're selected, since they may need to estimate the downbeats."""
        if self._barwise_features is None:
            if self.feat_type is FeatureTypes.ann_barwise:
                downbeats = self.read_ann_downbeats()
                if downbeats is None:
                    raise FeatureTypeNotFound(
                        "Feature type %s is not valid because no annotated "
                        "downbeats were found. Use barwise=False for the "
                        "features of each beat instead." % self.feat_type
                    )
                self._ann_downbeats_times = downbeats
            else:
                if self._est_downbeats_times is None:
                    try:
                        self._est_downbeats_times = self.estimate_downbeats()
                    except FileNotFoundError:
                        raise NoAudioFileError(
                            "The audio file is needed to estimate the downbeats, but "
                            "couldn't find it in %s" % self.file_struct.audio_file
                        )
                    self._save_downbeats()
                downbeats = self._est_downbeats_times
            (
                self._barwise_features,
                self._barwise_times,
            ) = self._compute_barwise_features(downbeats)
        return self._barwise_features, self._barwise_times

    def compute_beat_sync_features(self, beat_frames, pad):
        """Make the features beat-synchronous.

        Parameters
        ----------
        beat_frames: np.array
            The frame indices of the beat positions.
        pad: boolean
            If `True`, `beat_frames` is padded to span the full range.

        Returns
        -------
        beatsync_feats: np.array
            The beat-synchronized features.
            `None` if the beat_frames was `None`.
        """
        if beat_frames is None:
            return None

        # Make beat synchronous
        beatsync_feats = librosa.util.sync(
            self._framesync_features.T, beat_frames, pad=pad
        ).T

        return beatsync_feats

    def _compute_multibeat(self, beat_frames):
        """Computes the frame indices of `frames_per_beat` evenly spaced
        subdivisions of each beat (i.e., between each pair of consecutive
        beats).

        Parameters
        ----------
        beat_frames: np.array
            The frame indices of the beats.

        Returns
        -------
        multibeat_frames: np.array
            The frame indices where each subdivision starts, with
            `frames_per_beat * (len(beat_frames) - 1)` elements.
            `None` if `beat_frames` is `None`.

        Raises
        ------
        FramePerBeatTooHigh
            If two consecutive beats are less than `frames_per_beat` frames
            apart.
        """
        if beat_frames is None:
            return None
        beat_frames = np.asarray(beat_frames, dtype=int)
        if len(beat_frames) < 2:
            return np.empty(0, dtype=int)
        beat_lengths = np.diff(beat_frames)
        if np.any(beat_lengths < self.frames_per_beat):
            raise FramePerBeatTooHigh(
                "Some beats are shorter than frames_per_beat=%d frames"
                % self.frames_per_beat
            )
        # Integer arithmetic, so that subdivisions are exact
        offsets = beat_lengths[:, None] * np.arange(self.frames_per_beat)
        multibeat_frames = beat_frames[:-1, None] + offsets // self.frames_per_beat
        return multibeat_frames.flatten()

    def _shape_beatwise(self, multibeat_features):
        """Reshapes the features of each beat subdivision into a beatwise
        matrix, where each row contains the `frames_per_beat` consecutive
        subdivisions of one beat.

        Parameters
        ----------
        multibeat_features: np.array(N * frames_per_beat, F)
            The features of each beat subdivision.

        Returns
        -------
        beatwise_features: np.array(N, frames_per_beat * F)
            The beatwise features.
            `None` if `multibeat_features` is `None`.
        """
        if multibeat_features is None:
            return None
        if multibeat_features.shape[0] == 0:
            return multibeat_features
        if multibeat_features.shape[0] % self.frames_per_beat != 0:
            raise ValueError(
                "The number of subdivisions (%d) must be a multiple of "
                "frames_per_beat (%d)"
                % (multibeat_features.shape[0], self.frames_per_beat)
            )
        n_beats = multibeat_features.shape[0] // self.frames_per_beat
        return np.reshape(multibeat_features, (n_beats, -1))

    def _compute_multibeat_features(self, beat_frames, beat_times):
        """Computes the beatwise (multibeat) features: one row per beat, made
        of the features of its `frames_per_beat` subdivisions.

        Parameters
        ----------
        beat_frames: np.array
            The frame indices of the beats.
        beat_times: np.array
            The times of the beats (in seconds).

        Returns
        -------
        multibeat_feats: np.array(len(beat_frames) - 1, frames_per_beat * F)
            The beatwise features, one row for each pair of consecutive beats.
            `None` if `beat_frames` is `None`.
        multibeat_times: np.array(len(beat_frames) - 1)
            The start time of each row (i.e., all beats but the last one).
            `None` if `beat_frames` is `None`.
        """
        if beat_frames is not None:
            # The annotated beats can be longer than the audio
            inside = np.asarray(beat_frames) <= len(self._framesync_features)
            beat_frames = np.asarray(beat_frames)[inside]
            beat_times = np.asarray(beat_times)[inside]
        multibeat_frames = self._compute_multibeat(beat_frames)
        if multibeat_frames is None:
            return None, None
        n_feats = self._framesync_features.shape[1]
        if len(multibeat_frames) == 0:
            return np.empty((0, self.frames_per_beat * n_feats)), np.empty(0)

        # Average the frames of each subdivision, up to the last beat
        edges = np.concatenate((multibeat_frames, [beat_frames[-1]]))
        subdivision_feats = self.compute_beat_sync_features(edges, pad=False)
        return self._shape_beatwise(subdivision_feats), np.copy(beat_times[:-1])

    def _compute_beatsync_times(self, beat_times, beat_frames):
        """Computes the start time of each beat-synchronous frame.

        The beat-synchronous features average the frames between consecutive
        beats, padded to span the whole track (see
        `compute_beat_sync_features`), so the first one starts at 0, before
        the first beat, and each of the next ones at a beat.

        Parameters
        ----------
        beat_times: np.array
            The times of the beats (in seconds).
        beat_frames: np.array
            The frame indices of the beats.

        Returns
        -------
        beatsync_times: np.array
            The start time of each beat-synchronous frame.
            `None` if `beat_frames` is `None`.
        """
        if beat_frames is None:
            return None
        if len(beat_frames) == 0:
            # librosa.util.sync returns no frames without beats
            return np.empty(0)

        # Same intervals as in librosa.util.sync
        slices = librosa.util.index_to_slice(
            np.asarray(beat_frames, dtype=int),
            idx_min=0,
            idx_max=self._framesync_features.shape[0],
            pad=True,
        )
        starts = [s.start for s in slices]

        # Use the times of the beats, which are more precise than their frames
        beat_frame_times = {}
        for frame, time in zip(beat_frames, beat_times):
            beat_frame_times.setdefault(int(frame), float(time))
        beatsync_times = np.array(
            [
                beat_frame_times.get(start, t)
                for start, t in zip(
                    starts,
                    librosa.frames_to_time(
                        starts, sr=self.sr, hop_length=self.hop_length
                    ),
                )
            ]
        )
        beatsync_times[0] = 0
        return beatsync_times

    def read_features(self, tol=1e-3):
        """Reads the features from a file and stores them in the current
        object.

        Parameters
        ----------
        tol: float
            Tolerance level to detect duration of audio.
        """
        if self.file_struct.features_file is None:
            raise NoFeaturesFileError("The features aren't saved (no cache_dir)")
        try:
            # Read JSON file
            with open(self.file_struct.features_file) as f:
                feats = json.load(f)

            # Store duration
            if self.dur is None:
                self.dur = float(feats["globals"]["dur"])

            # Check that we have the correct global parameters
            assert np.isclose(self.dur, float(feats["globals"]["dur"]), rtol=tol)
            assert self.sr == int(feats["globals"]["sample_rate"])
            assert self.hop_length == int(feats["globals"]["hop_length"])
            assert os.path.basename(self.file_struct.audio_file) == os.path.basename(
                feats["globals"]["audio_file"]
            )
            # Another audio file with the same name, or that has changed (older
            # versions didn't save the size)
            file_size, size = feats["globals"].get("audio_size"), self._audio_size()
            assert file_size is None or size is None or size == file_size
            # Files written before multibeat existed don't store frames_per_beat
            file_frames_per_beat = feats["globals"].get("frames_per_beat")
            assert file_frames_per_beat is None or self.frames_per_beat == int(
                file_frames_per_beat
            )

            # Check for specific features params
            feat_params_err = FeatureParamsError(
                "Couldn't find features for %s id in file %s"
                % (self.get_id(), self.file_struct.features_file)
            )
            if self.get_id() not in feats.keys():
                raise feat_params_err
            for param_name in self.get_param_names():
                value = getattr(self, param_name)
                if hasattr(value, "__call__"):
                    # Special case of functions
                    if value.__name__ != feats[self.get_id()]["params"][param_name]:
                        raise feat_params_err
                else:
                    if str(value) != feats[self.get_id()]["params"][param_name]:
                        raise feat_params_err

            # Store actual features
            self._est_beats_times = np.array(feats["est_beats"])
            self._est_beats_frames = librosa.core.time_to_frames(
                self._est_beats_times, sr=self.sr, hop_length=self.hop_length
            )
            self._framesync_features = np.array(feats[self.get_id()]["framesync"])
            self._est_beatsync_features = np.array(feats[self.get_id()]["est_beatsync"])
            # The stored beat-synchronous times are not read, since older
            # versions of MSAF stored them shifted by one beat
            self._est_beatsync_times = self._compute_beatsync_times(
                self._est_beats_times, self._est_beats_frames
            )

            # Read annotated beats if available
            if "ann_beats" in feats.keys():
                self._ann_beats_times = np.array(feats["ann_beats"])
                self._ann_beats_frames = librosa.core.time_to_frames(
                    self._ann_beats_times, sr=self.sr, hop_length=self.hop_length
                )
                self._ann_beatsync_times = self._compute_beatsync_times(
                    self._ann_beats_times, self._ann_beats_frames
                )
                self._ann_beatsync_features = np.array(
                    feats[self.get_id()]["ann_beatsync"]
                )

            # Estimated downbeats, if they were needed
            downbeats = feats.get("est_downbeats")
            if downbeats and downbeats["model"] == msaf.config.downbeat_model:
                self._est_downbeats_times = np.array(downbeats["times"], dtype=float)

            # Multibeat features are optional (older files don't have them)
            for prefix in ("est", "ann"):
                feats_key, times_key = (
                    prefix + "_multibeat",
                    prefix + "_multibeat_times",
                )
                if feats_key in feats[self.get_id()] and times_key in feats:
                    setattr(
                        self,
                        "_%s_multibeat_features" % prefix,
                        np.array(feats[self.get_id()][feats_key]),
                    )
                    setattr(
                        self, "_%s_multibeat_times" % prefix, np.array(feats[times_key])
                    )
            if self.feat_type is FeatureTypes.est_multibeat:
                assert self._est_multibeat_features is not None
                assert file_frames_per_beat is not None
            elif self.feat_type is FeatureTypes.ann_multibeat and "ann_beats" in feats:
                assert self._ann_multibeat_features is not None
                assert file_frames_per_beat is not None
        except (KeyError, json.JSONDecodeError):
            raise WrongFeaturesFormatError(
                "The features file %s is not correctly formatted"
                % self.file_struct.features_file
            )
        except AssertionError:
            raise FeaturesNotFound(
                "The features for the given parameters were not found in "
                "features file %s" % self.file_struct.features_file
            )
        except OSError:
            raise NoFeaturesFileError(
                "Could not find features file %s", self.file_struct.features_file
            )

    def write_features(self):
        """Saves features to file."""
        out_json = collections.OrderedDict()
        try:
            # Only save the necessary information
            self.read_features()
            return  # Already saved (e.g., by another process)
        except (WrongFeaturesFormatError, FeaturesNotFound, NoFeaturesFileError):
            # We need to create the file or overwrite it
            # Metadata
            out_json = collections.OrderedDict(
                {
                    "metadata": {
                        "versions": {
                            "librosa": librosa.__version__,
                            "msaf": msaf.__version__,
                            "numpy": np.__version__,
                        },
                        "timestamp": datetime.datetime.today().strftime(
                            "%Y/%m/%d %H:%M:%S"
                        ),
                    }
                }
            )

            # Global parameters
            out_json["globals"] = {
                "dur": self.dur,
                "sample_rate": self.sr,
                "hop_length": self.hop_length,
                "audio_file": self.file_struct.audio_file,
                "audio_size": self._audio_size(),
                "frames_per_beat": self.frames_per_beat,
            }

            # Beats
            out_json["est_beats"] = self._est_beats_times.tolist()
            out_json["est_beatsync_times"] = self._est_beatsync_times.tolist()
            if self._ann_beats_times is not None:
                out_json["ann_beats"] = self._ann_beats_times.tolist()
                out_json["ann_beatsync_times"] = self._ann_beatsync_times.tolist()
        except FeatureParamsError:
            # We have other features in the file, simply add these ones
            with open(self.file_struct.features_file) as f:
                out_json = json.load(f)

        # Multibeat times (also added to files written before multibeat)
        out_json["globals"]["frames_per_beat"] = self.frames_per_beat
        for prefix in ("est", "ann"):
            times = getattr(self, "_%s_multibeat_times" % prefix)
            if times is not None:
                out_json[prefix + "_multibeat_times"] = times.tolist()

        # Specific parameters of the current features
        out_json[self.get_id()] = {}
        out_json[self.get_id()]["params"] = {}
        for param_name in self.get_param_names():
            value = getattr(self, param_name)
            # Check for special case of functions
            if hasattr(value, "__call__"):
                value = value.__name__
            else:
                value = str(value)
            out_json[self.get_id()]["params"][param_name] = value

        # Actual features
        out_json[self.get_id()]["framesync"] = self._framesync_features.tolist()
        out_json[self.get_id()]["est_beatsync"] = self._est_beatsync_features.tolist()
        if self._ann_beatsync_features is not None:
            out_json[self.get_id()][
                "ann_beatsync"
            ] = self._ann_beatsync_features.tolist()
        for prefix in ("est", "ann"):
            multibeat_feats = getattr(self, "_%s_multibeat_features" % prefix)
            if multibeat_feats is not None:
                out_json[self.get_id()][
                    prefix + "_multibeat"
                ] = multibeat_feats.tolist()

        self._write_json(out_json)

    def _save_downbeats(self):
        """Adds the estimated downbeats to the features file, if any."""
        if self.file_struct.features_file is None:
            return
        try:
            with open(self.file_struct.features_file) as f:
                out_json = json.load(f)
            out_json["est_downbeats"] = {
                "model": msaf.config.downbeat_model,
                "times": np.asarray(self._est_downbeats_times).tolist(),
            }
            self._write_json(out_json)
        except (OSError, json.JSONDecodeError) as error:
            logging.warning("Couldn't save the downbeats: %s", error)

    def _write_json(self, out_json):
        """Writes the features file."""
        # Save it in a temporary file first, so that other processes never read
        # an incomplete one
        out_dir = os.path.dirname(self.file_struct.features_file)
        os.makedirs(out_dir or ".", exist_ok=True)
        tmp_file = f"{self.file_struct.features_file}.{os.getpid()}.tmp"
        try:
            with open(tmp_file, "w") as f:
                f.write(json.dumps(out_json))
            os.replace(tmp_file, self.file_struct.features_file)
        finally:
            if os.path.isfile(tmp_file):
                os.remove(tmp_file)

    def _audio_size(self):
        """Size of the audio file in bytes, or `None` if there's no file."""
        try:
            return os.path.getsize(self.file_struct.audio_file)
        except OSError:
            return None

    def get_param_names(self):
        """Returns the parameter names for these features, avoiding the global
        parameters."""
        return [
            name
            for name in vars(self)
            if not name.startswith("_") and name not in self._global_param_names
        ]

    def _remember_features(self, compute):
        """Returns the features computed by `compute`, or the ones in memory
        if they were already computed with the same parameters."""
        params = tuple((name, getattr(self, name)) for name in self.get_param_names())
        audio_file = self.file_struct.audio_file
        key = ("features", type(self), audio_file, self.sr, self.hop_length, params)
        try:
            hash(key)
        except TypeError:
            # Parameters that can't be compared (e.g., arrays)
            return compute()
        return self.file_struct.remember(key, compute)

    def _compute_framesync_times(self):
        """Computes the framesync times based on the framesync features."""
        self._framesync_times = librosa.core.frames_to_time(
            np.arange(self._framesync_features.shape[0]),
            sr=self.sr,
            hop_length=self.hop_length,
        )

    def _load_audio(self):
        """Reads the actual audio waveform."""
        return self.file_struct.remember(
            ("audio", self.file_struct.audio_file, self.sr),
            lambda: self.file_struct.load_audio(self.sr),
        )

    @property
    def _audio(self):
        """The actual audio signal, which is only loaded if it's needed."""
        return self._load_audio()

    def _compute_all_features(self):
        """Computes all the features (beatsync, framesync) from the audio."""
        # Get duration of audio file
        self.dur = self.file_struct.remember(
            ("duration", self.file_struct.audio_file, self.sr),
            lambda: len(self._audio) / float(self.sr),
        )

        # Compute actual features
        feat_type = self.feat_type
        self.feat_type = FeatureTypes.framesync
        # In double precision, which is how they're read from the cache, so that
        # the results are the same with and without it
        try:
            self._framesync_features = np.array(
                self._remember_features(self.compute_features), dtype=float
            )
        finally:
            self.feat_type = feat_type

        # Compute framesync times
        self._compute_framesync_times()

        # Compute/Read beats times and frames
        self._est_beats_times, self._est_beats_frames = self.estimate_beats()
        self._ann_beats_times, self._ann_beats_frames = self.read_ann_beats()

        # Beat-Synchronize
        pad = True  # Always append to the end of the features
        self._est_beatsync_features = self.compute_beat_sync_features(
            self._est_beats_frames, pad
        )
        self._ann_beatsync_features = self.compute_beat_sync_features(
            self._ann_beats_frames, pad
        )
        self._est_beatsync_times = self._compute_beatsync_times(
            self._est_beats_times, self._est_beats_frames
        )
        self._ann_beatsync_times = self._compute_beatsync_times(
            self._ann_beats_times, self._ann_beats_frames
        )

        # Multibeat (beatwise) features. Beats that are too short for
        # frames_per_beat only raise if these are the requested features.
        for prefix, feat_type in (
            ("est", FeatureTypes.est_multibeat),
            ("ann", FeatureTypes.ann_multibeat),
        ):
            try:
                feats, times = self._compute_multibeat_features(
                    getattr(self, "_%s_beats_frames" % prefix),
                    getattr(self, "_%s_beats_times" % prefix),
                )
            except FramePerBeatTooHigh:
                if self.feat_type is feat_type:
                    raise
                feats, times = None, None
            setattr(self, "_%s_multibeat_features" % prefix, feats)
            setattr(self, "_%s_multibeat_times" % prefix, times)

    @property
    def frame_times(self):
        """This getter returns the frame times, for the corresponding type of
        features."""
        frame_times = None
        # Make sure we have already computed the features
        self.features
        if self.feat_type is FeatureTypes.framesync:
            self._compute_framesync_times()
            frame_times = self._framesync_times
        elif self.feat_type is FeatureTypes.est_beatsync:
            frame_times = self._est_beatsync_times
        elif self.feat_type is FeatureTypes.ann_beatsync:
            frame_times = self._ann_beatsync_times
        elif self.feat_type is FeatureTypes.est_multibeat:
            frame_times = self._est_multibeat_times
        elif self.feat_type is FeatureTypes.ann_multibeat:
            frame_times = self._ann_multibeat_times
        elif self.feat_type in (FeatureTypes.est_barwise, FeatureTypes.ann_barwise):
            _, frame_times = self._get_barwise()
        else:
            raise FeatureTypeNotFound("Type of features not valid.")
        return frame_times

    @property
    def framesync_features(self):
        """The frame-synchronous features, whatever the type of features
        selected (e.g., for algorithms that analyze the frames directly)."""
        self.features  # Make sure they are computed or read
        return self._framesync_features

    @property
    def framesync_times(self):
        """The times of the frame-synchronous features."""
        self.features  # Make sure they are computed or read
        self._compute_framesync_times()
        return self._framesync_times

    @property
    def features(self):
        """This getter will compute the actual features if they haven't been
        computed yet.

        Returns
        -------
        features: np.array
            The actual features. Each row corresponds to a feature vector.
        """
        # Compute features if needed
        if self._features is None:
            try:
                self.read_features()
            except (
                NoFeaturesFileError,
                FeaturesNotFound,
                WrongFeaturesFormatError,
                FeatureParamsError,
            ) as e:
                try:
                    self._compute_all_features()
                except OSError:
                    if isinstance(e, FeaturesNotFound) or isinstance(
                        e, FeatureParamsError
                    ):
                        msg = (
                            "Computation of the features is needed for "
                            "current parameters but no audio file was found."
                            "Please, change your parameters or add the audio"
                            " file in %s"
                        )
                    else:
                        msg = "Couldn't find audio file in %s"
                    raise NoAudioFileError(msg % self.file_struct.audio_file)
                if self.file_struct.features_file is not None:
                    try:
                        self.write_features()
                    except OSError as write_error:
                        logging.warning("Couldn't save the features: %s", write_error)

        # Choose features based on type
        if self.feat_type is FeatureTypes.framesync:
            self._features = self._framesync_features
        elif self.feat_type is FeatureTypes.est_beatsync:
            self._features = self._est_beatsync_features
        elif self.feat_type is FeatureTypes.ann_beatsync:
            if self._ann_beatsync_features is None:
                raise FeatureTypeNotFound(
                    "Feature type %s is not valid because no annotated beats "
                    "were found" % self.feat_type
                )
            self._features = self._ann_beatsync_features
        elif self.feat_type is FeatureTypes.est_multibeat:
            self._features = self._est_multibeat_features
        elif self.feat_type is FeatureTypes.ann_multibeat:
            if self._ann_multibeat_features is None:
                raise FeatureTypeNotFound(
                    "Feature type %s is not valid because no annotated beats "
                    "were found" % self.feat_type
                )
            self._features = self._ann_multibeat_features
        elif self.feat_type in (FeatureTypes.est_barwise, FeatureTypes.ann_barwise):
            self._features, _ = self._get_barwise()
        else:
            raise FeatureTypeNotFound("Feature type %s is not valid." % self.feat_type)

        return self._features

    @classmethod
    def select_features(
        cls,
        features_id,
        file_struct,
        annot_beats,
        framesync,
        multibeat=False,
        barwise=False,
    ):
        """Selects the features from the given parameters.

        Parameters
        ----------
        features_id: str or `msaf.features.Features` class
            The identifier of the features (it must be a key inside the
            `features_registry`)
        file_struct: msaf.io.FileStruct
            The file struct containing the files to extract the features from
        annot_beats: boolean
            Whether to use annotated (`True`) or estimated (`False`) beats
        framesync: boolean
            Whether to use framesync (`True`) or beatsync (`False`) features
        multibeat: boolean
            Whether to use multibeat (`True`) or not. Default is `False`
        barwise: boolean
            Whether to use barwise (`True`) or not. Default is `False`

        Returns
        -------
        features: obj
            The actual features object that inherits from `msaf.Features`
        """
        if barwise:
            if framesync or multibeat:
                raise FeatureTypeNotFound(
                    "barwise can't be combined with framesync or multibeat."
                )
            if annot_beats:
                feat_type = FeatureTypes.ann_barwise
            else:
                feat_type = FeatureTypes.est_barwise
        elif not annot_beats and framesync:
            feat_type = FeatureTypes.framesync
        elif annot_beats and not framesync:
            if multibeat:
                feat_type = FeatureTypes.ann_multibeat
            else:
                feat_type = FeatureTypes.ann_beatsync
        elif not annot_beats and not framesync:
            if multibeat:
                feat_type = FeatureTypes.est_multibeat
            else:
                feat_type = FeatureTypes.est_beatsync
        else:
            raise FeatureTypeNotFound("Type of features not valid.")

        # Select features with default parameters
        if features_id in features_registry.keys():
            feature = features_registry[features_id]
        elif isinstance(features_id, MetaFeatures) and issubclass(
            features_id, Features
        ):
            feature = features_id
        else:
            raise FeaturesNotFound(
                "The features '%s' are invalid (valid features are %s)"
                % (features_id, features_registry.keys())
            )

        return feature(file_struct, feat_type)

    def compute_features(self):
        raise NotImplementedError(
            "This method must contain the actual " "implementation of the features"
        )

    @classmethod
    def get_id(cls):
        raise NotImplementedError(
            "This method must return a string identifier" " of the features"
        )
