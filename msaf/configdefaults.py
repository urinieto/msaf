"""Default configuration parameters for MSAF."""
import logging

import numpy as np

from msaf.configparser import (
    AddConfigVar,
    EnumStr,
    FloatParam,
    IntParam,
    ListParam,
    MsafConfigParser,
    StrParam,
)

_logger = logging.getLogger("msaf.configdefaults")

config = MsafConfigParser()

# Globals
AddConfigVar(
    "default_bound_id",
    "Default boundary detection algorithm",
    EnumStr(
        "cnn",
        "cbm",
        "cc",
        "cnmf",
        "foote",
        "olda",
        "scluster",
        "sf",
        "siplca",
        "vmo",
        "gt",
    ),
)
AddConfigVar(
    "default_label_id",
    "Default label detection algorithm",
    EnumStr(None, "cc", "cnmf", "fmc2d", "scluster", "siplca", "vmo"),
)
AddConfigVar(
    "default_feature",
    "Default features, which the algorithms with their own ones ignore",
    StrParam("structembs"),
)

# Global analysis parameters
AddConfigVar("sample_rate", "Default Sample Rate to be used.", IntParam(22050))
AddConfigVar("n_fft", "FFT size", IntParam(4096))
AddConfigVar("hop_size", "Hop length in samples", IntParam(1024))
AddConfigVar(
    "frames_per_beat",
    "The number of frames computed per beat on multibeat",
    IntParam(3),
)
AddConfigVar(
    "frames_per_bar",
    "The number of frames computed per bar on barwise",
    IntParam(16),
)
AddConfigVar(
    "downbeat_model",
    "Model of Beat This! to estimate the downbeats",
    StrParam("small0"),
)


# Files and dirs
AddConfigVar("results_dir", "Default directory to store results.", StrParam("results"))
AddConfigVar("results_ext", "Default extension for the results file.", StrParam(".csv"))
AddConfigVar(
    "out_boundaries_ext",
    "Default extension for output audio " "bounds.",
    StrParam("-bounds.wav"),
)
AddConfigVar(
    "minimum_frames",
    "Minimum number of frames to activate algorithms.",
    IntParam(10),
)
AddConfigVar(
    "cache_dir",
    "Directory where the features are saved, so that they're only computed "
    "once for each audio file. Empty to not save them.",
    StrParam(""),
)
AddConfigVar(
    "weights_dir",
    "Directory where the weights of the models (e.g., cnn) are downloaded. "
    "Empty to use the cache directory of the user.",
    StrParam(""),
)

# Dataset files and dirs
AddConfigVar("dataset.audio_dir", "Default audio directory.", StrParam("audio"))
AddConfigVar(
    "dataset.estimations_dir", "Default estimations directory.", StrParam("estimations")
)
AddConfigVar(
    "dataset.references_dir", "Default references directory.", StrParam("references")
)
AddConfigVar(
    "dataset.audio_exts",
    "Available audio files.",
    ListParam([".wav", ".mp3", ".aif", ".flac"]),
)
AddConfigVar(
    "dataset.estimations_ext", "Extension for the estimation files.", StrParam(".jams")
)
AddConfigVar(
    "dataset.features_ext", "Extension for the features files.", StrParam(".json")
)
AddConfigVar(
    "dataset.references_ext", "Extension for the reference files.", StrParam(".jams")
)
AddConfigVar(
    "dataset.references_validation",
    "How to validate the reference files against the JAMS schema: 'warn' "
    "issues a warning for every problem found, 'strict' raises an error, "
    "and 'none' skips the validation.",
    EnumStr("warn", "strict", "none"),
)


# CQT Features
AddConfigVar("cqt.bins", "Number of frequency bins for the CQT features.", IntParam(84))
AddConfigVar(
    "cqt.norm",
    "Type of norm to use for basis function normalization.",
    FloatParam(np.inf),
)
AddConfigVar(
    "cqt.filter_scale",
    "Type of norm to use for basis function normalization.",
    FloatParam(1.0),
)
AddConfigVar(
    "cqt.ref_power",
    "Reference function to use for the logarithm power.",
    EnumStr("max", "min", "median"),
)

# Mel Features
## Mel spectrograms are defined following [1]
## [1] Ullrich, K., Schl\"uter, J., & Grill, T. (2014, October). Boundary Detection in Music Structure Analysis using Convolutional Neural Networks. In ISMIR (pp. 417-422).
AddConfigVar("mel.n_mels", "Number of mel bins.", IntParam(80))
AddConfigVar(
    "mel.f_min", "Minimum frequency for constructing the mel scale.", FloatParam(80.0)
)
AddConfigVar(
    "mel.f_max", "Maximum frequency for constructing the mel scale.", FloatParam(16000)
)

# MFCC Features
AddConfigVar("mfcc.n_mels", "Number of mel filters.", IntParam(128))
AddConfigVar("mfcc.n_mfcc", "Number of mel coefficients.", IntParam(14))
AddConfigVar(
    "mfcc.ref_power",
    "Reference function to use for the logarithm power.",
    EnumStr("max", "min", "median"),
)

# PCP Features
AddConfigVar("pcp.bins", "Number of frequency bins for the CQT.", IntParam(84))
AddConfigVar("pcp.norm", "Normalization parameter.", FloatParam(np.inf))
AddConfigVar("pcp.f_min", "Minimum frequency.", FloatParam(27.5))
AddConfigVar("pcp.n_octaves", "Number of octaves.", IntParam(6))

# Tonnetz Features
AddConfigVar("tonnetz.bins", "Number of frequency bins for the CQT.", IntParam(84))
AddConfigVar("tonnetz.norm", "Normalization parameter.", FloatParam(np.inf))
AddConfigVar("tonnetz.f_min", "Minimum frequency.", FloatParam(27.5))
AddConfigVar("tonnetz.n_octaves", "Number of octaves.", IntParam(6))

# Tempogram Features
AddConfigVar(
    "tempogram.win_length", "The size of the window of the tempogram.", IntParam(192)
)
