.. _features:

Features
========

Multiple audio features are available in MSAF, mostly implemented using
`librosa <https://github.com/librosa/librosa>`_.

The default ones are ``structembs``, the :ref:`embeddings <embeddings>` of a neural network.
Use the ``feature`` parameter to choose other ones, or ``default_feature`` in the config (see :ref:`config`) to always use them::

    msaf.process(audio_file, boundaries_id="sf", feature="pcp")

Most of the boundary algorithms are more accurate with ``structembs``, but ``sf`` is more accurate with ``pcp``, and so are the labels of ``fmc2d``, ``cc``, and ``vmo`` (see the :ref:`benchmark <benchmark_embeddings>`).

Saving the Features
-------------------

Computing the features takes much longer than running most of the algorithms.
By default, MSAF computes them every time that ``process`` is called.
To run multiple algorithms, or the same one with different parameters, set a directory to save them::

    msaf.process(audio_file, boundaries_id="foote", cache_dir="my_features")
    msaf.process(audio_file, boundaries_id="sf", cache_dir="my_features")  # Much faster

The results are the same with and without it.
To always use the same directory, set ``cache_dir`` in your ``.msafrc`` file (see :ref:`config`)::

    [global]
    cache_dir = ~/.cache/msaf

Previous versions of MSAF always saved the features of a dataset in its ``features`` directory.
To keep using them, set that directory as the ``cache_dir``.

The features are computed again when their parameters or the size of the audio file change.
The directory never gets cleaned automatically, but it's always safe to delete it.

.. _barwise:

Barwise Features
----------------

By default, the features are synchronized to the beats: there is a row for each beat.
With ``barwise=True``, there is a row for each bar instead::

    msaf.process(audio_file, boundaries_id="foote", barwise=True)

``cbm`` was designed for these features, so it's the only algorithm that uses them by default.
To run it on the beats, use ``barwise=False``.

Each row contains the features of 16 evenly spaced subdivisions of the bar (see ``frames_per_bar`` in :ref:`config`), as in `Marmoret et al. 2023 <https://doi.org/10.5334/tismir.167>`_.
The boundaries are always at the start of a bar.

They need the downbeats (i.e., the first beat of each bar), which are estimated with `Beat This! <https://github.com/CPJKU/beat_this>`_.
It uses PyTorch, so it's not installed by default::

    pip install "msaf[downbeats]"

With ``annot_beats=True``, they're read from the reference beats instead, which doesn't need Beat This!.
They must have their position in the bar as their value (1 for the downbeats).

The algorithms have different default parameters with these features, since their lengths are in bars.
They can be found in the ``config_barwise`` dictionary of the ``config.py`` file of each algorithm.
``olda`` doesn't support them, because it uses a pre-trained transform.

.. _embeddings:

Embeddings
----------

The embeddings are the output of a neural network. For now, there is one type of them, ``structembs``, which are trained to find the structure of the songs::

    msaf.process(audio_file, boundaries_id="foote", feature="structembs")

They're based on the ones of `McCallum (2019) <https://arxiv.org/abs/2108.12955>`_.
The network learned, without any annotations, that the beats that are close to each other in a song should be similar, and the ones that are far away should be different.
We trained it with 912 songs of the `Harmonix set <https://github.com/urinieto/harmonixset>`_. See the :ref:`benchmark <benchmark_embeddings>` for the results of the algorithms with these features.

There's an embedding of 128 dimensions for each beat, which describes the four beats around it.
The algorithms can use them as any other features, except ``olda`` and ``scluster``, which always use their own ones, and ``cnn``, which analyzes the audio.

The weights of the network (15 MB) are downloaded the first time that they're used (see :doc:`install` to use them without an internet connection).

Features JSON Files
-------------------

There is a ``json`` file for each audio file, with the same name.
If two audio files have the same name (in different directories), use a different ``cache_dir`` for each one.
Otherwise, the results are still correct, but each one overwrites the features of the other.

The format of the ``json`` file is as follows:

.. code-block:: json

    {
        "globals": {
            "audio_file": "<path to audio file>",
            "audio_size": "<size of the audio file in bytes>",
            "dur": "<duration of audio>",
            "sample_rate": "<sample rate>",
            "hop_length": "<hop lenght>",
            "frames_per_beat": "<frames per beat>"
        },
        "metadata": {
            "timestamp": "<YYYY/MM/DD hh:mm:ss>",
            "versions": {
                "numpy": "<numpy version>",
                "msaf": "<msaf version>",
                "librosa": "<librosa version>"
            }
        }
        "<feature_id>": {
            "framesync": [
                [ 0.0, 0.0, "..." ],
                "..."
            ],
            "est_beatsync": [
                [ 0.0, 0.0, "..." ],
                "..."
            ],
            "ann_beatsync": [
                [ 0.0, 0.0, "..." ],
                "..."
            ],
            "est_multibeat": [
                [0.0, 0.0, "..."],
                "..."
            ],
            "ann_multibeat": [
                [0.0, 0.0, "..."],
                "..."
            ],
            "params": {
                "<param_name1>": "<param_value2>",
                "<param_name1>": "<param_value2>",
                "..."
            }
        }
        "est_beatsync_times": [ 0.0, 1.0, "..." ],
        "ann_beatsync_times": [ 0.0, 1.0, "..." ],
        "est_multibeat_times": [ 0.0, 1.0, "..." ],
        "ann_multibeat_times": [ 0.0, 1.0, "..." ],
        "est_beats": [ 0.0, 1.0, "..." ],
        "ann_beats": [ 0.0, 1.0, "..." ]
    }

A brief description for the main keys of this ``json`` file follows:

* ``globals``: contains a set of global parameters used to compute the features.
* ``metadata``: contains a set of meta-parameters that might become useful for debugging purposes.
* ``est_beats``: contains the set of estimated beats, in seconds (using librosa).
* ``ann_beats``: contains the set of reference beats, in seconds (only exists if reference beats are available).
* ``est_downbeats``: contains the estimated downbeats, in seconds, and the model that estimated them (only exists if the barwise features were used).
* ``est_beatsync_times``: contains the set times associated with each (estimated-)beat-synchronous feature (might differ with `est_beats` in the beginning or end).
* ``ann_beatsync_times``: contains the set times associated with each (annotated-)beat-synchronous feature (might differ with `ann_beats` in the beginning or end).
* ``est_multibeat_times``: contains the start time of each (estimated-)multibeat feature, i.e., all estimated beats except the last one.
* ``ann_multibeat_times``: contains the start time of each (annotated-)multibeat feature, i.e., all annotated beats except the last one (only exists if reference beats are available).

* ``<feature_id>`` (e.g., ``pcp``, ``mfcc``): contains the actual features of the given audio file. Inside this key the following sub-keys can be found:

    * ``framesync``: Actual frame-wise features.
    * ``est_beatsync``: Features synchronized to the estimated beats.
    * ``ann_beatsync``: Features synchronized to the reference beats (only exists if reference beats are available).
    * ``est_multibeat``: Beatwise features using the estimated beats: one row per beat, made of the features of its `frames_per_beat` evenly spaced subdivisions (so each row has `frames_per_beat` times more dimensions).
    * ``ann_multibeat``: Same as ``est_multibeat``, using the reference beats (only exists if reference beats are available). Multibeat features are not supported by OLDA, which uses a pre-trained transform.
    * ``params``: A set of parameters of the actual type of features.

Pre-computed features for the `SPAM dataset <https://github.com/urinieto/msaf-data/tree/master/SPAM>`_ can be found `here <https://ccrma.stanford.edu/%7Eurinieto/SPAM/SPAM-features.tgz>`_.


Available Features
------------------

.. automodule:: msaf.features

Adding New Features to MSAF
---------------------------

MSAF is written such that adding new features should be relatively painless.
Follow these steps:

    1. Add a new class that inherits from ``Features`` in the file `features.py <https://github.com/urinieto/msaf/blob/main/msaf/features.py>`_.
    2. Implement the following methods: ``__init``, ``get_id``, and ``compute_features``:

        * ``__init__``: The constructor should accept the necessary parameters for the computation of the features, plus the ``file_struct`` (the audio file encapsulated in the `FileStruct` class), and ``feat_type`` (the type of features).
        * ``get_id``: Class method that returns the identifier of the new type of features.
        * ``compute_features``: The actual implementation of the features. Here the parameters of the constructor should be read.

In the `features.py <https://github.com/urinieto/msaf/blob/main/msaf/features.py>`_ file the existing features of MSAF are found, which can be used as starting points. See `custom_feature.py <https://github.com/urinieto/msaf/blob/main/examples/custom_feature.py>`_ for a complete example.
