.. _benchmark:

Benchmark
=========

These are the results of the algorithms in MSAF, with their default parameters and the ``pcp`` features (``feature="pcp"``, synchronized to the beats, except for ``cbm``, which uses the :ref:`barwise features <barwise>` by default), on four of the datasets of `msaf-data <https://github.com/urinieto/msaf-data>`_ (see :ref:`datasets`).
The results with the default features, ``structembs``, are :ref:`below <benchmark_embeddings>`.
They can help you choose an algorithm for your data, or compare a new one with the existing ones.

Datasets
--------

The results are on the tracks of each dataset that we have the audio for, evaluated against the first annotation of each track:

=========== ====== ===========================================
Dataset     Tracks Reference
=========== ====== ===========================================
BeatlesTUT  161    TUT annotations
SPAM        50     Large-scale segments of the first annotator
Isophonics  271    Isophonics annotations
SALAMI      1164   Functions of the first annotator
=========== ====== ===========================================

Boundaries
----------

The F-measure of the hit rate of the boundaries, with a window of 3 seconds (``HitRate_3F``) and of 0.5 seconds (``HitRate_0.5F``), as described in :ref:`eval`.

F@3, and seconds per track:

========= ========== ===== ========== ====== =======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Seconds
========= ========== ===== ========== ====== =======
sf        0.680      0.454 0.645      0.536  1.31
foote     0.571      0.443 0.581      0.528  0.21
olda      0.598      0.477 0.604      0.542  1.24
scluster  0.608      0.469 0.586      0.497  0.80
cnmf      0.544      0.425 0.535      0.463  1.64
cc        0.594      0.466 0.593      0.516  0.32
siplca    0.549      0.428 0.538      0.473  0.66
vmo       0.437      0.371 0.452      0.401  0.58
cbm       0.581      0.477 0.586      0.501  0.07
cnn       0.713      0.577 0.718      0.631  1.18
========= ========== ===== ========== ====== =======

F@0.5:

========= ========== ===== ========== ======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI
========= ========== ===== ========== ======
sf        0.338      0.207 0.318      0.261
foote     0.308      0.230 0.319      0.286
olda      0.399      0.305 0.400      0.361
scluster  0.378      0.303 0.358      0.327
cnmf      0.280      0.224 0.288      0.254
cc        0.282      0.212 0.287      0.254
siplca    0.308      0.248 0.314      0.285
vmo       0.210      0.171 0.230      0.204
cbm       0.386      0.271 0.441      0.343
cnn       0.532      0.419 0.542      0.465
========= ========== ===== ========== ======

``cnn`` is the only algorithm that was trained with songs of these datasets (and of `Harmonix <https://github.com/urinieto/harmonixset>`_), so its results need some care.
It has five networks, each trained without a fifth of the songs, and each track is evaluated with the one that wasn't trained with it, nor with any duplicate of it that we found in the other datasets.
None of them was trained with the songs of SPAM, where the results are the ones of the average of the five networks, which is what the algorithm uses by default.

Labels
------

The labels of the annotated boundaries (``boundaries_id="gt"``), so that they don't depend on the boundary algorithm.
Sf is the F-measure of the normalized conditional entropy scores (``Sf``), and PWF the pairwise frame clustering F-measure (``PWF``).

Sf, and seconds per track:

========= ========== ===== ========== ====== =======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Seconds
========= ========== ===== ========== ====== =======
fmc2d     0.875      0.808 0.882      0.776  0.26
scluster  0.782      0.741 0.765      0.709  0.82
cnmf      0.801      0.714 0.788      0.716  0.90
cc        0.847      0.761 0.826      0.744  0.33
siplca    0.821      0.752 0.806      0.727  0.69
vmo       0.794      0.853 0.836      0.771  0.60
========= ========== ===== ========== ====== =======

PWF:

========= ========== ===== ========== ======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI
========= ========== ===== ========== ======
fmc2d     0.794      0.678 0.798      0.688
scluster  0.724      0.609 0.686      0.634
cnmf      0.740      0.578 0.703      0.651
cc        0.783      0.635 0.737      0.669
siplca    0.746      0.625 0.707      0.649
vmo       0.618      0.717 0.678      0.636
========= ========== ===== ========== ======

.. _benchmark_barwise:

Barwise features
----------------

The same results with the :ref:`barwise features <barwise>` (``barwise=True``), with the downbeats estimated with Beat This!.
``olda`` doesn't support them.

Compared with the beats, most of the algorithms place the boundaries more precisely: F@0.5 is higher in all the datasets with ``sf``, ``foote``, ``cnmf``, ``cc``, ``vmo``, and ``cnn``.
F@3 changes less, and it's lower with ``cc`` and ``siplca``.
The labels of ``scluster`` are better in all the datasets, and the ones of ``fmc2d``, the most accurate algorithm with the beats, are worse in most of them. The rest change less.

The results on BeatlesTUT and Isophonics (which also has the Beatles) could be optimistic, since Beat This! may have been trained with some of these tracks.
On SALAMI, 18 tracks have too few bars to be segmented, and count as a single segment.

Boundaries, F@3, and seconds per track:

========= ========== ===== ========== ====== =======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Seconds
========= ========== ===== ========== ====== =======
cbm       0.581      0.477 0.586      0.501  0.07
cnn       0.715      0.580 0.720      0.628  1.17
sf        0.683      0.466 0.655      0.541  0.98
foote     0.584      0.480 0.600      0.519  0.05
scluster  0.612      0.461 0.619      0.513  0.17
cnmf      0.547      0.414 0.545      0.459  0.26
cc        0.565      0.433 0.563      0.488  0.08
siplca    0.515      0.423 0.522      0.456  0.62
vmo       0.491      0.387 0.492      0.412  0.17
========= ========== ===== ========== ====== =======

Boundaries, F@0.5:

========= ========== ===== ========== ======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI
========= ========== ===== ========== ======
cbm       0.386      0.271 0.441      0.343
cnn       0.548      0.421 0.601      0.507
sf        0.389      0.251 0.397      0.325
foote     0.379      0.278 0.409      0.347
scluster  0.390      0.258 0.426      0.344
cnmf      0.318      0.232 0.334      0.279
cc        0.316      0.221 0.330      0.284
siplca    0.280      0.231 0.320      0.273
vmo       0.244      0.190 0.270      0.230
========= ========== ===== ========== ======

Labels, Sf, and seconds per track:

========= ========== ===== ========== ====== =======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Seconds
========= ========== ===== ========== ====== =======
fmc2d     0.828      0.806 0.843      0.734  0.08
scluster  0.807      0.772 0.799      0.733  0.19
cnmf      0.794      0.724 0.785      0.693  0.16
cc        0.817      0.767 0.823      0.716  0.09
siplca    0.814      0.766 0.827      0.726  0.64
vmo       0.792      0.850 0.830      0.749  0.17
========= ========== ===== ========== ====== =======

Labels, PWF:

========= ========== ===== ========== ======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI
========= ========== ===== ========== ======
fmc2d     0.722      0.682 0.735      0.647
scluster  0.759      0.643 0.724      0.674
cnmf      0.739      0.606 0.704      0.644
cc        0.745      0.645 0.734      0.650
siplca    0.712      0.632 0.716      0.643
vmo       0.620      0.718 0.670      0.628
========= ========== ===== ========== ======

.. _benchmark_embeddings:

Embeddings
----------

The same results with the :ref:`structural embeddings <embeddings>` (``feature="structembs"``), synchronized to the beats, except for ``cbm``.
``olda``, ``scluster``, and ``cnn`` don't use the selected features.

Compared with ``pcp``, ``cbm``, ``foote``, and ``cnmf`` find better boundaries in all the datasets, both at 3 and at 0.5 seconds, and ``siplca`` at 3 seconds.
``foote`` is the most accurate algorithm at 3 seconds in SPAM, Isophonics, and SALAMI, after ``cnn``, which was trained with annotations.
On the other hand, the boundaries of ``sf`` are worse with them, and so are the labels of ``fmc2d``, ``cc``, and ``vmo``.

The network was trained without any annotations.
Eight of these tracks (3 in SPAM, 3 in Isophonics, and 2 in SALAMI) are also in the Harmonix set, which it was trained with.
Without them, the differences with ``pcp`` of ``cbm``, ``foote``, and ``sf`` are the same, within 0.003.

Boundaries, F@3:

========= ========== ===== ========== ======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI
========= ========== ===== ========== ======
sf        0.608      0.419 0.591      0.505
foote     0.642      0.510 0.650      0.580
cnmf      0.614      0.494 0.618      0.538
cc        0.592      0.431 0.592      0.512
siplca    0.566      0.457 0.571      0.523
vmo       0.461      0.354 0.451      0.396
cbm       0.635      0.504 0.645      0.557
========= ========== ===== ========== ======

Boundaries, F@0.5:

========= ========== ===== ========== ======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI
========= ========== ===== ========== ======
sf        0.310      0.186 0.305      0.254
foote     0.359      0.249 0.358      0.315
cnmf      0.345      0.257 0.344      0.311
cc        0.285      0.237 0.292      0.271
siplca    0.313      0.253 0.306      0.291
vmo       0.254      0.211 0.260      0.240
cbm       0.419      0.303 0.449      0.364
========= ========== ===== ========== ======

Labels, Sf:

========= ========== ===== ========== ======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI
========= ========== ===== ========== ======
fmc2d     0.846      0.794 0.874      0.750
cnmf      0.812      0.735 0.802      0.732
cc        0.808      0.755 0.800      0.732
siplca    0.820      0.801 0.834      0.761
vmo       0.778      0.837 0.814      0.740
========= ========== ===== ========== ======

Labels, PWF:

========= ========== ===== ========== ======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI
========= ========== ===== ========== ======
fmc2d     0.750      0.660 0.787      0.655
cnmf      0.751      0.622 0.717      0.665
cc        0.722      0.633 0.693      0.648
siplca    0.727      0.675 0.731      0.671
vmo       0.587      0.722 0.634      0.587
========= ========== ===== ========== ======

Speed
-----

The seconds in the tables are the mean time per track to run each algorithm on an Apple M3 Max, with a single thread per track (and 8 tracks in parallel).
They're approximate, since they depend on the machine and on its load.
They don't include the features.
The ones of ``cnn`` include loading the audio and analyzing it, since it doesn't use the features to find the boundaries, and are the ones of the average of the five networks (on SPAM).
Computing them takes 10 to 25 seconds per track, depending on its duration (also with a single thread), much more than any of the algorithms.
To run several algorithms on the same tracks, use a ``cache_dir``, so that the features are only computed once (see :ref:`features`).

Which algorithm to use
----------------------

For boundaries, ``cnn`` is the most accurate in all the datasets, especially at 0.5 seconds, and even more precise with the barwise features.

Among the rest, which don't use neural networks, ``sf`` is the most accurate at 3 seconds on BeatlesTUT and Isophonics, and ``olda`` on SPAM and SALAMI.
``olda`` is also the most accurate at 0.5 seconds, except on Isophonics, where ``cbm`` is.
With the barwise features, ``sf`` and ``foote`` are more precise at 0.5 seconds, and at least as accurate at 3 seconds in most of the datasets.
``foote`` is about 6 times faster than both, and close to them on SALAMI.

For labels, ``fmc2d`` is the most accurate on all the datasets but SPAM (where ``vmo`` is), and also the fastest.

To analyze a large collection, most of the time goes to the features: about 15 seconds per track with a single thread, or about 3 hours for 10,000 tracks on 14 cores.
Running ``foote`` and ``fmc2d`` on them adds less than half a second per track.

Running the benchmark
---------------------

The tables above were computed with `examples/benchmark.py <https://github.com/urinieto/msaf/blob/main/examples/benchmark.py>`_.
To compute them again, or on your own datasets::

    python examples/benchmark.py ~/datasets/BeatlesTUT ~/datasets/SPAM \
        ~/datasets/Isophonics ~/datasets/SALAMI --out results.csv --format rst

With ``--barwise``, all the algorithms use the barwise features (``olda`` must be excluded, with ``--algorithms``).

cnmf, cc and siplca aren't deterministic: the script uses the same random seed for every track, but their results vary by about ±0.015 with other seeds.

To compare the results with the ones of the `ISMIR 2016 paper <https://ccrma.stanford.edu/~urinieto/MARL/publications/ISMIR2016-NietoBello.pdf>`_, use `examples/compare_2016.py <https://github.com/urinieto/msaf/blob/main/examples/compare_2016.py>`_.

.. _benchmark-2016:

Differences with the 2016 paper
-------------------------------

``sf`` is the algorithm with the largest drop since the paper.
To find out why, we ran the software of the paper again (MSAF of April 2015, with librosa 0.4.0rc1) on the same audio.
This is the F-measure at 3 seconds of ``sf``, on the tracks that both have (every 2nd track of Isophonics, and every 6th of SALAMI):

=========== ====== ===== ============= =====
Dataset     Tracks Paper 2015 software Now
=========== ====== ===== ============= =====
BeatlesTUT  161    0.701 0.705         0.688
Isophonics  136    0.681 0.671         0.663
SALAMI      136    0.563 0.565         0.527
=========== ====== ===== ============= =====

The old software still obtains the results of the paper, so the audio and the annotations aren't the cause.
Combining the old and new parts on BeatlesTUT and SALAMI shows that the difference is in the input of the algorithm:

* **Beats**: with the current beats, the ``sf`` of 2015 loses about 0.02 on BeatlesTUT and 0.05 on SALAMI. The default parameters of the beat tracker of librosa changed in March 2015, after the version used in the paper, and it found more beats (about 10% more on SALAMI).
* **Chroma**: the current ``pcp`` features lose about 0.02 more than the ones of 2015, close to the margin of error (±0.013).
* **Algorithm**: with the same features, the current ``sf`` is about 0.02 better than the one of 2015, which compensates for part of the loss.

Using the beat tracking parameters of 2015 doesn't improve the current ``sf`` on BeatlesTUT, since it analyzes the features at a fixed rate and only uses the beats to place the boundaries.
