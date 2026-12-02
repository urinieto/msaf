.. _benchmark:

Benchmark
=========

These are the results of the algorithms in MSAF, with their default parameters and the ``pcp`` features, on four of the datasets of `msaf-data <https://github.com/urinieto/msaf-data>`_ (see :ref:`datasets`).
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
========= ========== ===== ========== ======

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

Speed
-----

The seconds in the tables are the mean time per track to run each algorithm on an Apple M3 Max, with a single thread per track (and 8 tracks in parallel).
They're approximate, since they depend on the machine and on its load.
They don't include the features, which MSAF computes the first time it analyzes a track, and stores in the ``features`` folder of the dataset.
Computing them takes 10 to 25 seconds per track, depending on its duration (also with a single thread), much more than any of the algorithms.
Since they're stored, running other algorithms on the same tracks doesn't compute them again.

Which algorithm to use
----------------------

For boundaries, ``sf`` is the most accurate at 3 seconds on BeatlesTUT and Isophonics, and ``olda`` on SPAM and SALAMI.
``olda`` is also the most accurate at 0.5 seconds on all the datasets.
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

cnmf, cc and siplca aren't deterministic: the script uses the same random seed for every track, but their results vary by about ±0.015 with other seeds.

To compare the results with the ones of the `ISMIR 2016 paper <https://ccrma.stanford.edu/~urinieto/MARL/publications/ISMIR2016-NietoBello.pdf>`_, use `examples/compare_2016.py <https://github.com/urinieto/msaf/blob/main/examples/compare_2016.py>`_.
