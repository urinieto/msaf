.. _benchmark:

Benchmark
=========

These are the results of the algorithms in MSAF, with their default parameters and the ``pcp`` features (``feature="pcp"``, synchronized to the beats, except for ``cbm``, which uses the :ref:`barwise features <barwise>` by default), on four of the datasets of `msaf-data <https://github.com/urinieto/msaf-data>`_ and on the `Harmonix set <https://github.com/urinieto/harmonixset>`_ (see :ref:`datasets`).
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
Harmonix    912    Original annotations of the Harmonix set
=========== ====== ===========================================

The results on Harmonix are on the original recordings.
With the audio `rebuilt from YouTube <https://github.com/urinieto/harmonixset#using-youtube-audio>`_, which anyone can obtain, they're nearly the same: none of the mean scores changes by more than 0.014.

Boundaries
----------

The F-measure of the hit rate of the boundaries, with a window of 3 seconds (``HitRate_3F``) and of 0.5 seconds (``HitRate_0.5F``), as described in :ref:`eval`.

.. image:: images/benchmark_boundaries.png
   :alt: Results of the boundary algorithms, which are also in the tables below

F@3, and seconds per track:

========= ========== ===== ========== ====== ======== =======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Harmonix Seconds
========= ========== ===== ========== ====== ======== =======
sf        0.688      0.472 0.653      0.547  0.591    1.16
foote     0.576      0.452 0.575      0.532  0.541    0.05
olda      0.615      0.485 0.613      0.538  0.592    0.93
scluster  0.599      0.468 0.578      0.509  0.536    0.47
cnmf      0.538      0.427 0.539      0.470  0.456    1.79
cc        0.593      0.466 0.587      0.525  0.537    0.14
siplca    0.558      0.444 0.551      0.482  0.469    0.46
vmo       0.430      0.386 0.445      0.404  0.419    0.38
cbm       0.572      0.467 0.578      0.498  0.587    0.07
cnn       0.722      0.584 0.718      0.638  0.689    0.99
========= ========== ===== ========== ====== ======== =======

F@0.5:

========= ========== ===== ========== ====== ========
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Harmonix
========= ========== ===== ========== ====== ========
sf        0.328      0.225 0.315      0.265  0.215
foote     0.307      0.242 0.319      0.286  0.206
olda      0.420      0.318 0.412      0.360  0.368
scluster  0.377      0.306 0.356      0.330  0.295
cnmf      0.275      0.206 0.284      0.259  0.175
cc        0.271      0.215 0.271      0.259  0.191
siplca    0.331      0.243 0.320      0.286  0.231
vmo       0.210      0.187 0.224      0.204  0.156
cbm       0.381      0.271 0.432      0.344  0.414
cnn       0.539      0.425 0.542      0.470  0.501
========= ========== ===== ========== ====== ========

``cnn`` is the only algorithm that was trained with the annotated sections of these datasets, so its results need some care.
It has five networks, each trained without a fifth of the songs, and each track is evaluated with the one that wasn't trained with it, nor with any duplicate of it that we found in the other datasets.
None of them was trained with the songs of SPAM, where the results are the ones of the average of the five networks, which is what the algorithm uses by default. The same goes for the 3 songs of Harmonix that are also in SPAM.
The songs of an artist can be both in the training and in the evaluation, so the results on BeatlesTUT and Isophonics, which have many songs of the Beatles, could be optimistic.

Labels
------

The labels of the annotated boundaries (``boundaries_id="gt"``), so that they don't depend on the boundary algorithm.
Sf is the F-measure of the normalized conditional entropy scores (``Sf``), and PWF the pairwise frame clustering F-measure (``PWF``).

.. image:: images/benchmark_labels.png
   :alt: Results of the label algorithms, which are also in the tables below

Sf, and seconds per track:

========= ========== ===== ========== ====== ======== =======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Harmonix Seconds
========= ========== ===== ========== ====== ======== =======
fmc2d     0.871      0.811 0.881      0.777  0.829    0.07
scluster  0.764      0.739 0.752      0.710  0.721    0.48
cnmf      0.796      0.725 0.779      0.719  0.733    0.90
cc        0.841      0.763 0.829      0.747  0.786    0.15
siplca    0.828      0.769 0.816      0.732  0.742    0.46
vmo       0.798      0.861 0.841      0.772  0.812    0.38
========= ========== ===== ========== ====== ======== =======

PWF:

========= ========== ===== ========== ====== ========
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Harmonix
========= ========== ===== ========== ====== ========
fmc2d     0.788      0.685 0.797      0.688  0.743
scluster  0.700      0.612 0.671      0.635  0.630
cnmf      0.734      0.602 0.694      0.653  0.659
cc        0.778      0.634 0.741      0.673  0.704
siplca    0.756      0.650 0.725      0.655  0.662
vmo       0.626      0.737 0.687      0.638  0.656
========= ========== ===== ========== ====== ========

.. _benchmark_barwise:

Barwise features
----------------

The same results with the :ref:`barwise features <barwise>` (``barwise=True``), with the downbeats estimated with Beat This!.
``olda`` doesn't support them.

Compared with the beats, most of the algorithms place the boundaries more precisely: F@0.5 is higher in all the datasets with ``sf``, ``foote``, ``cnmf``, ``cc``, and ``vmo``, and in all but SPAM with ``cnn``.
F@3 changes less, and it's lower with ``cnmf``, ``cc``, and ``siplca``.
The labels of ``scluster`` are better in all the datasets, and the ones of ``fmc2d``, the most accurate algorithm with the beats, are worse. The rest change less in most of the cases.

The results on Harmonix, BeatlesTUT, and Isophonics (which also has the Beatles) could be optimistic, also the ones of ``cbm`` in the tables above, since Beat This! was `trained <https://github.com/CPJKU/beat_this_annotations>`_ with the beats of Harmonix and of the Beatles.
On SALAMI, 18 tracks have too few bars to be segmented, and count as a single segment.

Boundaries, F@3, and seconds per track:

========= ========== ===== ========== ====== ======== =======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Harmonix Seconds
========= ========== ===== ========== ====== ======== =======
cbm       0.572      0.467 0.578      0.498  0.587    0.08
cnn       0.725      0.587 0.720      0.635  0.693    0.93
sf        0.687      0.476 0.658      0.546  0.595    1.16
foote     0.586      0.484 0.597      0.524  0.573    0.06
scluster  0.600      0.454 0.607      0.518  0.571    0.20
cnmf      0.525      0.414 0.532      0.465  0.453    0.29
cc        0.567      0.436 0.571      0.494  0.524    0.09
siplca    0.535      0.436 0.534      0.464  0.453    0.61
vmo       0.476      0.390 0.483      0.416  0.404    0.19
========= ========== ===== ========== ====== ======== =======

Boundaries, F@0.5:

========= ========== ===== ========== ====== ========
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Harmonix
========= ========== ===== ========== ====== ========
cbm       0.381      0.271 0.432      0.344  0.414
cnn       0.555      0.425 0.601      0.513  0.534
sf        0.398      0.264 0.399      0.329  0.301
foote     0.374      0.289 0.403      0.351  0.345
scluster  0.378      0.257 0.413      0.347  0.369
cnmf      0.308      0.234 0.339      0.285  0.220
cc        0.312      0.233 0.336      0.287  0.237
siplca    0.302      0.238 0.333      0.279  0.221
vmo       0.239      0.194 0.267      0.231  0.158
========= ========== ===== ========== ====== ========

Labels, Sf, and seconds per track:

========= ========== ===== ========== ====== ======== =======
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Harmonix Seconds
========= ========== ===== ========== ====== ======== =======
fmc2d     0.826      0.801 0.849      0.734  0.809    0.09
scluster  0.800      0.763 0.785      0.731  0.773    0.20
cnmf      0.785      0.685 0.779      0.688  0.717    0.18
cc        0.816      0.754 0.813      0.711  0.783    0.10
siplca    0.815      0.785 0.830      0.726  0.770    0.62
vmo       0.790      0.855 0.829      0.751  0.807    0.20
========= ========== ===== ========== ====== ======== =======

Labels, PWF:

========= ========== ===== ========== ====== ========
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Harmonix
========= ========== ===== ========== ====== ========
fmc2d     0.722      0.675 0.749      0.646  0.716
scluster  0.747      0.643 0.707      0.667  0.690
cnmf      0.724      0.549 0.695      0.637  0.649
cc        0.742      0.636 0.718      0.646  0.701
siplca    0.712      0.648 0.719      0.640  0.671
vmo       0.618      0.725 0.668      0.629  0.650
========= ========== ===== ========== ====== ========

.. _benchmark_embeddings:

Embeddings
----------

The same results with the :ref:`structural embeddings <embeddings>` (``feature="structembs"``), synchronized to the beats, except for ``cbm``.
``olda``, ``scluster``, and ``cnn`` don't use the selected features.

Compared with ``pcp``, ``cbm``, ``foote``, and ``cnmf`` find better boundaries in all the datasets, both at 3 and at 0.5 seconds, and ``siplca`` at 3 seconds.
With them, ``foote`` is the most accurate algorithm at 3 seconds in SPAM and SALAMI, after ``cnn``, which was trained with annotations, and about as accurate as ``sf`` with ``pcp`` in Isophonics. In Harmonix, ``cbm`` is, only 0.015 below ``cnn``.
The labels of ``cnmf`` are also better in all the datasets.
On the other hand, the boundaries of ``sf`` are worse, and so are the labels of ``fmc2d`` and ``vmo``, and the ones of ``cc`` in all the datasets but SPAM, where they're the same.

The network was trained without any annotations, but with the songs of Harmonix, so the results on this dataset could be optimistic.
Eight of the tracks of the others (3 in SPAM, 3 in Isophonics, and 2 in SALAMI) are also in Harmonix.
Without them, the differences with ``pcp`` of ``cbm``, ``foote``, and ``sf`` are the same, within 0.005.

Boundaries, F@3:

========= ========== ===== ========== ====== ========
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Harmonix
========= ========== ===== ========== ====== ========
sf        0.615      0.423 0.591      0.510  0.541
foote     0.650      0.516 0.650      0.587  0.641
cnmf      0.622      0.502 0.620      0.544  0.571
cc        0.590      0.432 0.582      0.521  0.518
siplca    0.572      0.462 0.571      0.528  0.543
vmo       0.467      0.359 0.451      0.401  0.323
cbm       0.643      0.511 0.645      0.563  0.674
========= ========== ===== ========== ====== ========

Boundaries, F@0.5:

========= ========== ===== ========== ====== ========
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Harmonix
========= ========== ===== ========== ====== ========
sf        0.313      0.189 0.304      0.257  0.197
foote     0.364      0.249 0.359      0.318  0.292
cnmf      0.351      0.262 0.345      0.314  0.247
cc        0.290      0.218 0.299      0.276  0.186
siplca    0.319      0.255 0.307      0.294  0.235
vmo       0.258      0.214 0.260      0.243  0.128
cbm       0.424      0.307 0.449      0.368  0.472
========= ========== ===== ========== ====== ========

Labels, Sf:

========= ========== ===== ========== ====== ========
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Harmonix
========= ========== ===== ========== ====== ========
fmc2d     0.846      0.795 0.873      0.751  0.809
cnmf      0.812      0.738 0.802      0.733  0.782
cc        0.804      0.763 0.799      0.735  0.772
siplca    0.818      0.800 0.833      0.761  0.825
vmo       0.778      0.837 0.814      0.740  0.773
========= ========== ===== ========== ====== ========

Labels, PWF:

========= ========== ===== ========== ====== ========
Algorithm BeatlesTUT SPAM  Isophonics SALAMI Harmonix
========= ========== ===== ========== ====== ========
fmc2d     0.750      0.663 0.785      0.656  0.715
cnmf      0.752      0.625 0.718      0.665  0.712
cc        0.714      0.632 0.688      0.651  0.674
siplca    0.726      0.673 0.730      0.671  0.737
vmo       0.587      0.722 0.634      0.587  0.579
========= ========== ===== ========== ====== ========

.. _benchmark-comparison:

Comparison with other systems
-----------------------------

How ``cnn``, the most accurate boundary algorithm in MSAF, compares with two other types of systems:

- `SCALE <https://github.com/Multimodal-Music-Research-Lab/SCALE>`_ (`Li & Ju, 2026 <https://arxiv.org/abs/2610.26253>`_), which has the best published results that we know of on these songs. It's based on MuQ, a large network pretrained with music, and also uses the lyrics.
- Gemini 4 (Carbon and Neon), general-purpose models that can listen to audio, without any training for this task.

They're evaluated on the 200 songs of the `Harmonix set <https://github.com/urinieto/harmonixset>`_ that are in `SongFormBench <https://huggingface.co/datasets/ASLP-lab/SongFormBench>`_, with its corrected annotations:

=============== ===== ===== ============= ================
System          F@3   F@0.5 Section names Seconds per song
=============== ===== ===== ============= ================
cnn             0.727 0.496 no            8
SCALE           0.822 0.731 82%           not published
Gemini 4 Carbon 0.846 0.483 83%           30
Gemini 4 Neon   0.859 0.554 84%           41
=============== ===== ===== ============= ================

The section names are the percentage of the time with the right one of seven: intro, verse (or pre-chorus), chorus, bridge, instrumental, outro, and silence.
The algorithms in MSAF find which sections are similar, but not their names.

Some details to take into account:

- SCALE was partially trained with Harmonix: with 512 of its other songs, and 200 more to choose the best version. The annotations are public, so Gemini may have seen them.
- ``cnn`` is a network trained for this comparison without any song of Harmonix, nor the copies of them that we found in the other datasets: only with 1394 songs of BeatlesTUT, Isophonics, and SALAMI. The five networks in MSAF were also trained with Harmonix. Evaluating each song with the one that wasn't trained with it, but was with other songs of the set, as in the tables above, F@3 is 0.745 and F@0.5 is 0.557. They're higher than in those tables mostly because of the corrected annotations: with the original ones, they're about 0.70 and 0.52 on these songs.
- The results of SCALE are the ones of its paper, which uses the same metrics (``HitRate_3F`` and ``HitRate_0.5F``). We didn't run it.
- The results of ``cnn`` and Gemini are on 199 of the 200 songs: the other one is also in SPAM, so it was left out of the evaluation.
- With 95% confidence, the F-measures of ``cnn`` and Gemini have a margin of about ±0.015 at 3 seconds, and ±0.02 to ±0.03 at 0.5 seconds.
- The seconds are the mean time per song, from the audio file to the boundaries. The ones of ``cnn`` are on an Apple M3 Max, one song at a time, with the features and the five networks of MSAF, measured on 15 songs of Harmonix. The ones of Gemini are the wait for each answer, with 24 songs at a time, on the whole set, in December 2026. Half of the answers of Carbon took about 10 seconds or less.
- Gemini ran once, with a medium level of reasoning, on mono MP3 files of 64 kbps. This was the prompt:

.. code-block:: text

    Listen to the whole song and find its structure: the sections that a musician would mark (e.g., verses and choruses), which usually last between 8 and 40 seconds and start on a downbeat.

    Give the start time of every section, from the beginning to the end of the recording, as precisely as you can.

    Labels: intro, verse, prechorus, chorus, postchorus, bridge, inst, solo, break, outro, silence. Use "inst" for instrumental sections, and "silence" for silence at the beginning or the end.

    Answer only with JSON, without any other text: {"sections": [{"start": "M:SS.s", "label": "..."}, ...], "end": "M:SS.s"}

Speed
-----

The seconds in the tables are the mean time per track to run each algorithm on an Apple M3 Max, with a single thread per track (and 8 tracks in parallel).
They're approximate, since they depend on the machine and on its load, and they were measured on one of every 6 tracks of all the datasets but Harmonix.
They include reading the features from the ``cache_dir``, but not computing them.
The ones of ``cnn`` include loading the audio and analyzing it, since it doesn't use the features to find the boundaries, and are the ones of the average of the five networks (on SPAM).
Computing the features takes 10 to 25 seconds per track, depending on its duration (also with a single thread), much more than any of the algorithms.
To run several algorithms on the same tracks, use a ``cache_dir``, so that the features are only computed once (see :ref:`features`).

Which algorithm to use
----------------------

For boundaries, ``cnn`` is the most accurate in all the datasets, especially at 0.5 seconds, and even more precise with the barwise features in most of them.

Among the rest, with the ``pcp`` features, ``sf`` is the most accurate at 3 seconds on all the datasets but SPAM, where ``olda`` is, and Harmonix, where both are about the same.
``olda`` is also the most accurate at 0.5 seconds, except on Isophonics and Harmonix, where ``cbm`` is.
With the barwise features, ``sf`` and ``foote`` are more precise at 0.5 seconds, and about as accurate or better at 3 seconds.
``foote`` is about 20 times faster than both, and close to them on SALAMI.

For labels, ``fmc2d`` is the most accurate on all the datasets but SPAM (where ``vmo`` is), and also the fastest.

To analyze a large collection, most of the time goes to the features: about 15 seconds per track with a single thread, or about 3 hours for 10,000 tracks on 14 cores.
Running ``foote`` and ``fmc2d`` on them adds less than half a second per track.

Running the benchmark
---------------------

The tables above were computed with `examples/benchmark.py <https://github.com/urinieto/msaf/blob/main/examples/benchmark.py>`_, and the figures with ``docs/plot_benchmark.py``.
To compute them again, or on your own datasets::

    python examples/benchmark.py ~/datasets/BeatlesTUT ~/datasets/SPAM \
        ~/datasets/Isophonics ~/datasets/SALAMI ~/datasets/Harmonix \
        --out results.csv --format rst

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
