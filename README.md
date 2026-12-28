# Music Structure Analysis Framework #

A Python framework to analyze music structure.

[![PyPI version](https://img.shields.io/pypi/v/msaf)](https://pypi.org/project/msaf/)
[![GitHub license](https://img.shields.io/badge/license-MIT-blue.svg)](https://raw.githubusercontent.com/urinieto/msaf/main/LICENSE.md)
[![Build Status](https://github.com/urinieto/msaf/actions/workflows/test.yaml/badge.svg)](https://github.com/urinieto/msaf/actions/workflows/test.yaml)
[![Coverage Status](https://coveralls.io/repos/github/urinieto/msaf/badge.svg?branch=main)](https://coveralls.io/github/urinieto/msaf?branch=main)
[![Documentation Status](https://readthedocs.org/projects/msaf/badge/?version=latest)](https://msaf.readthedocs.io/en/latest/?badge=latest)

## Documentation ##

See https://msaf.readthedocs.io for a complete reference manual and introductory tutorials.

## Installation ##

    pip install msaf

(Note: you may need to create and activate a Python virtual environment with `python -m venv .venv` and `source .venv/bin/activate` first, depending on your system configuration).

To install the latest version from the source code, type `pip install .` from the root folder of this repository instead.

## Quick Usage ##

Find the segments of a song, and which ones are similar:

```python
import msaf

boundaries, labels = msaf.process("my_song.mp3", labels_id="fmc2d")

for start, end, label in zip(boundaries[:-1], boundaries[1:], labels):
    print(f"{start:6.2f} - {end:6.2f}  {label}")
```

The first time, it downloads the weights of its neural networks (about 30 MB). This prints the start and the end of each segment, in seconds, and its label. Similar segments have the same one:

```
...
 30.14 -  40.22  3
 40.22 -  53.64  1
 53.64 -  65.85  4
 65.85 -  83.13  0
 83.13 -  96.60  1
 96.60 - 106.67  3
...
```

To listen to the result, add `sonify_bounds=True`: it writes the song with a click on each boundary to `out_bounds.wav`.

To listen to a song, see its structure, and compare algorithms in your browser:

```bash
msaf ui song.mp3
```

You can also [try it online](https://msaf-778830887104.us-central1.run.app), without installing anything:

[![Choosing a song, listening to its sections, and comparing two algorithms](https://raw.githubusercontent.com/urinieto/msaf/main/docs/images/demo.gif)](https://msaf-778830887104.us-central1.run.app)

The [tutorial](https://msaf.readthedocs.io/en/latest/tutorial.html) explains how to use other [algorithms](https://msaf.readthedocs.io/en/latest/algorithms.html) and [features](https://msaf.readthedocs.io/en/latest/features.html), process whole datasets, and evaluate the results.

## Benchmark ##

These are the results of the algorithms with their default parameters and the `pcp` features, on four of the [MSAF datasets](https://github.com/urinieto/msaf-data). The seconds are the mean time per track to run each algorithm with a single thread, without computing the features (10 to 25 seconds per track, or only once per track with the `cache_dir` option). See the [documentation](https://msaf.readthedocs.io/en/latest/benchmark.html) for more metrics, details, and how to run the benchmark.

Boundaries (F-measure of the hit rate at 3 seconds):

| Algorithm | BeatlesTUT | SPAM  | Isophonics | SALAMI | Seconds |
|-----------|------------|-------|------------|--------|---------|
| sf        | 0.688      | 0.472 | 0.653      | 0.547  | 1.16    |
| foote     | 0.576      | 0.452 | 0.575      | 0.532  | 0.05    |
| olda      | 0.615      | 0.485 | 0.613      | 0.538  | 0.93    |
| scluster  | 0.599      | 0.468 | 0.578      | 0.509  | 0.47    |
| cnmf      | 0.538      | 0.427 | 0.539      | 0.470  | 1.79    |
| cc        | 0.593      | 0.466 | 0.587      | 0.525  | 0.14    |
| siplca    | 0.558      | 0.444 | 0.551      | 0.482  | 0.46    |
| vmo       | 0.430      | 0.386 | 0.445      | 0.404  | 0.38    |
| cbm*      | 0.572      | 0.467 | 0.578      | 0.498  | 0.07    |
| cnn**     | 0.722      | 0.584 | 0.718      | 0.638  | 0.99    |

\* `cbm` uses a row of features for each bar by default, instead of each beat. The documentation has the results of the other algorithms [with bars](https://msaf.readthedocs.io/en/latest/benchmark.html#barwise-features), which are more precise in most of the cases. Some algorithms, like `foote` and `cbm`, are more accurate [with the `structembs` embeddings](https://msaf.readthedocs.io/en/latest/benchmark.html#embeddings).

\*\* `cnn` is a neural network, trained with songs of all these datasets but SPAM. Each track is evaluated with a network that wasn't trained with it.

Labels of the annotated boundaries (F-measure of the normalized conditional entropy scores):

| Algorithm | BeatlesTUT | SPAM  | Isophonics | SALAMI | Seconds |
|-----------|------------|-------|------------|--------|---------|
| fmc2d     | 0.871      | 0.811 | 0.881      | 0.777  | 0.07    |
| scluster  | 0.764      | 0.739 | 0.752      | 0.710  | 0.48    |
| cnmf      | 0.796      | 0.725 | 0.779      | 0.719  | 0.90    |
| cc        | 0.841      | 0.763 | 0.829      | 0.747  | 0.15    |
| siplca    | 0.828      | 0.769 | 0.816      | 0.732  | 0.46    |
| vmo       | 0.798      | 0.861 | 0.841      | 0.772  | 0.38    |

## Demonstration Notebook ##

You can follow a thorough example on this titanic [Jupyter Notebook](https://github.com/urinieto/msaf/blob/main/examples/Run%20MSAF.ipynb).

## Citing MSAF ##

Nieto, O., Bello, J. P., Systematic Exploration Of Computational Music Structure Research. Proc. of the 17th International Society for Music Information Retrieval Conference (ISMIR). New York City, NY, USA, 2016 ([PDF](https://ccrma.stanford.edu/~urinieto/MARL/publications/ISMIR2016-NietoBello.pdf)).

## Credits ##

Created by [Oriol Nieto](https://urinieto.com).
