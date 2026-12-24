# Music Structure Analysis Framework #

A Python framework to analyze music structure.

[![PyPI version](https://badge.fury.io/py/msaf.svg)](https://badge.fury.io/py/msaf)
[![GitHub license](https://img.shields.io/badge/license-MIT-blue.svg)](https://raw.githubusercontent.com/urinieto/msaf/master/LICENSE.md)
[![Build Status](https://github.com/urinieto/msaf/actions/workflows/test.yaml/badge.svg)](https://github.com/urinieto/msaf/actions/workflows/test.yaml)
[![Coverage Status](https://coveralls.io/repos/github/urinieto/msaf/badge.svg?branch=master)](https://coveralls.io/github/urinieto/msaf?branch=master)
[![Documentation Status](https://readthedocs.org/projects/msaf/badge/?version=latest)](https://msaf.readthedocs.io/en/latest/?badge=latest)

## Documentation ##

See https://msaf.readthedocs.io for a complete reference manual and introductory tutorials.

## Installation ##

From the root folder, type:

    pip install .

(Note: you may need to create and activate a Python virtual environment with `python -m venv .venv` and `source .venv/bin/activate` first, depending on your system configuration).

## Benchmark ##

These are the results of the algorithms with their default parameters and the `pcp` features, on four of the [MSAF datasets](https://github.com/urinieto/msaf-data). The seconds are the mean time per track to run each algorithm with a single thread, without computing the features (10 to 25 seconds per track, or only once per track with the `cache_dir` option). See the [documentation](https://msaf.readthedocs.io/en/latest/benchmark.html) for more metrics, details, and how to run the benchmark.

Boundaries (F-measure of the hit rate at 3 seconds):

| Algorithm | BeatlesTUT | SPAM  | Isophonics | SALAMI | Seconds |
|-----------|------------|-------|------------|--------|---------|
| sf        | 0.680      | 0.454 | 0.645      | 0.536  | 1.31    |
| foote     | 0.571      | 0.443 | 0.581      | 0.528  | 0.21    |
| olda      | 0.598      | 0.477 | 0.604      | 0.542  | 1.24    |
| scluster  | 0.608      | 0.469 | 0.586      | 0.497  | 0.80    |
| cnmf      | 0.544      | 0.425 | 0.535      | 0.463  | 1.64    |
| cc        | 0.594      | 0.466 | 0.593      | 0.516  | 0.32    |
| siplca    | 0.549      | 0.428 | 0.538      | 0.473  | 0.66    |
| vmo       | 0.437      | 0.371 | 0.452      | 0.401  | 0.58    |
| cbm*      | 0.581      | 0.477 | 0.586      | 0.501  | 0.07    |

\* `cbm` uses a row of features for each bar by default, instead of each beat. The documentation has the results of the other algorithms [with bars](https://msaf.readthedocs.io/en/latest/benchmark.html#barwise-features), which are more precise in most of the cases.

Labels of the annotated boundaries (F-measure of the normalized conditional entropy scores):

| Algorithm | BeatlesTUT | SPAM  | Isophonics | SALAMI | Seconds |
|-----------|------------|-------|------------|--------|---------|
| fmc2d     | 0.875      | 0.808 | 0.882      | 0.776  | 0.26    |
| scluster  | 0.782      | 0.741 | 0.765      | 0.709  | 0.82    |
| cnmf      | 0.801      | 0.714 | 0.788      | 0.716  | 0.90    |
| cc        | 0.847      | 0.761 | 0.826      | 0.744  | 0.33    |
| siplca    | 0.821      | 0.752 | 0.806      | 0.727  | 0.69    |
| vmo       | 0.794      | 0.853 | 0.836      | 0.771  | 0.60    |

## Demonstration Notebook ##

You can follow a thorough example on this titanic [Jupyter Notebook](https://github.com/urinieto/msaf/blob/main/examples/Run%20MSAF.ipynb).

## Citing MSAF ##

Nieto, O., Bello, J. P., Systematic Exploration Of Computational Music Structure Research. Proc. of the 17th International Society for Music Information Retrieval Conference (ISMIR). New York City, NY, USA, 2016 ([PDF](https://ccrma.stanford.edu/~urinieto/MARL/publications/ISMIR2016-NietoBello.pdf)).

## Credits ##

Created by [Oriol Nieto](https://urinieto.com).
