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

How well the algorithms find the boundaries of the segments, on four datasets:

![Results of the boundary algorithms: cnn is the most accurate in the four datasets, followed by sf at 3 seconds in most of them, and by olda or cbm at 0.5 seconds](https://raw.githubusercontent.com/urinieto/msaf/main/docs/images/benchmark_boundaries.png)

The [documentation](https://msaf.readthedocs.io/en/latest/benchmark.html) has the details, the results of the [labels](https://msaf.readthedocs.io/en/latest/benchmark.html#labels), and a [comparison with other systems](https://msaf.readthedocs.io/en/latest/benchmark.html#benchmark-comparison), like SCALE and Gemini.

## Demonstration Notebook ##

You can follow a thorough example on this titanic [Jupyter Notebook](https://github.com/urinieto/msaf/blob/main/examples/Run%20MSAF.ipynb).

## Citing MSAF ##

Nieto, O., Bello, J. P., Systematic Exploration Of Computational Music Structure Research. Proc. of the 17th International Society for Music Information Retrieval Conference (ISMIR). New York City, NY, USA, 2016 ([PDF](https://ccrma.stanford.edu/~urinieto/MARL/publications/ISMIR2016-NietoBello.pdf)).

## Credits ##

Created by [Oriol Nieto](https://urinieto.com).
