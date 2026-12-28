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

The [tutorial](https://msaf.readthedocs.io/en/latest/tutorial.html) explains how to use other [algorithms](https://msaf.readthedocs.io/en/latest/algorithms.html) and [features](https://msaf.readthedocs.io/en/latest/features.html), process whole datasets, and evaluate the results.

## Benchmark ##

These are the results of the algorithms with their default parameters and the `pcp` features, on four of the [MSAF datasets](https://github.com/urinieto/msaf-data). The seconds are the mean time per track to run each algorithm with a single thread, without computing the features (10 to 25 seconds per track, or only once per track with the `cache_dir` option). See the [documentation](https://msaf.readthedocs.io/en/latest/benchmark.html) for the tables, more features, and how to run the benchmark.

Boundaries (F-measure of the hit rate):

![Results of the boundary algorithms: cnn is the most accurate in the four datasets, followed by sf at 3 seconds in most of them, and by olda or cbm at 0.5 seconds](https://raw.githubusercontent.com/urinieto/msaf/main/docs/images/benchmark_boundaries.png)

`cnn` is a neural network, trained with songs of all these datasets but SPAM. Each track is evaluated with a network that wasn't trained with it. `cbm` uses a row of features for each bar by default, instead of each beat. Some algorithms are more accurate [with bars](https://msaf.readthedocs.io/en/latest/benchmark.html#barwise-features) or [with the `structembs` embeddings](https://msaf.readthedocs.io/en/latest/benchmark.html#embeddings).

Labels of the annotated boundaries:

![Results of the label algorithms: fmc2d is the most accurate in all the datasets but SPAM, where vmo is](https://raw.githubusercontent.com/urinieto/msaf/main/docs/images/benchmark_labels.png)

### Comparison with Other Systems ###

The boundaries of `cnn` next to the ones of [SCALE](https://github.com/Multimodal-Music-Research-Lab/SCALE), a recent system with a large pretrained network, and Gemini 4, a general-purpose model that can listen to audio. They're on the 200 songs of the [Harmonix set](https://github.com/urinieto/harmonixset) in [SongFormBench](https://huggingface.co/datasets/ASLP-lab/SongFormBench):

| System          | F-measure at 3 s | F-measure at 0.5 s | Section names | Seconds per song |
|-----------------|------------------|--------------------|---------------|------------------|
| cnn (MSAF)*     | 0.745            | 0.557              | -             | 8                |
| SCALE*          | 0.822            | **0.731**          | 82%           | not published    |
| Gemini 4 Carbon | 0.846            | 0.483              | 83%           | 30               |
| Gemini 4 Neon   | **0.859**        | 0.554              | **84%**       | 41               |

\* Partially trained with Harmonix: SCALE with other songs of the set, and `cnn` with all of it, but each song is evaluated with a network that wasn't trained with it. Gemini may also have seen the annotations, since they're public.

The results of SCALE are the ones of [its paper](https://arxiv.org/abs/2610.26253). The section names are the percentage of the time with the right one (e.g., verse or chorus), which `cnn` doesn't predict. The seconds include everything from the audio file: `cnn` runs on a laptop (Apple M3 Max), and Gemini on Google's servers. See the [details](https://msaf.readthedocs.io/en/latest/benchmark.html#benchmark-comparison).

## Demonstration Notebook ##

You can follow a thorough example on this titanic [Jupyter Notebook](https://github.com/urinieto/msaf/blob/main/examples/Run%20MSAF.ipynb).

## Citing MSAF ##

Nieto, O., Bello, J. P., Systematic Exploration Of Computational Music Structure Research. Proc. of the 17th International Society for Music Information Retrieval Conference (ISMIR). New York City, NY, USA, 2016 ([PDF](https://ccrma.stanford.edu/~urinieto/MARL/publications/ISMIR2016-NietoBello.pdf)).

## Credits ##

Created by [Oriol Nieto](https://urinieto.com).
