#!/usr/bin/env python
"""Benchmarks the accuracy and speed of the MSAF algorithms.

This script runs the algorithms on one or more MSAF datasets with their default
parameters, evaluates them, measures how long they take per track, and prints
the tables in the README and the documentation (see the Benchmark section).

Example:

    python benchmark.py ~/datasets/BeatlesTUT ~/datasets/SALAMI --out results.csv

By default, each algorithm uses its default type of features: barwise for cbm,
and beat-synchronous for the rest. Use ``--barwise`` or ``--no-barwise`` to use
the same one for all of them (olda doesn't support the barwise ones). The
barwise features need Beat This! (``pip install "msaf[downbeats]"``).

Use ``--from-csv results.csv`` to print the tables of a previous run again, and
``--format rst`` to print them for the documentation.

The time per track only includes the algorithms: the features of the datasets
are computed once, and saved in the ``features`` folder of each dataset. Use
``--feature-tracks`` to also measure the time to compute the features.

Each track runs in a single thread, so the times don't depend on the number of
cores. cnmf, cc and siplca aren't deterministic, but each track uses the same
random seed, so the results of a run can be reproduced.

cnn was trained with songs of these datasets, so each track is evaluated with
the network that wasn't trained with it (see ``cnn_folds.json``). If none of
them was, as in SPAM, or in your own datasets, it's the average of the five
networks, which is the default of the algorithm.
"""
import os

# One thread per track, so that the times don't depend on the number of cores
for _var in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ.setdefault(_var, "1")

import argparse
import json
import time

import numpy as np
import pandas as pd

import msaf
from msaf import input_output as io
from msaf.base import Features

ALGORITHMS = [
    "sf",
    "foote",
    "olda",
    "scluster",
    "cnmf",
    "cc",
    "siplca",
    "vmo",
    "cbm",
    "cnn",
    "gt:fmc2d",
    "gt:scluster",
    "gt:cnmf",
    "gt:cc",
    "gt:siplca",
    "gt:vmo",
]
# Network of cnn that wasn't trained with each track of the datasets
CNN_FOLDS_FILE = os.path.join(os.path.dirname(__file__), "cnn_folds.json")
METRICS = {
    "boundaries": {"HitRate_3F": "F@3", "HitRate_0.5F": "F@0.5"},
    "labels": {"Sf": "Sf", "PWF": "PWF"},
}


def parse_algorithm(algorithm):
    """Splits an algorithm ("bounds" or "bounds:labels") into its two ids."""
    bounds, _, labels = algorithm.partition(":")
    return bounds, labels or None


def get_task(algorithm):
    """Boundaries, or labels with the annotated boundaries ("gt:labels")."""
    bounds, _ = parse_algorithm(algorithm)
    return "labels" if bounds == "gt" else "boundaries"


def get_cnn_model(file_struct, folds):
    """Network of cnn that wasn't trained with a track. `None`, which is the
    average of the five ones, if none of them was."""
    dataset_dir = os.path.dirname(os.path.dirname(file_struct.audio_file))
    dataset = os.path.basename(os.path.abspath(dataset_dir))
    track_id = os.path.splitext(os.path.basename(file_struct.audio_file))[0]
    return folds.get(dataset, {}).get(track_id)


def process_track(file_struct, bounds, labels, config, folds, seed=123):
    """Runs the algorithms on a track, and returns the results of its
    evaluation, with how long they took."""
    config = dict(config)
    if bounds == "cnn":
        config["cnn_model"] = get_cnn_model(file_struct, folds)
    np.random.seed(seed)
    start = time.perf_counter()
    msaf.run.process_track(file_struct, bounds, labels, config)
    seconds = time.perf_counter() - start
    config.pop("features", None)
    results = msaf.eval.process_track(file_struct, bounds, labels, config)
    return {**results, "time": seconds}


def run_algorithm(dataset_dir, algorithm, feature, n_jobs, barwise=None):
    """Runs, times, and evaluates an algorithm on a dataset."""
    bounds, labels = parse_algorithm(algorithm)
    config = io.get_configuration(
        feature, False, False, bounds, labels, barwise=barwise
    )
    config["features"] = None
    config["hier"] = False
    cache_dir = os.path.join(dataset_dir, "features")
    file_structs = io.get_dataset_files(dataset_dir, cache_dir)
    with open(CNN_FOLDS_FILE, encoding="utf-8") as f:
        folds = json.load(f)
    results = msaf.utils.parallel_map(
        process_track, file_structs, bounds, labels, config, folds, n_jobs=n_jobs
    )
    results = pd.DataFrame(results)
    results["track_id"] = results["track_id"].astype(str)
    return results.assign(
        dataset=os.path.basename(os.path.normpath(dataset_dir)), algorithm=algorithm
    )


def time_features(dataset_dir, feature, n_tracks):
    """Seconds per track to compute the features (with the beats) of a dataset."""
    times = []
    # Without a cache directory (""), the features are always computed
    for file_struct in io.get_dataset_files(dataset_dir, "")[:n_tracks]:
        start = time.perf_counter()
        # The features are computed the first time they're accessed
        Features.select_features(feature, file_struct, False, False).features
        times.append(time.perf_counter() - start)
        file_struct.clear_memory()
    return np.mean(times)


def format_table(rows, header, fmt):
    """Formats a table in Markdown or reStructuredText."""
    rows = [header] + rows
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    cells = [[cell.ljust(width) for cell, width in zip(row, widths)] for row in rows]
    if fmt == "rst":
        rule = " ".join("=" * width for width in widths)
        lines = [" ".join(row).rstrip() for row in cells]
        return "\n".join([rule, lines[0], rule] + lines[1:] + [rule])
    rule = "|" + "|".join("-" * (width + 2) for width in widths) + "|"
    lines = ["| " + " | ".join(row) + " |" for row in cells]
    return "\n".join([lines[0], rule] + lines[1:])


def print_tables(results, fmt="md"):
    """Prints a table per task and metric, with a column per dataset.

    The table of the first metric of each task also has the mean seconds per
    track, over all the tracks.
    """
    datasets = list(results["dataset"].unique())
    tracks = results.groupby("dataset", sort=False)["track_id"].nunique()
    print("Tracks: " + ", ".join(f"{d} {tracks[d]}" for d in datasets))
    for task, metrics in METRICS.items():
        task_results = results[results["algorithm"].map(get_task) == task]
        if task_results.empty:
            continue
        means = task_results.groupby(["algorithm", "dataset"]).mean(numeric_only=True)
        times = task_results.groupby("algorithm")["time"].mean()
        algorithms = list(task_results["algorithm"].unique())
        for i, (metric, name) in enumerate(metrics.items()):
            rows = []
            for algorithm in algorithms:
                row = [parse_algorithm(algorithm)[1] if task == "labels" else algorithm]
                row += [
                    f"{means.loc[(algorithm, d), metric]:.3f}"
                    if (algorithm, d) in means.index
                    else ""
                    for d in datasets
                ]
                if i == 0:
                    row.append(f"{times[algorithm]:.2f}")
                rows.append(row)
            header = ["Algorithm"] + datasets + (["Seconds"] if i == 0 else [])
            print(f"\n{task.capitalize()}, {name}:\n")
            print(format_table(rows, header, fmt))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("datasets", nargs="*", help="MSAF dataset folders")
    parser.add_argument(
        "-a",
        "--algorithms",
        nargs="+",
        default=ALGORITHMS,
        help="Algorithms to run, as boundaries or gt:labels (e.g., sf, gt:fmc2d)",
    )
    parser.add_argument("-f", "--feature", default="pcp", help="Feature to use")
    parser.add_argument(
        "--barwise",
        action=argparse.BooleanOptionalAction,
        help="Use the barwise features, or the beat-synchronous ones "
        "(default: the default ones of each algorithm)",
    )
    parser.add_argument("-j", "--n-jobs", type=int, default=4, help="Parallel jobs")
    parser.add_argument("-o", "--out", help="CSV file to save the per-track results")
    parser.add_argument(
        "--from-csv", help="Print the tables of a previous run (from --out)"
    )
    parser.add_argument(
        "--format", choices=["md", "rst"], default="md", help="Format of the tables"
    )
    parser.add_argument(
        "--feature-tracks",
        type=int,
        default=0,
        help="Also time the features on this number of tracks of each dataset",
    )
    args = parser.parse_args()

    if args.from_csv:
        results = pd.read_csv(args.from_csv, dtype={"track_id": str})
        results = results[results["algorithm"].isin(args.algorithms)]
    else:
        if not args.datasets:
            parser.error("give the dataset folders, or --from-csv")
        all_results = []
        for dataset_dir in args.datasets:
            for algorithm in args.algorithms:
                start = time.time()
                all_results.append(
                    run_algorithm(
                        dataset_dir,
                        algorithm,
                        args.feature,
                        args.n_jobs,
                        barwise=args.barwise,
                    )
                )
                print(f"{dataset_dir}, {algorithm}: {time.time() - start:.0f} s")
                if args.out:
                    pd.concat(all_results).to_csv(args.out, index=False)
        results = pd.concat(all_results)
    print_tables(results, args.format)

    for dataset_dir in args.datasets if args.feature_tracks else []:
        seconds = time_features(dataset_dir, args.feature, args.feature_tracks)
        print(f"\nFeatures of {dataset_dir}: {seconds:.2f} s per track")


if __name__ == "__main__":
    main()
