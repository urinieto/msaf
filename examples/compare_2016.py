#!/usr/bin/env python
"""Compares the results of MSAF with the ones of the ISMIR 2016 paper.

The per-track results of the paper (Nieto and Bello, "Systematic Exploration of
Computational Music Structure Research", ISMIR 2016) are in msaf-experiments:

    git clone https://github.com/urinieto/msaf-experiments.git

This script runs the algorithms on one or more MSAF datasets, evaluates them,
and compares them with the 2016 results on the tracks that both have. The
name of each dataset folder must be the one used in msaf-experiments
(BeatlesTUT, Cerulean, Epiphyte, Isophonics, SALAMI, Sargon or SPAM).

Example:

    python compare_2016.py ~/datasets/BeatlesTUT ~/datasets/SALAMI \\
        --experiments msaf-experiments --out results.csv

Use ``--from-csv results.csv`` to compare a previous run again without running
the algorithms.

The features are only computed once: they're saved in the ``features`` folder of
each dataset.

Some differences are expected: the 2016 experiments used the ``hpcp`` feature,
which isn't in MSAF anymore, scluster has been a different implementation since
2017, and cc and siplca have been reimplemented since. cc, siplca and cnmf
aren't deterministic either, so they vary by about +-.015 between runs.
The lower results of sf come from the beats and the chroma features of 2015: see
"Differences with the 2016 paper" in the benchmark page of the documentation.
"""
import argparse
import glob
import os
import tempfile
import time

import pandas as pd

import msaf

ALGORITHMS = [
    "sf",
    "foote",
    "olda",
    "scluster",
    "cnmf",
    "cc",
    "siplca",
    "gt:fmc2d",
    "gt:scluster",
    "gt:cc",
    "gt:siplca",
    "gt:cnmf",
]
BOUNDARY_METRICS = {"HitRate_3F": "F@3", "HitRate_0.5F": "F@0.5"}
LABEL_METRICS = {"Sf": "Sf", "PWF": "PWF"}


def parse_algorithm(algorithm):
    """Splits an algorithm ("bounds" or "bounds:labels") into its two ids."""
    bounds, _, labels = algorithm.partition(":")
    return bounds, labels or None


def get_metrics(algorithm):
    """Metrics to compare: boundaries, or labels with annotated boundaries."""
    bounds, _ = parse_algorithm(algorithm)
    return LABEL_METRICS if bounds == "gt" else BOUNDARY_METRICS


def read_2016_results(experiments, dataset, algorithm):
    """Reads the per-track 2016 results of an algorithm on a dataset.

    Returns None if msaf-experiments doesn't have them.
    """
    bounds, labels = parse_algorithm(algorithm)
    results_dir = os.path.join(experiments, "data", "results_datasets")
    if not os.path.isdir(results_dir):
        raise OSError(f"Can't find {results_dir}. Is {experiments} msaf-experiments?")
    pattern = f"results_{dataset}_boundsE{bounds}_labelsE{labels}_*.csv"
    files = glob.glob(os.path.join(glob.escape(results_dir), pattern))
    if not files:
        return None
    results = pd.read_csv(files[0], dtype={"track_id": str})
    # A few 2016 results don't have a track id, so they can't be compared
    results = results.dropna(subset=["track_id"])
    return results.set_index("track_id")


def match_track_ids(old_ids, new_ids, dataset):
    """Track ids of the 2016 results, renamed to match the current ones.

    The 2016 track ids of SPAM start with "SPAM_", unlike its file names.
    """
    prefix = f"{dataset}_"
    new_ids = set(new_ids)
    return [
        t[len(prefix) :]
        if t not in new_ids and t.startswith(prefix) and t[len(prefix) :] in new_ids
        else t
        for t in old_ids
    ]


def run_algorithm(dataset_dir, algorithm, feature, n_jobs):
    """Runs and evaluates an algorithm on a dataset, with its default config."""
    bounds, labels = parse_algorithm(algorithm)
    msaf.run.process(
        dataset_dir,
        boundaries_id=bounds,
        labels_id=labels,
        feature=feature,
        n_jobs=n_jobs,
        cache_dir=os.path.join(dataset_dir, "features"),
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        # msaf.eval.process reads the results from out_file if it exists
        results = msaf.eval.process(
            dataset_dir,
            boundaries_id=bounds,
            labels_id=labels,
            feature=feature,
            n_jobs=n_jobs,
            out_file=os.path.join(tmp_dir, "results.csv"),
        )
    results["track_id"] = results["track_id"].astype(str)
    return results.assign(
        dataset=os.path.basename(os.path.normpath(dataset_dir)), algorithm=algorithm
    )


def compare(results, experiments):
    """Compares per-track results with the 2016 ones, on the common tracks.

    Returns a DataFrame with a row per dataset, algorithm and metric.
    """
    rows = []
    for (dataset, algorithm), new in results.groupby(
        ["dataset", "algorithm"], sort=False
    ):
        old = read_2016_results(experiments, dataset, algorithm)
        if old is None:
            print(f"No 2016 results of {algorithm} on {dataset}")
            continue
        new = new.set_index("track_id")
        old.index = match_track_ids(old.index, new.index, dataset)
        tracks = sorted(set(old.index) & set(new.index))
        if not tracks:
            print(f"No tracks in common with the 2016 results of {dataset}")
            continue
        for metric, name in get_metrics(algorithm).items():
            diffs = new.loc[tracks, metric] - old.loc[tracks, metric]
            rows.append(
                {
                    "dataset": dataset,
                    "algorithm": algorithm,
                    "metric": name,
                    "tracks": len(tracks),
                    "tracks_2016": len(old),
                    "old": old.loc[tracks, metric].mean(),
                    "now": new.loc[tracks, metric].mean(),
                    "diff": diffs.mean(),
                    "worst_tracks": diffs.sort_values().index.tolist(),
                    "worst_diffs": diffs.sort_values().tolist(),
                }
            )
    return pd.DataFrame(rows)


def print_comparison(comparison, n_tracks=0):
    """Prints a table per metric: 2016 → now (difference)."""
    if comparison.empty:
        print("Nothing to compare")
        return
    datasets = comparison["dataset"].unique()
    print("\nTracks compared:")
    for dataset, group in comparison.groupby("dataset", sort=False):
        print(f"  {dataset}: {group['tracks'].max()} of {group['tracks_2016'].max()}")
    comparison = comparison.assign(
        cell=[
            f"{old:.3f} → {now:.3f} ({diff:+.3f})"
            for old, now, diff in zip(
                comparison["old"], comparison["now"], comparison["diff"]
            )
        ]
    )
    for metric, group in comparison.groupby("metric", sort=False):
        table = group.pivot(index="algorithm", columns="dataset", values="cell")
        table = table.reindex(
            index=group["algorithm"].unique(),
            columns=[d for d in datasets if d in set(group["dataset"])],
        )
        mean_diff = group.groupby("algorithm")["diff"].mean()
        table["mean diff"] = mean_diff.map("{:+.3f}".format)
        print(f"\n{metric}, 2016 → now (difference):")
        print(table.fillna("").to_string())
    if n_tracks:
        print("\nTracks with the largest drop since 2016:")
        for row in comparison.itertuples():
            print(f"\n{row.dataset}, {row.algorithm}, {row.metric}:")
            for track, diff in list(zip(row.worst_tracks, row.worst_diffs))[:n_tracks]:
                print(f"  {diff:+.3f}  {track}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("datasets", nargs="*", help="MSAF dataset folders")
    parser.add_argument(
        "-e",
        "--experiments",
        required=True,
        help="Path to a clone of https://github.com/urinieto/msaf-experiments",
    )
    parser.add_argument(
        "-a",
        "--algorithms",
        nargs="+",
        default=ALGORITHMS,
        help="Algorithms to compare, as boundaries or boundaries:labels "
        "(e.g., sf, gt:fmc2d)",
    )
    parser.add_argument("-f", "--feature", default="pcp", help="Feature to use")
    parser.add_argument("-j", "--n-jobs", type=int, default=4, help="Parallel jobs")
    parser.add_argument("-o", "--out", help="CSV file to save the per-track results")
    parser.add_argument(
        "--from-csv",
        help="Compare the per-track results of a previous run (from --out) "
        "instead of running the algorithms",
    )
    parser.add_argument(
        "-t",
        "--tracks",
        type=int,
        default=0,
        help="Also list this number of tracks with the largest drop since 2016",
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
                    run_algorithm(dataset_dir, algorithm, args.feature, args.n_jobs)
                )
                print(f"{dataset_dir}, {algorithm}: {time.time() - start:.0f} s")
                if args.out:
                    pd.concat(all_results).to_csv(args.out, index=False)
        results = pd.concat(all_results)

    print_comparison(compare(results, args.experiments), args.tracks)


if __name__ == "__main__":
    main()
