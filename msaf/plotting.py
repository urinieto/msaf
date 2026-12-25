"""This script contains methods to plot multiple aspects of the results of
MSAF."""

import logging
import os

import jams
import mir_eval
import numpy as np

from msaf import io, utils

translate_ids = {
    "cbm": "CBM",
    "cc": "CC",
    "cnmf": "C-NMF",
    "cnn": "CNN",
    "fmc2d": "2D-FMC",
    "foote": "Ckboard",
    "levy": "CC",
    "olda": "OLDA",
    "scluster": "SCluster",
    "sf": "SF",
    "siplca": "SI-PLCA",
    "vmo": "VMO",
}


def _get_algo_names(algo_ids, est_file, id_type):
    """Names of the algorithms to plot, preceded by the one of the references.

    If `algo_ids` is `None`, they're the ones of the estimations in `est_file`,
    in the same order. `id_type` is either "boundaries_id" or "labels_id".
    """
    if algo_ids is None:
        jam = jams.load(est_file, validate=False)
        algo_ids = [ann.sandbox[id_type] for ann in jam.annotations]
    # The algorithms of the users don't have a shorter name
    return ["GT"] + [translate_ids.get(algo_id, algo_id) for algo_id in algo_ids]


def _plot_formatting(title, est_file, algo_ids, last_bound, N, output_file):
    """Formats the plot with the correct axis labels, title, ticks, and so
    on."""
    import matplotlib.pyplot as plt

    if title is None:
        title = os.path.basename(est_file).split(".")[0]
    plt.title(title)
    plt.yticks(np.arange(0, 1, 1 / float(N)) + 1 / (float(N) * 2))
    plt.gcf().subplots_adjust(bottom=0.22)
    plt.gca().set_yticklabels(algo_ids)
    plt.xlabel("Time (seconds)")
    plt.xlim((0, last_bound))
    plt.tight_layout()
    if output_file is not None:
        plt.savefig(output_file)
    plt.show()


def plot_boundaries(
    all_boundaries, est_file, algo_ids=None, title=None, output_file=None
):
    """Plots all the boundaries.

    Parameters
    ----------
    all_boundaries: list
        A list of np.arrays containing the times of the boundaries, one array
        for each algorithm, preceded by the references.
    est_file: str
        Path to the estimated file (JAMS file)
    algo_ids : list
        List of algorithm ids to to read boundaries from.
        If None, all algorithm ids are read.
    title : str
        Title of the plot. If None, the name of the file is printed instead.
    """
    import matplotlib.pyplot as plt

    N = len(all_boundaries)  # Number of lists of boundaries
    algo_ids = _get_algo_names(algo_ids, est_file, "boundaries_id")

    figsize = (6, 4)
    plt.figure(1, figsize=figsize, dpi=120, facecolor="w", edgecolor="k")
    for i, boundaries in enumerate(all_boundaries):
        color = "b"
        if i == 0:
            color = "g"
        for b in boundaries:
            plt.axvline(b, i / float(N), (i + 1) / float(N), color=color)
        plt.axhline(i / float(N), color="k", linewidth=1)

    # Format plot
    _plot_formatting(title, est_file, algo_ids, all_boundaries[0][-1], N, output_file)


def plot_labels(
    all_labels, gt_times, est_file, algo_ids=None, title=None, output_file=None
):
    """Plots all the labels.

    Parameters
    ----------
    all_labels: list
        A list of np.arrays containing the labels of the boundaries, one array
        for each algorithm, preceded by the references.
    gt_times: np.array
        Array with the ground truth boundaries.
    est_file: str
        Path to the estimated file (JAMS file)
    algo_ids : list
        List of algorithm ids to to read boundaries from.
        If None, all algorithm ids are read.
    title : str
        Title of the plot. If None, the name of the file is printed instead.
    """
    import matplotlib.pyplot as plt

    N = len(all_labels)  # Number of lists of labels
    algo_ids = _get_algo_names(algo_ids, est_file, "labels_id")

    # Index the labels to normalize them
    all_labels = [mir_eval.util.index_labels(labels)[0] for labels in all_labels]

    # Get color map
    cm = plt.get_cmap("gist_rainbow")
    max_label = max(1, max(max(labels) for labels in all_labels))

    # To intervals
    gt_inters = utils.times_to_intervals(gt_times)

    # Plot labels
    figsize = (6, 4)
    plt.figure(1, figsize=figsize, dpi=120, facecolor="w", edgecolor="k")
    for i, labels in enumerate(all_labels):
        for label, inter in zip(labels, gt_inters):
            plt.axvspan(
                inter[0],
                inter[1],
                ymin=i / float(N),
                ymax=(i + 1) / float(N),
                alpha=0.6,
                color=cm(label / float(max_label)),
            )
        plt.axhline(i / float(N), color="k", linewidth=1)

    # Draw the boundary lines
    for bound in gt_times:
        plt.axvline(bound, color="g")

    # Format plot
    _plot_formatting(title, est_file, algo_ids, gt_times[-1], N, output_file)


def plot_one_track(
    file_struct,
    est_times,
    est_labels,
    boundaries_id,
    labels_id,
    title=None,
    annotator_id=0,
):
    """Plots the results of one track, with ground truth if it exists."""
    import matplotlib.pyplot as plt

    # Set up the boundaries id
    bid_lid = boundaries_id
    if labels_id is not None:
        bid_lid += " + " + labels_id
    try:
        # Read file
        jam = io.load_references(file_struct.ref_file)
        ann = jam.search(namespace="segment_.*")[annotator_id]
        ref_inters, ref_labels = ann.to_interval_values()

        # To times
        ref_times = utils.intervals_to_times(ref_inters)
        all_boundaries = [ref_times, est_times]
        all_labels = [ref_labels, est_labels]
        algo_ids = ["GT", bid_lid]
    except:
        logging.warning(
            "No references found in %s. Not plotting groundtruth" % file_struct.ref_file
        )
        all_boundaries = [est_times]
        all_labels = [est_labels]
        algo_ids = [bid_lid]

    N = len(all_boundaries)

    # Index the labels to normalize them
    all_labels = [mir_eval.util.index_labels(labels)[0] for labels in all_labels]

    # Get color map
    cm = plt.get_cmap("gist_rainbow")
    max_label = max(1, max(max(labels) for labels in all_labels))

    figsize = (8, 4)
    plt.figure(1, figsize=figsize, dpi=120, facecolor="w", edgecolor="k")
    for i, boundaries in enumerate(all_boundaries):
        color = "b"
        if i == 0:
            color = "g"
        for b in boundaries:
            plt.axvline(b, i / float(N), (i + 1) / float(N), color=color)
        if labels_id is not None:
            labels = all_labels[i]
            inters = utils.times_to_intervals(boundaries)
            for label, inter in zip(labels, inters):
                plt.axvspan(
                    inter[0],
                    inter[1],
                    ymin=i / float(N),
                    ymax=(i + 1) / float(N),
                    alpha=0.6,
                    color=cm(label / float(max_label)),
                )
        plt.axhline(i / float(N), color="k", linewidth=1)

    # Format plot
    _plot_formatting(
        title,
        os.path.basename(file_struct.audio_file),
        algo_ids,
        all_boundaries[0][-1],
        N,
        None,
    )
