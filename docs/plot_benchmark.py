"""Plots the main results of the benchmark, from the tables in benchmark.rst.

Run it after updating them, to update the figures in the README and the docs::

    python docs/plot_benchmark.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DOCS_DIR = Path(__file__).parent
DATASETS = ["BeatlesTUT", "SPAM", "Isophonics", "SALAMI", "Harmonix"]
COLORS = ["#257de0", "#f47230"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def read_table(title):
    """Reads the first table after a line of benchmark.rst."""
    lines = (DOCS_DIR / "benchmark.rst").read_text(encoding="utf-8").splitlines()
    start = lines.index(title)
    rules = [i for i in range(start, len(lines)) if lines[i].startswith("===")][:3]
    rows = [line.split() for line in lines[rules[1] + 1 : rules[2]]]
    return {row[0]: [float(value) for value in row[1:]] for row in rows}


def plot(titles, metrics, xlim, out_file):
    """Plots two metrics of each algorithm: a panel for each dataset, and
    another one with the time."""
    first, second = (read_table(title) for title in titles)
    algorithms = sorted(first, key=lambda a: np.mean(first[a][:-1]))
    y = np.arange(len(algorithms))
    fig, axes = plt.subplots(
        1,
        len(DATASETS) + 1,
        sharey=True,
        figsize=(13, 1.35 + 0.33 * len(algorithms)),
        gridspec_kw={"width_ratios": [1] * len(DATASETS) + [0.62]},
        layout="constrained",
    )
    for i, (ax, dataset) in enumerate(zip(axes, DATASETS)):
        values = [[table[a][i] for a in algorithms] for table in (first, second)]
        ax.hlines(y, values[1], values[0], color="#c9c9c9", lw=2, zorder=1)
        for x, color, metric in zip(values, COLORS, metrics):
            ax.scatter(x, y, s=48, color=color, label=metric, zorder=2)
        for row, (x1, x2) in enumerate(zip(*values)):
            right, left = max(x1, x2), min(x1, x2)
            for x, shift, align in ((right, 6, "left"), (left, -6, "right")):
                ax.annotate(
                    f"{x + 1e-9:.2f}".lstrip("0"),  # Rounds .615 to .62
                    (x, row),
                    (shift, 0),
                    textcoords="offset points",
                    ha=align,
                    va="center",
                    fontsize=8,
                    color=TEXT,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
                    zorder=1.5,
                )
        ax.set(xlim=xlim, title=dataset)
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.2))
        ax.grid(axis="x", color=GRID, lw=0.8)
    seconds = [first[a][-1] for a in algorithms]
    axes[-1].barh(y, seconds, height=0.5, color="#9c9c9c")
    for row, x in enumerate(seconds):
        axes[-1].annotate(
            f"{x:.2f}",
            (x, row),
            (4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    axes[-1].set(title="Seconds per track", xlim=(0, max(seconds) * 1.35), xticks=[])
    axes[0].set_yticks(y, algorithms, fontsize=10)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=MUTED, labelsize=8)
        ax.title.set(fontsize=10, color=TEXT)
    axes[0].tick_params(axis="y", labelsize=10, labelcolor=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper left",
        ncols=2,
        frameon=False,
        fontsize=10,
        labelcolor=TEXT,
    )
    fig.savefig(out_file, dpi=160, facecolor="white", metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    (DOCS_DIR / "images").mkdir(exist_ok=True)
    plot(
        ["F@3, and seconds per track:", "F@0.5:"],
        ["F-measure at 3 seconds", "F-measure at 0.5 seconds"],
        (0.08, 0.86),
        DOCS_DIR / "images" / "benchmark_boundaries.png",
    )
    plot(
        ["Sf, and seconds per track:", "PWF:"],
        ["Normalized conditional entropy (Sf)", "Pairwise clustering (PWF)"],
        (0.46, 1.0),
        DOCS_DIR / "images" / "benchmark_labels.png",
    )
