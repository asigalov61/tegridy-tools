from __future__ import annotations

import re
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import TwoSlopeNorm
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform


# ================================================================
# CONFIGURATION
# ================================================================

DEFAULT_FILE = "results.txt"

FIGURE_SIZE = (19, 13)
DPI = 120

IDENTITY_THRESHOLD = 85.0
DUPLICATE_THRESHOLD = 99.99

SHOW_ANNOTATIONS = True
ANNOTATION_SIZE = 8

SAVE_FIGURE = True
OUTPUT_FILE = "midi_similarity_analysis.png"


# ================================================================
# PARSER
# ================================================================

PATTERN = re.compile(
    r"\(\s*'([^']+)'\s*,\s*'([^']+)'\s*,\s*"
    r"AlignmentResult\(\s*"
    r"score=([-+\d.]+),\s*"
    r"identity=([-+\d.]+)%,\s*"
    r"matches=(\d+),\s*"
    r"mismatches=(\d+),\s*"
    r"gaps\(a/b\)=(\d+)/(\d+)",
    re.DOTALL,
)


def parse_results(path: str | Path):

    text = Path(path).read_text(encoding="utf-8")

    records = []

    for match in PATTERN.finditer(text):

        a, b = match.group(1), match.group(2)

        records.append({
            "A": a,
            "B": b,
            "score": float(match.group(3)),
            "identity": float(match.group(4)),
            "matches": int(match.group(5)),
            "mismatches": int(match.group(6)),
            "gap_a": int(match.group(7)),
            "gap_b": int(match.group(8)),
        })

    if not records:
        raise ValueError(
            "No AlignmentResult records found. "
            "Check the input file format."
        )

    return records


# ================================================================
# MATRIX CONSTRUCTION
# ================================================================

def build_matrices(records):

    names = sorted(
        {r["A"] for r in records} |
        {r["B"] for r in records}
    )

    n = len(names)

    indices = {name: i for i, name in enumerate(names)}

    metrics = [
        "identity",
        "score",
        "matches",
        "mismatches",
        "gap_a",
        "gap_b",
    ]

    matrices = {
        metric: np.full((n, n), np.nan)
        for metric in metrics
    }

    # Store all directional measurements.
    grouped = defaultdict(list)

    for r in records:

        i = indices[r["A"]]
        j = indices[r["B"]]

        for metric in metrics:
            grouped[(metric, i, j)].append(r[metric])

    # Symmetrize the results by averaging both directions.
    for metric in metrics:

        matrix = matrices[metric]

        for i in range(n):
            for j in range(n):

                values = (
                    grouped.get((metric, i, j), []) +
                    grouped.get((metric, j, i), [])
                )

                if values:
                    matrix[i, j] = np.mean(values)

        # Diagonal identity is always 100%.
        if metric == "identity":
            np.fill_diagonal(matrix, 100.0)

    return names, matrices


# ================================================================
# LABELS
# ================================================================

def short_name(name):

    name = name.replace("Hotel California", "HC")
    name = name.replace(" (unplugged)", "_unplugged")

    return name


# ================================================================
# PAIRWISE ANALYSIS
# ================================================================

def analyze_pairs(names, matrices):

    identity = matrices["identity"]
    score = matrices["score"]

    n = len(names)

    pairs = []

    for i in range(n):

        for j in range(i + 1, n):

            pairs.append({
                "MIDI A": names[i],
                "MIDI B": names[j],
                "Identity": identity[i, j],
                "Score": score[i, j],
            })

    df = pd.DataFrame(pairs)

    df = df.sort_values(
        "Identity",
        ascending=False
    ).reset_index(drop=True)

    print("\n" + "=" * 80)
    print("MIDI PAIRWISE SIMILARITY ANALYSIS")
    print("=" * 80)

    print(f"\nNumber of MIDI files: {n}")
    print(f"Unique pairwise comparisons: {len(df)}")

    print(f"\nMean identity:   {df['Identity'].mean():.2f}%")
    print(f"Median identity: {df['Identity'].median():.2f}%")
    print(f"Maximum:         {df['Identity'].max():.2f}%")
    print(f"Minimum:         {df['Identity'].min():.2f}%")

    print("\n" + "-" * 80)
    print("TOP 10 MOST SIMILAR PAIRS")
    print("-" * 80)

    print(df.head(10).to_string(index=False))

    print("\n" + "-" * 80)
    print("TOP 10 LEAST SIMILAR PAIRS")
    print("-" * 80)

    print(df.tail(10).to_string(index=False))

    # Duplicate detection.
    duplicates = df[
        df["Identity"] >= DUPLICATE_THRESHOLD
    ]

    print("\n" + "-" * 80)
    print("POTENTIAL DUPLICATES")
    print("-" * 80)

    if len(duplicates):

        print(
            duplicates[
                ["MIDI A", "MIDI B", "Identity"]
            ].to_string(index=False)
        )

    else:
        print("No duplicate pairs found.")

    # Highly similar variations.
    similar = df[
        (df["Identity"] >= IDENTITY_THRESHOLD) &
        (df["Identity"] < DUPLICATE_THRESHOLD)
    ]

    print("\n" + "-" * 80)
    print(f"HIGHLY SIMILAR VARIATIONS (>= {IDENTITY_THRESHOLD}%)")
    print("-" * 80)

    print(similar.to_string(index=False))

    df.to_csv("midi_pairwise_similarity.csv", index=False)

    return df


# ================================================================
# VISUALIZATION
# ================================================================

def visualize(names, matrices):

    identity = matrices["identity"]
    scores = matrices["score"]

    labels = [short_name(n) for n in names]

    # Distance based on identity.
    distance = 100.0 - identity

    np.fill_diagonal(distance, 0.0)

    condensed = squareform(
        distance,
        checks=False
    )

    hierarchy = linkage(
        condensed,
        method="average",
        optimal_ordering=True
    )

    # Obtain dendrogram order.
    tree = dendrogram(
        hierarchy,
        no_plot=True
    )

    order = tree["leaves"]

    ordered_identity = identity[np.ix_(order, order)]
    ordered_scores = scores[np.ix_(order, order)]

    ordered_labels = [labels[i] for i in order]

    # ------------------------------------------------------------
    # FIGURE
    # ------------------------------------------------------------

    fig = plt.figure(
        figsize=FIGURE_SIZE,
        layout="constrained"
    )

    fig.suptitle(
        "Hotel California MIDI Similarity Analysis",
        fontsize=19,
        fontweight="bold"
    )

    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.3, 1],
        height_ratios=[1, 1]
    )

    ax_identity = fig.add_subplot(gs[0, 0])
    ax_score = fig.add_subplot(gs[1, 0])
    ax_tree = fig.add_subplot(gs[:, 1])

    # ------------------------------------------------------------
    # IDENTITY HEATMAP
    # ------------------------------------------------------------

    im1 = ax_identity.imshow(
        ordered_identity,
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        aspect="auto"
    )

    ax_identity.set_title(
        "Pairwise Sequence Identity (%)",
        fontsize=13,
        fontweight="bold"
    )

    ax_identity.set_xticks(range(len(names)))
    ax_identity.set_yticks(range(len(names)))

    ax_identity.set_xticklabels(
        ordered_labels,
        rotation=45,
        ha="right",
        fontsize=8
    )

    ax_identity.set_yticklabels(
        ordered_labels,
        fontsize=8
    )

    ax_identity.set_xticks(
        np.arange(len(names)) - 0.5,
        minor=True
    )

    ax_identity.set_yticks(
        np.arange(len(names)) - 0.5,
        minor=True
    )

    ax_identity.grid(
        which="minor",
        color="white",
        linewidth=1
    )

    ax_identity.tick_params(
        which="minor",
        bottom=False,
        left=False
    )

    if SHOW_ANNOTATIONS:

        for i in range(len(names)):
            for j in range(len(names)):

                value = ordered_identity[i, j]

                ax_identity.text(
                    j, i,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=ANNOTATION_SIZE,
                    color="black"
                )

    fig.colorbar(
        im1,
        ax=ax_identity,
        fraction=0.046,
        pad=0.03,
        label="Identity (%)"
    )

    # ------------------------------------------------------------
    # SCORE HEATMAP
    # ------------------------------------------------------------

    finite = ordered_scores[np.isfinite(ordered_scores)]

    max_abs = max(
        abs(finite.min()),
        abs(finite.max()),
        1
    )

    im2 = ax_score.imshow(
        ordered_scores,
        cmap="coolwarm",
        norm=TwoSlopeNorm(
            vmin=-max_abs,
            vcenter=0,
            vmax=max_abs
        ),
        aspect="auto"
    )

    ax_score.set_title(
        "Pairwise Alignment Scores",
        fontsize=13,
        fontweight="bold"
    )

    ax_score.set_xticks(range(len(names)))
    ax_score.set_yticks(range(len(names)))

    ax_score.set_xticklabels(
        ordered_labels,
        rotation=45,
        ha="right",
        fontsize=8
    )

    ax_score.set_yticklabels(
        ordered_labels,
        fontsize=8
    )

    if SHOW_ANNOTATIONS:

        for i in range(len(names)):
            for j in range(len(names)):

                value = ordered_scores[i, j]

                if np.isfinite(value):

                    ax_score.text(
                        j, i,
                        f"{value:.0f}",
                        ha="center",
                        va="center",
                        fontsize=7
                    )

    fig.colorbar(
        im2,
        ax=ax_score,
        fraction=0.046,
        pad=0.03,
        label="Alignment score"
    )

    # ------------------------------------------------------------
    # HIERARCHICAL DENDROGRAM
    # ------------------------------------------------------------

    dendrogram(
        hierarchy,
        labels=labels,
        orientation="right",
        leaf_rotation=0,
        leaf_font_size=9,
        color_threshold=0,
        above_threshold_color="gray",
        ax=ax_tree
    )

    ax_tree.set_title(
        "Hierarchical MIDI Clustering",
        fontsize=13,
        fontweight="bold"
    )

    ax_tree.set_xlabel(
        "Distance (100 - identity %)"
    )

    ax_tree.set_ylabel(
        "MIDI files"
    )

    ax_tree.grid(
        axis="x",
        alpha=0.2
    )

    # ------------------------------------------------------------
    # INTERACTIVE CELL INSPECTION
    # ------------------------------------------------------------

    def on_click(event):

        if event.inaxes != ax_identity:
            return

        if event.xdata is None or event.ydata is None:
            return

        j = int(round(event.xdata))
        i = int(round(event.ydata))

        if not (
            0 <= i < len(order) and
            0 <= j < len(order)
        ):
            return

        original_i = order[i]
        original_j = order[j]

        print("\n" + "=" * 60)
        print("SELECTED MIDI COMPARISON")
        print("=" * 60)

        print(f"A: {names[original_i]}")
        print(f"B: {names[original_j]}")

        print(
            f"Identity: "
            f"{identity[original_i, original_j]:.2f}%"
        )

        print(
            f"Score: "
            f"{scores[original_i, original_j]:.2f}"
        )

        print("=" * 60)

    fig.canvas.mpl_connect(
        "button_press_event",
        on_click
    )

    # ------------------------------------------------------------
    # SAVE / DISPLAY
    # ------------------------------------------------------------

    if SAVE_FIGURE:

        fig.savefig(
            OUTPUT_FILE,
            dpi=DPI,
            bbox_inches="tight"
        )

        print(f"\nSaved visualization: {OUTPUT_FILE}")

    plt.show()


# ================================================================
# MAIN
# ================================================================

def main():

    parser = argparse.ArgumentParser(
        description="MIDI alignment similarity visualizer"
    )

    parser.add_argument(
        "input",
        nargs="?",
        default=DEFAULT_FILE,
        help="Alignment results text file"
    )

    args = parser.parse_args()

    print("Loading alignment results...")

    records = parse_results(inputs)

    print(f"Parsed {len(records)} alignment records.")

    names, matrices = build_matrices(records)

    print(f"Found {len(names)} unique MIDI files.")

    analyze_pairs(
        names,
        matrices
    )

    visualize(
        names,
        matrices
    )


if __name__ == "__main__":
    main()