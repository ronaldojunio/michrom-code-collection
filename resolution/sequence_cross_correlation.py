#!/usr/bin/env python3
"""Cross-correlate the compartment-label sequences for the five cell lines.

Each sequence file is read as whitespace-delimited text and its final column is
used as the compartment label.  This supports both a one-column sequence file
and the usual ``bead_index label`` format used in this project.

The calculation uses a one-hot vector for each label (rather than assigning
arbitrary numbers to labels such as A1 and B1).  For a lag ``L`` it compares
``first[i]`` with ``second[i + L]``.  Positive lags therefore move the second
sequence forward.  The reported value is a normalized, mean-centred
cross-correlation; the accompanying match fraction is often a more intuitive
description of the same alignment.

Examples
--------
Run the five default inputs from the repository root::

    python sequence_cross_correlation.py

Restrict the offsets and write elsewhere::

    python sequence_cross_correlation.py --max-lag 1000 --output-dir results/crosscorr
"""

from __future__ import annotations

import argparse
import csv
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np

# A non-interactive backend lets this script run on a compute node as well as
# on a desktop session.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_INPUTS = {
    "GM12878": "input/cells/GM12878.insitu/10/17/sequence.txt",
    "A549": "input/cells/A549.insitu/10/17/sequence.txt",
    "HCT116": "input/cells/HCT116.insitu/10/17/sequence.txt",
    "IMR90": "input/cells/IMR90.insitu/10/17/sequence.txt",
    "MusStem": "input/cells/MusStem.insitu/10/17/sequence.txt",
}

# Chromosome-17 centromere intervals in 10-kb bins, as used by the existing
# Hi-C analysis scripts.  Intervals are zero-based and end-exclusive.
CENTROMERE_BINS = {
    "GM12878": (2228, 2526),
    "A549": (2321, 2659),
    "HCT116": (2274, 2667),
    "IMR90": (2273, 2667),
    "MusStem": (2274, 2667),
}


def read_sequence(filename: Path) -> list[str]:
    """Read non-empty rows from *filename*, taking the last field as its label."""
    with filename.open() as handle:
        labels = [line.split()[-1] for line in handle if line.split()]
    if not labels:
        raise ValueError(f"Sequence file is empty: {filename}")
    return labels


def parse_inputs(values: Iterable[str]) -> dict[str, Path]:
    """Parse ``NAME=PATH`` command-line values."""
    inputs: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected NAME=PATH, got {value!r}")
        name, filename = value.split("=", 1)
        if not name or not filename:
            raise ValueError(f"Expected NAME=PATH, got {value!r}")
        inputs[name] = Path(filename)
    return inputs


def one_hot(labels: list[str], categories: list[str]) -> np.ndarray:
    category_index = {label: index for index, label in enumerate(categories)}
    encoded = np.fromiter((category_index[label] for label in labels), dtype=int)
    result = np.zeros((len(labels), len(categories)), dtype=float)
    result[np.arange(len(labels)), encoded] = 1.0
    return result


def fft_convolve(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return a linear convolution using an FFT (faster for chromosome sequences)."""
    length = left.size + right.size - 1
    fft_length = 1 << (length - 1).bit_length()
    values = np.fft.irfft(np.fft.rfft(left, fft_length) * np.fft.rfft(right, fft_length), fft_length)
    return values[:length]


def cross_correlation(
    first: list[str], second: list[str], categories: list[str], max_lag: int
) -> list[dict[str, float | int]]:
    """Calculate normalized categorical cross-correlation for every requested lag."""
    x = one_hot(first, categories)
    y = one_hot(second, categories)
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)

    # At lag L we compare first[i] with second[i + L].  Reversing x makes
    # convolution index len(first)-1+L correspond to that dot product.
    numerator = sum(fft_convolve(x[:, column][::-1], y[:, column]) for column in range(x.shape[1]))
    x_energy = np.cumsum(np.r_[0.0, np.einsum("ij,ij->i", x, x)])
    y_energy = np.cumsum(np.r_[0.0, np.einsum("ij,ij->i", y, y)])
    # Mean-centering preserves the largest component at the label's one-hot
    # position, so argmax recovers the categorical label for match fractions.
    x_codes = np.argmax(x, axis=1)
    y_codes = np.argmax(y, axis=1)

    results: list[dict[str, float | int]] = []
    for lag in range(-max_lag, max_lag + 1):
        first_start = max(0, -lag)
        second_start = max(0, lag)
        overlap = min(len(first) - first_start, len(second) - second_start)
        if overlap <= 0:
            continue
        first_stop = first_start + overlap
        second_stop = second_start + overlap
        denominator = np.sqrt(
            (x_energy[first_stop] - x_energy[first_start])
            * (y_energy[second_stop] - y_energy[second_start])
        )
        value = numerator[len(first) - 1 + lag] / denominator if denominator else np.nan
        matches = np.count_nonzero(x_codes[first_start:first_stop] == y_codes[second_start:second_stop])
        results.append(
            {
                "lag": lag,
                "overlap": overlap,
                "normalized_cross_correlation": float(value),
                "match_fraction": matches / overlap,
            }
        )
    return results


def write_matrix(filename: Path, names: list[str], values: dict[tuple[str, str], float]) -> None:
    with filename.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cell_line", *names])
        for first in names:
            writer.writerow([first, *[values[tuple(sorted((first, second)))] for second in names]])


def zero_lag_pearson_without_centromeres(
    sequences: dict[str, list[str]], categories: list[str]
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    """Calculate binary compartment Pearson r after excluding centromere bins."""
    if len(categories) != 2:
        raise ValueError("The zero-lag Pearson-r analysis requires exactly two compartment labels.")
    label_code = {label: code for code, label in enumerate(categories)}
    encoded = {
        name: np.fromiter((label_code[label] for label in sequence), dtype=float)
        for name, sequence in sequences.items()
    }
    correlations: dict[tuple[str, str], float] = {}
    retained_bins: dict[tuple[str, str], float] = {}
    for first, second in combinations(sequences, 2):
        overlap = min(len(sequences[first]), len(sequences[second]))
        keep = np.ones(overlap, dtype=bool)
        for name in (first, second):
            start, stop = CENTROMERE_BINS.get(name, (0, 0))
            keep[max(0, start):min(overlap, stop)] = False
        x = encoded[first][:overlap][keep]
        y = encoded[second][:overlap][keep]
        r = float(np.corrcoef(x, y)[0, 1])
        correlations[(first, second)] = correlations[(second, first)] = r
        retained_bins[(first, second)] = retained_bins[(second, first)] = float(keep.sum())

    for name, sequence in sequences.items():
        start, stop = CENTROMERE_BINS.get(name, (0, 0))
        retained = len(sequence) - max(0, min(len(sequence), stop) - max(0, start))
        correlations[(name, name)] = 1.0
        retained_bins[(name, name)] = float(retained)
    return correlations, retained_bins


def plot_zero_lag_pearson_without_centromeres(
    names: list[str], correlations: dict[tuple[str, str], float], retained_bins: dict[tuple[str, str], float], filename: Path
) -> None:
    """Plot the centromere-masked zero-lag Pearson-r matrix."""
    matrix = np.array([[correlations[tuple(sorted((row, column)))] for column in names] for row in names])
    figure, axis = plt.subplots(figsize=(6, 5), constrained_layout=True)
    image = axis.imshow(matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axis.set(
        # title="Zero-lag Pearson r (centromere bins removed)",
        xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names,
    )
    axis.tick_params(axis="x", rotation=45)
    for row, column in np.ndindex(matrix.shape):
        # n_bins = int(retained_bins[tuple(sorted((names[row], names[column])))])
        color = "white" if abs(matrix[row, column]) > 0.55 else "black"
        # axis.text(column, row, f"r={matrix[row, column]:.2f}\nn={n_bins}", ha="center", va="center", color=color, fontsize=8)
        axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center", color=color)
    figure.colorbar(image, ax=axis, shrink=0.85, label="Pearson r")
    figure.savefig(filename, dpi=300)
    
    plt.close(figure)


def plot_lag_curves(pair_rows: dict[tuple[str, str], list[dict[str, float | int]]], filename: Path) -> None:
    """Plot the normalized cross-correlation of every pair across genomic lag."""
    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    for (first, second), rows in pair_rows.items():
        axis.plot(
            [row["lag"] for row in rows],
            [row["normalized_cross_correlation"] for row in rows],
            linewidth=1.25,
            label=f"{first} vs {second}",
        )
    axis.axvline(0, color="black", linewidth=0.8, alpha=0.6)
    axis.axhline(0, color="black", linewidth=0.8, alpha=0.35)
    axis.set(title="Compartment-sequence cross-correlation", xlabel="Lag (beads)", ylabel="Normalized cross-correlation")
    axis.legend(fontsize=8, ncol=2, frameon=False)
    figure.savefig(filename, dpi=300)
    plt.close(figure)


def plot_lag_summary(
    names: list[str], correlation: dict[tuple[str, str], float], matches: dict[tuple[str, str], float], lag: int, filename: Path
) -> None:
    """Save side-by-side correlation and label-agreement heatmaps for one lag."""
    suffix = "" if lag == 0 else f" (lag {lag:+d} beads)"
    matrices = [
        (f"Normalized cross-correlation{suffix}", correlation, "coolwarm", -1.0, 1.0),
        (f"Label match fraction{suffix}", matches, "viridis", 0.0, 1.0),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, (title, values, cmap, vmin, vmax) in zip(axes, matrices):
        matrix = np.array([[values[tuple(sorted((row, column)))] for column in names] for row in names])
        image = axis.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax)
        axis.set(title=title, xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names)
        axis.tick_params(axis="x", rotation=45)
        for row, column in np.ndindex(matrix.shape):
            text_color = "white" if (matrix[row, column] < -0.25 or matrix[row, column] > 0.70) else "black"
            axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center", color=text_color, fontsize=8)
        figure.colorbar(image, ax=axis, shrink=0.85)
    figure.savefig(filename, dpi=300)
    plt.close(figure)


def values_at_lag(
    sequences: dict[str, list[str]], categories: list[str],
    pair_rows: dict[tuple[str, str], list[dict[str, float | int]]], lag: int,
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    """Return complete correlation and match matrices, including lagged self values."""
    correlation: dict[tuple[str, str], float] = {}
    matches: dict[tuple[str, str], float] = {}
    for (first, second), rows in pair_rows.items():
        forward = next(row for row in rows if int(row["lag"]) == lag)
        reverse = next(row for row in rows if int(row["lag"]) == -lag)
        correlation[(first, second)] = float(forward["normalized_cross_correlation"])
        matches[(first, second)] = float(forward["match_fraction"])
        # C(second, first, lag) is C(first, second, -lag); at non-zero lag
        # this need not equal the value in the transposed matrix cell.
        correlation[(second, first)] = float(reverse["normalized_cross_correlation"])
        matches[(second, first)] = float(reverse["match_fraction"])
    for name, sequence in sequences.items():
        row = next(
            row for row in cross_correlation(sequence, sequence, categories, abs(lag)) if int(row["lag"]) == lag
        )
        correlation[(name, name)] = float(row["normalized_cross_correlation"])
        matches[(name, name)] = float(row["match_fraction"])
    return correlation, matches


def plot_imr90_near_zero_lag(
    pair_rows: dict[tuple[str, str], list[dict[str, float | int]]], filename: Path
) -> int | None:
    """Plot all IMR90 comparisons at their shared lag closest to zero correlation.

    The chosen lag minimizes the mean absolute cross-correlation over all
    non-IMR90 cell lines, so every bar represents the same genomic offset.
    """
    values_by_lag: dict[int, dict[str, dict[str, float | int]]] = {}
    comparisons: set[str] = set()
    for pair, rows in pair_rows.items():
        if "IMR90" not in pair:
            continue
        other = pair[0] if pair[1] == "IMR90" else pair[1]
        comparisons.add(other)
        for row in rows:
            values_by_lag.setdefault(int(row["lag"]), {})[other] = row
    if not comparisons:
        return None

    candidates = []
    for lag, values in values_by_lag.items():
        if values.keys() != comparisons:
            continue
        correlations = [abs(float(row["normalized_cross_correlation"])) for row in values.values()]
        candidates.append((np.mean(correlations), max(correlations), abs(lag), lag, values))
    if not candidates:
        return None
    _, _, _, selected_lag, selected_values = min(candidates)
    labels = sorted(comparisons)
    correlations = [float(selected_values[label]["normalized_cross_correlation"]) for label in labels]
    matches = [float(selected_values[label]["match_fraction"]) for label in labels]

    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    colors = ["#d62728" if value < 0 else "#1f77b4" for value in correlations]
    bars = axis.bar(labels, correlations, color=colors)
    axis.axhline(0, color="black", linewidth=0.9)
    limit = max(0.1, max(abs(value) for value in correlations) * 1.7)
    axis.set(
        title=f"IMR90 cross-correlation at shared near-zero lag ({selected_lag:+d} beads)",
        ylabel="Normalized cross-correlation", ylim=(-limit, limit),
    )
    for bar, correlation, match in zip(bars, correlations, matches):
        vertical_alignment = "bottom" if correlation >= 0 else "top"
        offset = limit * 0.05 if correlation >= 0 else -limit * 0.05
        axis.text(
            bar.get_x() + bar.get_width() / 2, correlation + offset,
            f"{correlation:.3f}\nmatch={match:.3f}", ha="center", va=vertical_alignment, fontsize=9,
        )
    figure.savefig(filename, dpi=300)
    plt.close(figure)
    return selected_lag


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", action="append", metavar="NAME=PATH",
        help="Sequence input; repeat to override the default five inputs.",
    )
    parser.add_argument("--max-lag", type=int, default=500, help="Largest positive/negative bead offset (default: 500).")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("analysis/sequence_cross_correlation"),
        help="Directory for CSV and PNG results (default: analysis/sequence_cross_correlation).",
    )
    args = parser.parse_args()
    if args.max_lag < 0:
        parser.error("--max-lag must be non-negative")

    try:
        inputs = parse_inputs(args.input) if args.input else {name: Path(path) for name, path in DEFAULT_INPUTS.items()}
        sequences = {name: read_sequence(filename) for name, filename in inputs.items()}
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if len(sequences) < 2:
        parser.error("At least two --input values are required")

    categories = sorted({label for sequence in sequences.values() for label in sequence})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = list(sequences)
    zero_lag_correlation: dict[tuple[str, str], float] = {}
    zero_lag_matches: dict[tuple[str, str], float] = {}
    pair_rows: dict[tuple[str, str], list[dict[str, float | int]]] = {}

    with (args.output_dir / "cross_correlation_by_lag.csv").open("w", newline="") as handle:
        fieldnames = ["cell_line_1", "cell_line_2", "lag", "overlap", "normalized_cross_correlation", "match_fraction"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for first, second in combinations(names, 2):
            rows = cross_correlation(sequences[first], sequences[second], categories, args.max_lag)
            pair_rows[(first, second)] = rows
            for row in rows:
                writer.writerow({"cell_line_1": first, "cell_line_2": second, **row})
            zero = next(row for row in rows if row["lag"] == 0)
            zero_lag_correlation[(first, second)] = zero_lag_correlation[(second, first)] = float(zero["normalized_cross_correlation"])
            zero_lag_matches[(first, second)] = zero_lag_matches[(second, first)] = float(zero["match_fraction"])

    for name, sequence in sequences.items():
        zero_lag_correlation[(name, name)] = 1.0
        zero_lag_matches[(name, name)] = 1.0
        print(f"{name}: {len(sequence)} beads")
    write_matrix(args.output_dir / "zero_lag_correlation.csv", names, zero_lag_correlation)
    write_matrix(args.output_dir / "zero_lag_match_fraction.csv", names, zero_lag_matches)
    pearson_r, pearson_n_bins = zero_lag_pearson_without_centromeres(sequences, categories)
    write_matrix(args.output_dir / "zero_lag_pearson_r_no_centromere.csv", names, pearson_r)
    write_matrix(args.output_dir / "zero_lag_pearson_r_no_centromere_n_bins.csv", names, pearson_n_bins)
    plot_zero_lag_pearson_without_centromeres(
        names, pearson_r, pearson_n_bins, args.output_dir / "zero_lag_pearson_r_no_centromere.png"
    )
    plot_lag_curves(pair_rows, args.output_dir / "cross_correlation_by_lag.png")
    plot_lag_summary(
        names, zero_lag_correlation, zero_lag_matches, 0, args.output_dir / "zero_lag_summary.png"
    )
    selected_lag = plot_imr90_near_zero_lag(
        pair_rows, args.output_dir / "imr90_near_zero_shared_lag.png"
    )
    if selected_lag is not None:
        lag_correlation, lag_matches = values_at_lag(sequences, categories, pair_rows, selected_lag)
        plot_lag_summary(
            names, lag_correlation, lag_matches, selected_lag,
            args.output_dir / "imr90_near_zero_shared_lag_summary.png",
        )
        print(f"IMR90 shared near-zero lag: {selected_lag:+d} beads")
    print(f"Labels: {', '.join(categories)}")
    print(f"Wrote results to {args.output_dir}")


if __name__ == "__main__":
    main()
