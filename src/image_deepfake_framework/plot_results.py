#!/usr/bin/env python3
"""Create cross-dataset and image-degradation figures from metrics CSV output."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

REQUIRED_COLUMNS = {
    "model",
    "train_dataset",
    "test_dataset",
    "run_seed",
    "degradation",
    "degradation_severity",
    "roc_auc",
}
SEVERITIES = {
    "jpeg": ("75", "50", "25"),
    "resize": ("0.75", "0.5", "0.25"),
    "blur": ("0.5", "1.0", "2.0"),
    "gaussian_noise": ("5", "10", "20"),
}
SEVERITY_LABELS = {
    "jpeg": ("Q75", "Q50", "Q25"),
    "resize": ("0.75x", "0.50x", "0.25x"),
    "blur": ("sigma 0.5", "sigma 1.0", "sigma 2.0"),
    "gaussian_noise": ("SD 5", "SD 10", "SD 20"),
}


def _load_pyplot():
    try:
        import matplotlib
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Figure generation requires matplotlib; install requirements-training.txt"
        ) from error

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def read_metrics(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        rows = [dict(row) for row in reader]

    if not rows:
        raise ValueError("The metrics CSV contains no rows")

    for row_number, row in enumerate(rows, start=2):
        for column in REQUIRED_COLUMNS - {"roc_auc"}:
            if not (row.get(column) or "").strip():
                raise ValueError(f"Row {row_number}: {column} cannot be empty")
            row[column] = row[column].strip()
        if not row["roc_auc"].strip():
            continue
        try:
            auc = float(row["roc_auc"])
        except ValueError as error:
            raise ValueError(f"Row {row_number}: invalid roc_auc") from error
        if not math.isfinite(auc) or not 0 <= auc <= 1:
            raise ValueError(f"Row {row_number}: roc_auc must be finite and in [0, 1]")
        row["roc_auc"] = str(auc)

    if not any(row["roc_auc"].strip() for row in rows):
        raise ValueError("The metrics CSV has no valid ROC-AUC values")
    return rows


def _summarize(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        raise ValueError("Cannot summarize an empty metric group")
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def _metric_groups(rows: Sequence[Dict[str, str]]):
    grouped: Dict[Tuple[str, ...], List[float]] = defaultdict(list)
    for row in rows:
        if not row["roc_auc"].strip():
            continue
        key = (
            row["model"],
            row["train_dataset"],
            row["test_dataset"],
            row["degradation"],
            row["degradation_severity"],
        )
        grouped[key].append(float(row["roc_auc"]))
    return grouped


def plot_cross_dataset_heatmaps(
    rows: Sequence[Dict[str, str]], output_dir: Path
) -> List[Path]:
    plt = _load_pyplot()
    groups = _metric_groups(rows)
    models = sorted({key[0] for key in groups})
    written = []

    for model in models:
        clean_groups = {
            (train_dataset, test_dataset): values
            for (group_model, train_dataset, test_dataset, degradation, severity), values in groups.items()
            if group_model == model and degradation == "clean" and severity == "none"
        }
        train_datasets = sorted({key[0] for key in clean_groups})
        test_datasets = sorted({key[1] for key in clean_groups})
        if not clean_groups:
            continue

        figure, axis = plt.subplots(
            figsize=(max(6, len(train_datasets) * 1.8), max(4, len(test_datasets) * 1.2))
        )
        matrix = []
        for test_dataset in test_datasets:
            matrix.append(
                [
                    _summarize(clean_groups[(train_dataset, test_dataset)])[0]
                    if (train_dataset, test_dataset) in clean_groups
                    else float("nan")
                    for train_dataset in train_datasets
                ]
            )
        image = axis.imshow(matrix, aspect="auto", vmin=0.5, vmax=1.0, cmap="viridis")
        axis.set_xticks(range(len(train_datasets)), train_datasets, rotation=30, ha="right")
        axis.set_yticks(range(len(test_datasets)), test_datasets)
        axis.set_xlabel("Training dataset")
        axis.set_ylabel("Test dataset")
        axis.set_title(f"Clean cross-dataset ROC-AUC: {model}")
        for row_index, test_dataset in enumerate(test_datasets):
            for column_index, train_dataset in enumerate(train_datasets):
                values = clean_groups.get((train_dataset, test_dataset))
                if values:
                    mean, deviation = _summarize(values)
                    annotation = f"{mean:.3f}\nSD {deviation:.3f}"
                    color = "black" if mean > 0.82 else "white"
                else:
                    annotation = "--"
                    color = "white"
                axis.text(column_index, row_index, annotation, ha="center", va="center", color=color)
        figure.colorbar(image, ax=axis, label="ROC-AUC")
        figure.tight_layout()
        path = output_dir / f"cross_dataset_auc_{model}.png"
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        written.append(path)

    return written


def plot_degradation_curves(
    rows: Sequence[Dict[str, str]], output_dir: Path
) -> List[Path]:
    plt = _load_pyplot()
    groups = _metric_groups(rows)
    models = sorted({key[0] for key in groups})
    written = []

    for model in models:
        figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
        has_data = False
        for axis, (degradation, severities) in zip(axes.flat, SEVERITIES.items()):
            series_keys = sorted(
                {
                    (train_dataset, test_dataset)
                    for (group_model, train_dataset, test_dataset, condition, _), values in groups.items()
                    if group_model == model
                    and condition == degradation
                    and values
                }
            )
            for train_dataset, test_dataset in series_keys:
                clean_values = groups.get(
                    (model, train_dataset, test_dataset, "clean", "none")
                )
                if not clean_values:
                    continue
                x_values = [0]
                means, deviations = [_summarize(clean_values)[0]], [_summarize(clean_values)[1]]
                labels = ["clean"]
                for position, severity in enumerate(severities, start=1):
                    values = groups.get(
                        (model, train_dataset, test_dataset, degradation, severity)
                    )
                    if values:
                        mean, deviation = _summarize(values)
                        x_values.append(position)
                        means.append(mean)
                        deviations.append(deviation)
                        labels.append(SEVERITY_LABELS[degradation][position - 1])
                if len(x_values) < 2:
                    continue
                has_data = True
                axis.errorbar(
                    x_values,
                    means,
                    yerr=deviations,
                    marker="o",
                    capsize=3,
                    label=f"{train_dataset} -> {test_dataset}",
                )

            axis.set_title(degradation.replace("_", " ").title())
            axis.set_xticks(range(4), ["clean", *SEVERITY_LABELS[degradation]])
            axis.set_ylim(0.5, 1.0)
            axis.grid(axis="y", alpha=0.25)
            axis.set_xlabel("Severity")
        axes[0, 0].set_ylabel("ROC-AUC")
        axes[1, 0].set_ylabel("ROC-AUC")
        if has_data:
            handles, labels = axes.flat[0].get_legend_handles_labels()
            if not handles:
                for axis in axes.flat:
                    handles, labels = axis.get_legend_handles_labels()
                    if handles:
                        break
            if handles:
                figure.legend(handles, labels, loc="lower center", ncol=2, fontsize=8)
            figure.suptitle(f"ROC-AUC under image degradation: {model}")
            figure.tight_layout(rect=(0, 0.08 if handles else 0, 1, 0.96))
            path = output_dir / f"degradation_auc_{model}.png"
            figure.savefig(path, dpi=180, bbox_inches="tight")
            written.append(path)
        plt.close(figure)

    return written


def generate_figures(rows: Sequence[Dict[str, str]], output_dir: Path) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        *plot_cross_dataset_heatmaps(rows, output_dir),
        *plot_degradation_curves(rows, output_dir),
    ]


def main() -> None:
    arguments = parse_args()
    rows = read_metrics(arguments.input)
    figures = generate_figures(rows, arguments.output_dir)
    print(f"Figures written: {len(figures)}")
    for figure in figures:
        print(figure)


if __name__ == "__main__":
    main()