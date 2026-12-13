#!/usr/bin/env python3
"""Summarize held-out detector predictions by dataset and degradation condition."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

REQUIRED_COLUMNS = {
    "model",
    "train_dataset",
    "test_dataset",
    "split",
    "label",
    "probability",
}
GROUP_COLUMNS = (
    "model",
    "train_dataset",
    "test_dataset",
    "run_seed",
    "degradation",
    "degradation_severity",
)
METRIC_COLUMNS = (
    "image_count",
    "identity_count",
    "source_video_count",
    "roc_auc",
    "f1_at_threshold",
    "balanced_accuracy",
    "equal_error_rate",
    "brier_score",
    "expected_calibration_error",
    "mean_confidence_correct",
    "mean_confidence_incorrect",
    "high_confidence_error_rate",
    "decision_threshold",
    "high_confidence_threshold",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--high-confidence-threshold", type=float, default=0.9)
    parser.add_argument("--calibration-bins", type=int, default=15)
    return parser.parse_args()


def read_predictions(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        rows = [dict(row) for row in reader]

    if not rows:
        raise ValueError("The predictions CSV contains no rows")

    for row_number, row in enumerate(rows, start=2):
        for column in REQUIRED_COLUMNS - {"label", "probability"}:
            if not (row.get(column) or "").strip():
                raise ValueError(f"Row {row_number}: {column} cannot be empty")
            row[column] = row[column].strip()

        if row["split"].strip() != "test":
            raise ValueError(f"Row {row_number}: split must be test")
        try:
            label = int(row["label"])
            probability = float(row["probability"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Row {row_number}: invalid label or probability") from error
        if label not in {0, 1}:
            raise ValueError(f"Row {row_number}: label must be 0 or 1")
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(f"Row {row_number}: probability must be finite and in [0, 1]")

        row["label"] = str(label)
        row["probability"] = str(probability)
        row.setdefault("degradation", "clean")
        row.setdefault("degradation_severity", "none")
        row.setdefault("run_seed", "")
        row["run_seed"] = (row["run_seed"] or "").strip()
        row["degradation"] = (row["degradation"] or "clean").strip()
        row["degradation_severity"] = (row["degradation_severity"] or "none").strip()

    return rows


def _format_metric(value: float | None) -> str:
    return "" if value is None or not math.isfinite(value) else f"{value:.6f}"


def compute_metrics(
    labels: Sequence[int],
    probabilities: Sequence[float],
    threshold: float = 0.5,
    high_confidence_threshold: float = 0.9,
    calibration_bins: int = 15,
) -> Dict[str, str]:
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    if not 0 <= high_confidence_threshold <= 1:
        raise ValueError("high_confidence_threshold must be in [0, 1]")
    if calibration_bins < 1:
        raise ValueError("calibration_bins must be at least 1")
    if len(labels) != len(probabilities) or not labels:
        raise ValueError("labels and probabilities must have the same non-zero length")

    label_array = np.asarray(labels, dtype=np.int64)
    probability_array = np.asarray(probabilities, dtype=np.float64)
    if not np.isin(label_array, [0, 1]).all():
        raise ValueError("labels must contain only 0 and 1")
    if not np.isfinite(probability_array).all() or (
        (probability_array < 0) | (probability_array > 1)
    ).any():
        raise ValueError("probabilities must be finite and in [0, 1]")

    predicted = (probability_array >= threshold).astype(np.int64)
    confidence = np.maximum(probability_array, 1 - probability_array)
    correct = predicted == label_array
    high_confidence = confidence >= high_confidence_threshold

    auc = None
    eer = None
    balanced_accuracy = None
    if len(np.unique(label_array)) == 2:
        auc = float(roc_auc_score(label_array, probability_array))
        false_positive_rate, true_positive_rate, _ = roc_curve(label_array, probability_array)
        false_negative_rate = 1 - true_positive_rate
        eer_index = int(np.argmin(np.abs(false_positive_rate - false_negative_rate)))
        eer = float(
            (false_positive_rate[eer_index] + false_negative_rate[eer_index]) / 2
        )
        balanced_accuracy = float(balanced_accuracy_score(label_array, predicted))

    bin_ids = np.minimum((confidence * calibration_bins).astype(int), calibration_bins - 1)
    calibration_error = 0.0
    for bin_id in range(calibration_bins):
        in_bin = bin_ids == bin_id
        if in_bin.any():
            bin_accuracy = float(np.mean(correct[in_bin]))
            bin_confidence = float(np.mean(confidence[in_bin]))
            calibration_error += float(np.mean(in_bin)) * abs(bin_accuracy - bin_confidence)

    return {
        "roc_auc": _format_metric(auc),
        "f1_at_threshold": _format_metric(
            float(f1_score(label_array, predicted, zero_division=0))
        ),
        "balanced_accuracy": _format_metric(balanced_accuracy),
        "equal_error_rate": _format_metric(eer),
        "brier_score": _format_metric(
            float(np.mean((probability_array - label_array) ** 2))
        ),
        "expected_calibration_error": _format_metric(calibration_error),
        "mean_confidence_correct": _format_metric(
            float(np.mean(confidence[correct])) if correct.any() else None
        ),
        "mean_confidence_incorrect": _format_metric(
            float(np.mean(confidence[~correct])) if (~correct).any() else None
        ),
        "high_confidence_error_rate": _format_metric(
            float(np.mean(~correct[high_confidence])) if high_confidence.any() else None
        ),
    }


def evaluate_by_condition(
    rows: Sequence[Dict[str, str]],
    threshold: float = 0.5,
    high_confidence_threshold: float = 0.9,
    calibration_bins: int = 15,
) -> List[Dict[str, str]]:
    grouped: Dict[Tuple[str, ...], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = tuple(row.get(column, "") for column in GROUP_COLUMNS)
        grouped[key].append(row)

    output = []
    for key, condition_rows in sorted(grouped.items()):
        labels = [int(row["label"]) for row in condition_rows]
        probabilities = [float(row["probability"]) for row in condition_rows]
        metrics = compute_metrics(
            labels,
            probabilities,
            threshold=threshold,
            high_confidence_threshold=high_confidence_threshold,
            calibration_bins=calibration_bins,
        )
        result = dict(zip(GROUP_COLUMNS, key))
        result.update(
            {
                "image_count": str(len(condition_rows)),
                "identity_count": str(
                    len(
                        {
                            identity.strip()
                            for row in condition_rows
                            for identity in (
                                row.get("source_identity") or "",
                                row.get("target_identity") or "",
                            )
                            if identity.strip()
                        }
                    )
                ),
                "source_video_count": str(
                    len({row["source_video"] for row in condition_rows if row.get("source_video")})
                ),
                "decision_threshold": str(threshold),
                "high_confidence_threshold": str(high_confidence_threshold),
                **metrics,
            }
        )
        output.append(result)
    return output


def write_metrics(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=[*GROUP_COLUMNS, *METRIC_COLUMNS]
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    arguments = parse_args()
    rows = read_predictions(arguments.input)
    metrics = evaluate_by_condition(
        rows,
        threshold=arguments.threshold,
        high_confidence_threshold=arguments.high_confidence_threshold,
        calibration_bins=arguments.calibration_bins,
    )
    write_metrics(arguments.output, metrics)
    print(f"Prediction rows evaluated: {len(rows)}")
    print(f"Conditions summarized: {len(metrics)}")
    print(f"Metrics written to: {arguments.output}")


if __name__ == "__main__":
    main()