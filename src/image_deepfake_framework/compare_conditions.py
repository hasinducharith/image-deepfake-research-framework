#!/usr/bin/env python3
"""Compare paired clean/degraded predictions with identity-cluster bootstrap CIs."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from evaluate_predictions import compute_metrics, read_predictions
from prepare_manifest import group_keys

RUN_COLUMNS = ("model", "train_dataset", "test_dataset", "run_seed")
PAIRED_METRICS = (
    "roc_auc",
    "f1_at_threshold",
    "balanced_accuracy",
    "equal_error_rate",
    "brier_score",
    "expected_calibration_error",
    "high_confidence_error_rate",
)
OUTPUT_COLUMNS = [
    *RUN_COLUMNS,
    "degradation",
    "degradation_severity",
    "metric",
    "clean_value",
    "degraded_value",
    "delta_degraded_minus_clean",
    "ci_lower",
    "ci_upper",
    "matched_images",
    "identity_groups",
    "unmatched_clean_images",
    "unmatched_degraded_images",
    "bootstrap_samples",
    "valid_bootstrap_samples",
    "decision_threshold",
    "confidence_level",
    "bootstrap_seed",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--high-confidence-threshold", type=float, default=0.9)
    parser.add_argument("--calibration-bins", type=int, default=15)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    return parser.parse_args()


def _metric_value(metrics: Dict[str, str], name: str) -> float | None:
    value = metrics[name]
    return float(value) if value else None


def _identity_groups(rows: Sequence[Dict[str, str]]) -> List[str]:
    grouping_rows = []
    for row in rows:
        source_video = (row.get("source_video") or "").strip()
        source_identity = (row.get("source_identity") or "").strip()
        target_identity = (row.get("target_identity") or "").strip()
        if not source_identity:
            source_identity = (
                f"video::{source_video}" if source_video else f"sample::{row['sample_id']}"
            )
        grouping_rows.append(
            {
                "dataset": row["test_dataset"],
                "source_video": source_video,
                "source_identity": source_identity,
                "target_identity": target_identity,
            }
        )
    return group_keys(grouping_rows)


def _bootstrap_deltas(
    labels: Sequence[int],
    clean_probabilities: Sequence[float],
    degraded_probabilities: Sequence[float],
    group_ids: Sequence[str],
    metric_names: Sequence[str],
    samples: int,
    seed: int,
    threshold: float,
    high_confidence_threshold: float,
    calibration_bins: int,
) -> Dict[str, List[float]]:
    indices_by_group: Dict[str, List[int]] = defaultdict(list)
    for index, group_id in enumerate(group_ids):
        indices_by_group[group_id].append(index)
    groups = sorted(indices_by_group)
    results = {metric: [] for metric in metric_names}
    if len(groups) < 2:
        return results

    generator = np.random.default_rng(seed)
    for _ in range(samples):
        sampled_groups = generator.choice(groups, size=len(groups), replace=True)
        sampled_indices = [
            index
            for group_id in sampled_groups
            for index in indices_by_group[str(group_id)]
        ]
        sampled_labels = [labels[index] for index in sampled_indices]
        clean_metrics = compute_metrics(
            sampled_labels,
            [clean_probabilities[index] for index in sampled_indices],
            threshold=threshold,
            high_confidence_threshold=high_confidence_threshold,
            calibration_bins=calibration_bins,
        )
        degraded_metrics = compute_metrics(
            sampled_labels,
            [degraded_probabilities[index] for index in sampled_indices],
            threshold=threshold,
            high_confidence_threshold=high_confidence_threshold,
            calibration_bins=calibration_bins,
        )
        for metric in metric_names:
            clean_value = _metric_value(clean_metrics, metric)
            degraded_value = _metric_value(degraded_metrics, metric)
            if clean_value is not None and degraded_value is not None:
                results[metric].append(degraded_value - clean_value)

    return results


def compare_conditions(
    rows: Sequence[Dict[str, str]],
    bootstrap_samples: int = 1000,
    seed: int = 20261025,
    threshold: float = 0.5,
    high_confidence_threshold: float = 0.9,
    calibration_bins: int = 15,
    confidence_level: float = 0.95,
) -> List[Dict[str, str]]:
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be at least 1")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")

    by_run: Dict[Tuple[str, ...], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        sample_id = (row.get("sample_id") or "").strip()
        if not sample_id:
            raise ValueError("Paired comparison requires sample_id in every prediction row")
        row["sample_id"] = sample_id
        key = tuple(row.get(column, "") for column in RUN_COLUMNS)
        by_run[key].append(row)

    output = []
    alpha = 1 - confidence_level
    for run_key, run_rows in sorted(by_run.items()):
        by_condition: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
        for row in run_rows:
            condition = (
                row.get("degradation", "clean") or "clean",
                row.get("degradation_severity", "none") or "none",
            )
            by_condition[condition].append(row)

        clean_rows = by_condition.get(("clean", "none"))
        if not clean_rows:
            raise ValueError(f"No clean reference predictions for run {run_key}")
        clean_by_id = {row["sample_id"]: row for row in clean_rows}
        if len(clean_by_id) != len(clean_rows):
            raise ValueError(f"Duplicate sample_id in clean predictions for run {run_key}")

        degraded_conditions = sorted(
            condition for condition in by_condition if condition != ("clean", "none")
        )
        for degradation, severity in degraded_conditions:
            degraded_rows = by_condition[(degradation, severity)]
            degraded_by_id = {row["sample_id"]: row for row in degraded_rows}
            if len(degraded_by_id) != len(degraded_rows):
                raise ValueError(
                    f"Duplicate sample_id for {degradation} severity {severity} in run {run_key}"
                )
            matched_ids = sorted(set(clean_by_id) & set(degraded_by_id))
            if not matched_ids:
                raise ValueError(
                    f"No paired clean images for {degradation} severity {severity} in run {run_key}"
                )

            matched_clean = [clean_by_id[sample_id] for sample_id in matched_ids]
            matched_degraded = [degraded_by_id[sample_id] for sample_id in matched_ids]
            labels = [int(row["label"]) for row in matched_clean]
            if any(int(row["label"]) != label for row, label in zip(matched_degraded, labels)):
                raise ValueError(
                    f"Labels differ between clean and {degradation} severity {severity}"
                )

            clean_probabilities = [float(row["probability"]) for row in matched_clean]
            degraded_probabilities = [float(row["probability"]) for row in matched_degraded]
            clean_metrics = compute_metrics(
                labels,
                clean_probabilities,
                threshold=threshold,
                high_confidence_threshold=high_confidence_threshold,
                calibration_bins=calibration_bins,
            )
            degraded_metrics = compute_metrics(
                labels,
                degraded_probabilities,
                threshold=threshold,
                high_confidence_threshold=high_confidence_threshold,
                calibration_bins=calibration_bins,
            )
            group_ids = _identity_groups(matched_clean)
            bootstrap = _bootstrap_deltas(
                labels,
                clean_probabilities,
                degraded_probabilities,
                group_ids,
                PAIRED_METRICS,
                bootstrap_samples,
                seed,
                threshold,
                high_confidence_threshold,
                calibration_bins,
            )

            for metric in PAIRED_METRICS:
                clean_value = _metric_value(clean_metrics, metric)
                degraded_value = _metric_value(degraded_metrics, metric)
                delta = (
                    degraded_value - clean_value
                    if clean_value is not None and degraded_value is not None
                    else None
                )
                valid_deltas = bootstrap[metric]
                ci_lower = None
                ci_upper = None
                if len(group_ids) >= 2 and valid_deltas:
                    ci_lower, ci_upper = np.quantile(
                        valid_deltas, [alpha / 2, 1 - alpha / 2]
                    ).tolist()

                output.append(
                    {
                        **dict(zip(RUN_COLUMNS, run_key)),
                        "degradation": degradation,
                        "degradation_severity": severity,
                        "metric": metric,
                        "clean_value": "" if clean_value is None else f"{clean_value:.6f}",
                        "degraded_value": "" if degraded_value is None else f"{degraded_value:.6f}",
                        "delta_degraded_minus_clean": "" if delta is None else f"{delta:.6f}",
                        "ci_lower": "" if ci_lower is None else f"{ci_lower:.6f}",
                        "ci_upper": "" if ci_upper is None else f"{ci_upper:.6f}",
                        "matched_images": str(len(matched_ids)),
                        "identity_groups": str(len(set(group_ids))),
                        "unmatched_clean_images": str(len(set(clean_by_id) - set(matched_ids))),
                        "unmatched_degraded_images": str(
                            len(set(degraded_by_id) - set(matched_ids))
                        ),
                        "bootstrap_samples": str(bootstrap_samples),
                        "valid_bootstrap_samples": str(len(valid_deltas)),
                        "decision_threshold": str(threshold),
                        "confidence_level": str(confidence_level),
                        "bootstrap_seed": str(seed),
                    }
                )

    return output


def write_comparisons(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    arguments = parse_args()
    rows = read_predictions(arguments.input)
    comparisons = compare_conditions(
        rows,
        bootstrap_samples=arguments.bootstrap_samples,
        seed=arguments.seed,
        threshold=arguments.threshold,
        high_confidence_threshold=arguments.high_confidence_threshold,
        calibration_bins=arguments.calibration_bins,
        confidence_level=arguments.confidence_level,
    )
    write_comparisons(arguments.output, comparisons)
    print(f"Paired metric comparisons: {len(comparisons)}")
    print(f"Results written to: {arguments.output}")


if __name__ == "__main__":
    main()