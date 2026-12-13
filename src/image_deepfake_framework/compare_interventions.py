#!/usr/bin/env python3
"""Compare two checkpoints on the same held-out condition and image groups."""

import argparse
import csv
from pathlib import Path

from compare_conditions import compare_conditions
from evaluate_predictions import read_predictions

OUTPUT_COLUMNS = (
    "test_degradation", "test_severity", "metric", "baseline_value",
    "augmented_value", "delta_augmented_minus_baseline", "ci_lower", "ci_upper",
    "matched_images", "connected_groups", "bootstrap_samples", "valid_bootstrap_samples",
    "decision_threshold", "confidence_level", "bootstrap_seed",
)


def compare_interventions(baseline, augmented, degradation, severity, bootstrap_samples=1000, seed=20261025):
    def select(rows):
        selected = {}
        for row in rows:
            if (row["degradation"], row["degradation_severity"]) != (degradation, severity):
                continue
            sample_id = row["sample_id"]
            if not sample_id or sample_id in selected:
                raise ValueError(f"Missing or duplicate sample ID: {sample_id}")
            selected[sample_id] = row
        return selected

    first, second = select(baseline), select(augmented)
    if not first or first.keys() != second.keys():
        raise ValueError("Intervention predictions must contain the same non-empty image set")
    shared = ("label", "model", "train_dataset", "test_dataset", "run_seed", "source_identity", "target_identity", "source_video", "degradation_seed")
    rows = []
    for sample_id in sorted(first):
        left, right = first[sample_id], second[sample_id]
        if any((left.get(column) or "") != (right.get(column) or "") for column in shared):
            raise ValueError(f"Conflicting metadata for sample: {sample_id}")
        rows.append({**left, "degradation": "clean", "degradation_severity": "none"})
        rows.append({**right, "degradation": "intervention", "degradation_severity": "image_quality"})
    comparison = compare_conditions(rows, bootstrap_samples=bootstrap_samples, seed=seed)
    return [{
        "test_degradation": degradation,
        "test_severity": severity,
        "metric": row["metric"],
        "baseline_value": row["clean_value"],
        "augmented_value": row["degraded_value"],
        "delta_augmented_minus_baseline": row["delta_degraded_minus_clean"],
        "ci_lower": row["ci_lower"],
        "ci_upper": row["ci_upper"],
        "matched_images": row["matched_images"],
        "connected_groups": row["identity_groups"],
        "bootstrap_samples": row["bootstrap_samples"],
        "valid_bootstrap_samples": row["valid_bootstrap_samples"],
        "decision_threshold": row["decision_threshold"],
        "confidence_level": row["confidence_level"],
        "bootstrap_seed": row["bootstrap_seed"],
    } for row in comparison]


def compare_all_interventions(baseline, augmented, bootstrap_samples=1000, seed=20261025):
    conditions = {
        (row["degradation"], row["degradation_severity"])
        for rows in (baseline, augmented)
        for row in rows
    }
    if not conditions:
        raise ValueError("No prediction conditions found")
    if conditions != {
        (row["degradation"], row["degradation_severity"])
        for row in augmented
    }:
        raise ValueError("Baseline and augmented conditions must match")
    return [
        comparison
        for degradation, severity in sorted(conditions)
        for comparison in compare_interventions(
            baseline, augmented, degradation, severity, bootstrap_samples, seed
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--augmented", type=Path, required=True)
    parser.add_argument("--degradation")
    parser.add_argument("--severity")
    parser.add_argument("--all-conditions", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261025)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Output exists: {args.output}")
    baseline = read_predictions(args.baseline)
    augmented = read_predictions(args.augmented)
    if args.all_conditions:
        if args.degradation or args.severity:
            parser.error("--all-conditions cannot be combined with --degradation or --severity")
        rows = compare_all_interventions(baseline, augmented, args.bootstrap_samples, args.seed)
    else:
        if not args.degradation or args.severity is None:
            parser.error("provide --degradation and --severity, or use --all-conditions")
        rows = compare_interventions(baseline, augmented, args.degradation, args.severity, args.bootstrap_samples, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Metrics compared: {len(rows)} across {len({(row['test_degradation'], row['test_severity']) for row in rows})} conditions")


if __name__ == "__main__":
    main()