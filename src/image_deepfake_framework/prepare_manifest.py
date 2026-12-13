#!/usr/bin/env python3
"""Create deterministic, group-disjoint train/validation/test manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

REQUIRED_COLUMNS = {
    "image_path",
    "label",
    "dataset",
    "source_video",
    "source_identity",
    "manipulation",
}
SPLITS = ("train", "validation", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    return parser.parse_args()


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise ValueError(f"Missing required columns: {missing_text}")
        rows = [dict(row) for row in reader]

    if not rows:
        raise ValueError("The metadata CSV contains no rows")

    for row_number, row in enumerate(rows, start=2):
        if row["label"] not in {"0", "1"}:
            raise ValueError(f"Row {row_number}: label must be 0 or 1")
        for column in REQUIRED_COLUMNS - {"label"}:
            if not row[column].strip():
                raise ValueError(f"Row {row_number}: {column} cannot be empty")

    return rows


def group_key(row: Dict[str, str]) -> str:
    return row["source_identity"].strip()


def group_keys(rows: Sequence[Dict[str, str]]) -> List[str]:
    if not any(
        (row.get("target_identity") or "").strip()
        or (row.get("source_video") or "").strip()
        for row in rows
    ):
        return [group_key(row) for row in rows]

    parents: Dict[tuple[str, str, str], tuple[str, str, str]] = {}

    def find(node: tuple[str, str, str]) -> tuple[str, str, str]:
        parents.setdefault(node, node)
        if parents[node] != node:
            parents[node] = find(parents[node])
        return parents[node]

    def union(first: tuple[str, str, str], second: tuple[str, str, str]) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            lower_root, higher_root = sorted((first_root, second_root))
            parents[higher_root] = lower_root

    source_nodes = []
    for row in rows:
        dataset = row["dataset"].strip()
        source_identity = row["source_identity"].strip()
        if not source_identity:
            raise ValueError("source_identity cannot be empty")
        source_node = (dataset, "identity", source_identity)
        source_nodes.append(source_node)

        source_video = (row.get("source_video") or "").strip()
        if source_video:
            video_node = (dataset, "video", source_video)
            union(source_node, video_node)

        target_identity = (row.get("target_identity") or "").strip()
        if target_identity:
            target_node = (dataset, "identity", target_identity)
            union(video_node if source_video else source_node, target_node)

    return [
        f"{dataset}::{root[1]}::{root[2]}"
        for dataset, node in zip(
            (row["dataset"].strip() for row in rows), source_nodes
        )
        for root in [find(node)]
    ]


def deterministic_order(groups: Sequence[str], seed: int) -> List[str]:
    keyed_groups = []
    for group in groups:
        digest = hashlib.sha256(f"{seed}:{group}".encode("utf-8")).hexdigest()
        keyed_groups.append((digest, group))
    return [group for _, group in sorted(keyed_groups)]


def assign_groups(rows: Sequence[Dict[str, str]], seed: int) -> Dict[str, str]:
    row_groups = group_keys(rows)
    groups = sorted(set(row_groups))
    ordered_groups = deterministic_order(groups, seed)
    total = len(ordered_groups)
    if total < len(SPLITS):
        raise ValueError(
            f"At least {len(SPLITS)} independent groups are required to create non-empty splits"
        )

    target_train = min(max(1, round(total * 0.70)), total - 2)
    target_validation = min(max(1, round(total * 0.15)), total - target_train - 1)
    target_counts = {
        "train": target_train,
        "validation": target_validation,
        "test": total - target_train - target_validation,
    }

    group_labels = defaultdict(set)
    label_groups = defaultdict(set)
    for row, group in zip(rows, row_groups):
        group_labels[group].add(row["label"])
        label_groups[row["label"]].add(group)

    labels_representable_in_every_split = {
        label for label, label_group_set in label_groups.items()
        if len(label_group_set) >= len(SPLITS)
    }
    assignments = {}
    split_labels = {split: set() for split in SPLITS}
    remaining = set(groups)

    while labels_representable_in_every_split:
        best_group = None
        best_split = None
        best_score = None

        for split in SPLITS:
            missing_labels = labels_representable_in_every_split - split_labels[split]
            if not missing_labels:
                continue
            split_load = sum(assignment == split for assignment in assignments.values())
            load_ratio = split_load / target_counts[split]

            for group in ordered_groups:
                if group not in remaining:
                    continue
                gain = sum(
                    1 / len(label_groups[label])
                    for label in group_labels[group] & missing_labels
                )
                if gain == 0:
                    continue
                score = (gain, -load_ratio)
                if best_score is None or score > best_score:
                    best_group = group
                    best_split = split
                    best_score = score

        if best_group is None or best_split is None:
            break

        assignments[best_group] = best_split
        split_labels[best_split].update(group_labels[best_group])
        remaining.remove(best_group)

    for group in ordered_groups:
        if group not in remaining:
            continue
        split = min(
            SPLITS,
            key=lambda candidate: (
                sum(value == candidate for value in assignments.values())
                / target_counts[candidate],
                SPLITS.index(candidate),
            ),
        )
        assignments[group] = split

    return assignments


def write_csv(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty manifest: {path}")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    summary = defaultdict(Counter)
    for row in rows:
        summary[row["split"]][(row["dataset"], row["label"])] += 1

    output_rows = []
    for split in SPLITS:
        for (dataset, label), count in sorted(summary[split].items()):
            output_rows.append(
                {
                    "split": split,
                    "dataset": dataset,
                    "label": label,
                    "images": str(count),
                }
            )

    if not output_rows:
        raise ValueError("No summary rows were generated")
    write_csv(path, output_rows)


def main() -> None:
    arguments = parse_args()
    rows = read_rows(arguments.input)
    row_groups = group_keys(rows)
    assignments = assign_groups(rows, arguments.seed)

    for row, group in zip(rows, row_groups):
        row["split"] = assignments[group]

    all_labels = {row["label"] for row in rows}
    for split in SPLITS:
        split_labels = {row["label"] for row in rows if row["split"] == split}
        missing_labels = all_labels - split_labels
        if missing_labels:
            missing_text = ", ".join(sorted(missing_labels))
            print(
                f"Warning: {split} split is missing label(s) {missing_text}; "
                "metrics requiring both classes may not be valid"
            )

    output_dir = arguments.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "manifest_all.csv", rows)
    for split in SPLITS:
        write_csv(
            output_dir / f"manifest_{split}.csv",
            [row for row in rows if row["split"] == split],
        )
    write_summary(output_dir / "split_summary.csv", rows)

    groups_by_split = defaultdict(set)
    for row, group in zip(rows, row_groups):
        groups_by_split[row["split"]].add(group)
    if any(groups_by_split[first] & groups_by_split[second] for first in SPLITS for second in SPLITS if first < second):
        raise RuntimeError("Group leakage detected between split manifests")

    print(f"Created manifests for {len(rows)} images and {len(assignments)} identity groups")


if __name__ == "__main__":
    main()
