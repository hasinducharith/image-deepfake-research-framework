#!/usr/bin/env python3
"""Report known cross-dataset source-video and exact-image overlaps."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

REQUIRED_COLUMNS = {"image_path", "dataset"}
REPORT_COLUMNS = [
    "overlap_type",
    "overlap_key",
    "dataset_a",
    "dataset_b",
    "image_rows_a",
    "image_rows_b",
    "source_videos_a",
    "source_videos_b",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--hash-images",
        action="store_true",
        help="Hash image files to find exact cross-dataset duplicates",
    )
    return parser.parse_args()


def read_metadata(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        rows = [dict(row) for row in reader]

    if not rows:
        raise ValueError("The metadata CSV contains no rows")

    for row_number, row in enumerate(rows, start=2):
        for column in REQUIRED_COLUMNS:
            if not (row.get(column) or "").strip():
                raise ValueError(f"Row {row_number}: {column} cannot be empty")
            row[column] = row[column].strip()

    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_overlaps(
    rows: Sequence[Dict[str, str]], hash_images: bool = False
) -> List[Dict[str, str]]:
    groups: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)

    for row_number, row in enumerate(rows, start=2):
        dataset = (row.get("dataset") or "").strip()
        if not dataset:
            raise ValueError(f"Row {row_number}: dataset cannot be empty")

        canonical_video = (row.get("canonical_source_video") or "").strip()
        if canonical_video:
            groups[("canonical_source_video", canonical_video)].append(row)

        if hash_images:
            image_path = Path(row["image_path"])
            if not image_path.is_file():
                raise ValueError(f"Row {row_number}: image_path is not a file: {image_path}")
            groups[("sha256_image", sha256_file(image_path))].append(row)

    report = []
    for (overlap_type, overlap_key), matching_rows in sorted(groups.items()):
        rows_by_dataset: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for row in matching_rows:
            rows_by_dataset[row["dataset"].strip()].append(row)

        for dataset_a, dataset_b in combinations(sorted(rows_by_dataset), 2):
            rows_a = rows_by_dataset[dataset_a]
            rows_b = rows_by_dataset[dataset_b]
            report.append(
                {
                    "overlap_type": overlap_type,
                    "overlap_key": overlap_key,
                    "dataset_a": dataset_a,
                    "dataset_b": dataset_b,
                    "image_rows_a": str(len(rows_a)),
                    "image_rows_b": str(len(rows_b)),
                    "source_videos_a": ";".join(
                        sorted({(row.get("source_video") or "").strip() for row in rows_a} - {""})
                    ),
                    "source_videos_b": ";".join(
                        sorted({(row.get("source_video") or "").strip() for row in rows_b} - {""})
                    ),
                }
            )

    return report


def write_report(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    arguments = parse_args()
    rows = read_metadata(arguments.input)
    report = find_overlaps(rows, hash_images=arguments.hash_images)
    write_report(arguments.output, report)

    if "canonical_source_video" not in rows[0]:
        print("Warning: no canonical_source_video column; source-video ID overlaps were not checked")
    video_overlaps = sum(row["overlap_type"] == "canonical_source_video" for row in report)
    image_overlaps = sum(row["overlap_type"] == "sha256_image" for row in report)
    print(f"Cross-dataset canonical source-video overlaps: {video_overlaps}")
    if arguments.hash_images:
        print(f"Cross-dataset exact image duplicates: {image_overlaps}")
    else:
        print("Exact image hashing skipped; pass --hash-images to enable it")
    print(f"Report written to: {arguments.output}")


if __name__ == "__main__":
    main()