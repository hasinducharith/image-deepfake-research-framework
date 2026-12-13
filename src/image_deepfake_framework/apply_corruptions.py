#!/usr/bin/env python3
"""Create paired image-quality variants from a held-out test manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np

CORRUPTIONS = {
    "jpeg": (75, 50, 25),
    "resize": (0.75, 0.5, 0.25),
    "blur": (0.5, 1.0, 2.0),
    "gaussian_noise": (5, 10, 20),
}
REQUIRED_COLUMNS = {"image_path", "split"}
VARIANT_COLUMNS = ["degradation", "degradation_severity", "degradation_seed"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--corruptions",
        nargs="+",
        choices=tuple(CORRUPTIONS),
        default=list(CORRUPTIONS),
    )
    parser.add_argument("--seed", type=int, default=20261025)
    return parser.parse_args()


def read_test_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        rows = [dict(row) for row in reader]

    if not rows:
        raise ValueError("The input test manifest contains no rows")

    for row_number, row in enumerate(rows, start=2):
        if row["split"].strip() != "test":
            raise ValueError(f"Row {row_number}: split must be test")
        if not row["image_path"].strip():
            raise ValueError(f"Row {row_number}: image_path cannot be empty")
        row["image_path"] = row["image_path"].strip()

    return rows


def stable_seed(seed: int, image_path: str, corruption: str, severity: float) -> int:
    seed_text = f"{seed}:{image_path}:{corruption}:{severity}"
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def transform_image(
    image: np.ndarray, corruption: str, severity: float, seed: int
) -> np.ndarray:
    if corruption == "jpeg":
        success, encoded = cv2.imencode(
            ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(severity)]
        )
        if not success:
            raise RuntimeError("Could not encode JPEG corruption")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("Could not decode JPEG corruption")
        return decoded

    if corruption == "resize":
        height, width = image.shape[:2]
        reduced_size = (
            max(1, round(width * severity)),
            max(1, round(height * severity)),
        )
        reduced = cv2.resize(image, reduced_size, interpolation=cv2.INTER_AREA)
        return cv2.resize(reduced, (width, height), interpolation=cv2.INTER_LINEAR)

    if corruption == "blur":
        return cv2.GaussianBlur(image, (0, 0), sigmaX=float(severity))

    if corruption == "gaussian_noise":
        generator = np.random.default_rng(seed)
        noise = generator.normal(0, severity, image.shape)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    raise ValueError(f"Unsupported corruption: {corruption}")


def generate_variants(
    rows: Sequence[Dict[str, str]],
    output_dir: Path,
    corruptions: Sequence[str],
    seed: int,
) -> List[Dict[str, str]]:
    unknown = set(corruptions) - set(CORRUPTIONS)
    if unknown:
        raise ValueError(f"Unsupported corruptions: {', '.join(sorted(unknown))}")

    output_rows = []
    for image_index, row in enumerate(rows):
        source_path = Path(row["image_path"])
        if not source_path.is_file():
            raise ValueError(f"Input image is not a file: {source_path}")
        image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode input image: {source_path}")

        clean_row = dict(row)
        clean_row.update(
            {
                "source_image_path": row.get("source_image_path") or row["image_path"],
                "degradation": "clean",
                "degradation_severity": "none",
                "degradation_seed": "",
            }
        )
        output_rows.append(clean_row)

        for corruption in corruptions:
            for severity in CORRUPTIONS[corruption]:
                variant_seed = stable_seed(seed, row["image_path"], corruption, severity)
                variant = transform_image(image, corruption, severity, variant_seed)
                variant_path = (
                    output_dir
                    / corruption
                    / str(severity)
                    / f"{image_index:08d}_{source_path.stem}.png"
                )
                variant_path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(variant_path), variant):
                    raise RuntimeError(f"Could not write image: {variant_path}")

                variant_row = dict(row)
                variant_row.update(
                    {
                        "image_path": str(variant_path),
                        "source_image_path": row.get("source_image_path") or row["image_path"],
                        "degradation": corruption,
                        "degradation_severity": str(severity),
                        "degradation_seed": str(variant_seed),
                    }
                )
                output_rows.append(variant_row)

    return output_rows


def write_manifest(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys([*rows[0].keys(), *VARIANT_COLUMNS]))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    arguments = parse_args()
    rows = read_test_manifest(arguments.input)
    output_rows = generate_variants(
        rows,
        arguments.output_dir,
        arguments.corruptions,
        arguments.seed,
    )
    write_manifest(arguments.output_dir / "robustness_manifest.csv", output_rows)
    print(f"Test images processed: {len(rows)}")
    print(f"Clean and degraded records written: {len(output_rows)}")
    print(f"Manifest: {arguments.output_dir / 'robustness_manifest.csv'}")


if __name__ == "__main__":
    main()