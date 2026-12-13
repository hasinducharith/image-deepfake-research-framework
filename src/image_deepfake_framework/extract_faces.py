#!/usr/bin/env python3
"""Extract sampled face images and metadata from a normalised video CSV."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2

REQUIRED_COLUMNS = {"video_path", "label", "dataset", "source_video", "source_identity", "manipulation"}
OUTPUT_COLUMNS = [
    "image_path",
    "label",
    "dataset",
    "source_video",
    "canonical_source_video",
    "source_identity",
    "target_identity",
    "manipulation",
    "frame_index",
    "face_index",
    "face_detector",
    "crop_size",
    "split",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--metadata-output", required=True, type=Path)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--min-face-size", type=int, default=64)
    return parser.parse_args()


def read_video_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError("The input video CSV contains no rows")

    for row_number, row in enumerate(rows, start=2):
        for column in REQUIRED_COLUMNS:
            if not row[column] or not row[column].strip():
                raise ValueError(f"Row {row_number}: {column} cannot be empty")
            row[column] = row[column].strip()
        if row["label"] not in {"0", "1"}:
            raise ValueError(f"Row {row_number}: label must be 0 or 1")
        video_path = Path(row["video_path"])
        if not video_path.is_file():
            raise ValueError(f"Row {row_number}: video_path is not a file: {video_path}")

    return rows


def largest_face(faces: Iterable[Tuple[int, int, int, int]]) -> Tuple[int, int, int, int] | None:
    faces = list(faces)
    if not faces:
        return None
    return max(faces, key=lambda face: face[2] * face[3])


def crop_face(frame, face: Tuple[int, int, int, int], image_size: int):
    height, width = frame.shape[:2]
    x, y, face_width, face_height = face
    x = max(0, x)
    y = max(0, y)
    right = min(width, x + face_width)
    bottom = min(height, y + face_height)
    crop = frame[y:bottom, x:right]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)


def extract_row(
    row: Dict[str, str],
    detector,
    output_dir: Path,
    sample_every: int,
    image_size: int,
    min_face_size: int,
) -> Tuple[List[Dict[str, str]], int, int]:
    video_path = Path(row["video_path"])
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return [], 0, 1

    records: List[Dict[str, str]] = []
    frame_index = 0
    sampled_frames = 0
    failed_detections = 0
    dataset_dir = output_dir / row["dataset"] / row["source_identity"]
    dataset_dir.mkdir(parents=True, exist_ok=True)

    while True:
        success, frame = capture.read()
        if not success:
            break
        if frame_index % sample_every != 0:
            frame_index += 1
            continue

        sampled_frames += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(min_face_size, min_face_size),
        )
        face = largest_face(faces)
        if face is None:
            failed_detections += 1
            frame_index += 1
            continue

        crop = crop_face(frame, face, image_size)
        if crop is None:
            failed_detections += 1
            frame_index += 1
            continue

        manipulation = re.sub(r"[^A-Za-z0-9._-]+", "_", row["manipulation"]).strip("._-")
        image_name = f"{manipulation}_{Path(row['source_video']).stem}_frame_{frame_index:06d}.jpg"
        image_path = dataset_dir / image_name
        if not cv2.imwrite(str(image_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            failed_detections += 1
            frame_index += 1
            continue

        records.append(
            {
                "image_path": str(image_path),
                "label": row["label"],
                "dataset": row["dataset"],
                "source_video": row["source_video"],
                "canonical_source_video": (row.get("canonical_source_video") or "").strip(),
                "source_identity": row["source_identity"],
                "target_identity": (row.get("target_identity") or "").strip(),
                "manipulation": row["manipulation"],
                "frame_index": str(frame_index),
                "face_index": "0",
                "face_detector": "opencv-haarcascade-frontalface",
                "crop_size": str(image_size),
                "split": (row.get("split") or "").strip(),
            }
        )
        frame_index += 1

    capture.release()
    return records, sampled_frames, failed_detections


def main() -> None:
    arguments = parse_args()
    if arguments.sample_every < 1 or arguments.image_size < 32 or arguments.min_face_size < 16:
        raise ValueError("Invalid sampling or image-size arguments")

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Could not load face detector: {cascade_path}")

    rows = read_video_rows(arguments.input)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    arguments.metadata_output.parent.mkdir(parents=True, exist_ok=True)

    all_records: List[Dict[str, str]] = []
    total_sampled = 0
    total_failed = 0
    for row in rows:
        records, sampled, failed = extract_row(
            row,
            detector,
            arguments.output_dir,
            arguments.sample_every,
            arguments.image_size,
            arguments.min_face_size,
        )
        all_records.extend(records)
        total_sampled += sampled
        total_failed += failed

    with arguments.metadata_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(all_records)

    print(f"Videos processed: {len(rows)}")
    print(f"Frames sampled: {total_sampled}")
    print(f"Face images written: {len(all_records)}")
    print(f"Detection or write failures: {total_failed}")


if __name__ == "__main__":
    main()
