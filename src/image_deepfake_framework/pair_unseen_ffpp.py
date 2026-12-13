#!/usr/bin/env python3
"""Match unseen FF++ fake crops to real and baseline fake test crops."""

import argparse
import csv
import json
from pathlib import Path

from predict_classifier import read_test_manifest
from train_classifier import write_csv


def pair_unseen(baseline, unseen, videos):
    video_by_target = {row["source_video"]: row for row in videos}
    if len(video_by_target) != len(videos):
        raise ValueError("Duplicate unseen target video")
    indexed = {}
    for row in baseline:
        if row["split"] != "test" or row["label"] not in {"0", "1"}:
            raise ValueError("Baseline must contain only labelled test rows")
        key = (row["source_video"], row["frame_index"], row["face_index"], row["label"])
        if key in indexed:
            raise ValueError(f"Duplicate baseline crop: {key}")
        indexed[key] = row

    seen = set()
    unseen_output = []
    baseline_output = []
    unmatched_fake = 0
    for fake in unseen:
        if fake["split"] != "test" or fake["label"] != "1":
            raise ValueError("Unseen crops must be fake test rows")
        video = video_by_target.get(fake["source_video"])
        if video is None or any(fake[column] != video[column] for column in ("source_identity", "target_identity", "dataset", "split", "manipulation")):
            raise ValueError("Unseen crop conflicts with its video metadata")
        key = (fake["source_video"], fake["frame_index"], fake["face_index"])
        if key in seen:
            raise ValueError(f"Duplicate unseen crop: {key}")
        seen.add(key)
        real = indexed.get((*key, "0"))
        baseline_fake = indexed.get((*key, "1"))
        if real is None or baseline_fake is None:
            unmatched_fake += 1
            continue
        unseen_real = dict(real)
        unseen_real["dataset"] = fake["dataset"]
        unseen_real["source_identity"] = fake["target_identity"]
        unseen_real["target_identity"] = ""
        unseen_output.extend((unseen_real, dict(fake)))
        baseline_output.extend((dict(real), dict(baseline_fake)))
    if not unseen_output:
        raise ValueError("No matched test crops")
    summary = {
        "unseen_crops": len(unseen),
        "unmatched_unseen_crops": unmatched_fake,
        "matched_pairs": len(unseen_output) // 2,
        "matched_target_videos": len({row["source_video"] for row in unseen_output}),
        "selected_videos": len(videos),
    }
    return unseen_output, baseline_output, summary


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--unseen", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--unseen-output", type=Path, required=True)
    parser.add_argument("--baseline-output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    if any(path.exists() for path in (args.unseen_output, args.baseline_output, args.summary)):
        raise FileExistsError("Output files must not already exist")
    unseen, baseline, summary = pair_unseen(read_csv(args.baseline), read_csv(args.unseen), read_csv(args.videos))
    for path, rows in ((args.unseen_output, unseen), (args.baseline_output, baseline)):
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(column for row in rows for column in row))
        write_csv(path, rows, fields)
        read_test_manifest(path)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()