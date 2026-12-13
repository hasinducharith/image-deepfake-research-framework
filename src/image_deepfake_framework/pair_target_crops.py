#!/usr/bin/env python3
"""Pair real and manipulated target crops on target video and frame index."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from prepare_manifest import group_keys
from train_classifier import read_training_manifest


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def pair_crops(video_rows, real_rows, fake_rows, sample_every=60):
    videos = {}
    real_sources = {}
    for row in video_rows:
        key = (row["target_video_id"], row["label"])
        if not key[0] or key in videos:
            raise ValueError(f"Missing or duplicate video key: {key}")
        videos[key] = row
        if row["label"] == "0":
            if row["source_video"] in real_sources:
                raise ValueError("Duplicate real source video")
            real_sources[row["source_video"]] = key[0]

    indexed = [{}, {}]
    for label, rows in enumerate((real_rows, fake_rows)):
        for row in rows:
            frame = int(row["frame_index"])
            if frame < 0 or frame % sample_every:
                continue
            target = real_sources.get(row["source_video"]) if label == 0 else row["target_video_id"]
            video = videos.get((target, str(label)))
            if video is None or row["label"] != str(label):
                raise ValueError(f"Crop has no matching video: {target}, {label}")
            split = row["split"] if label == 0 else row["reference_split"]
            if split == "val":
                split = "validation"
            if split != video["split"] or row["source_identity"] != video["source_identity"]:
                raise ValueError(f"Crop metadata conflicts with video: {target}, {label}")
            key = (target, frame, row["face_index"])
            if key in indexed[label]:
                raise ValueError(f"Duplicate crop key: {key}, {label}")
            indexed[label][key] = (row, video)

    matched = sorted(indexed[0].keys() & indexed[1].keys())
    combined = []
    for key in matched:
        real_row, real_video = indexed[0][key]
        fake_row, fake_video = indexed[1][key]
        if real_video["split"] != fake_video["split"]:
            raise ValueError(f"Pair crosses splits: {key}")
        for crop, video in ((real_row, real_video), (fake_row, fake_video)):
            result = dict(crop)
            for column in ("dataset", "source_video", "canonical_source_video", "source_identity", "target_identity", "split"):
                result[column] = video[column]
            result["target_video_id"] = key[0]
            result.pop("reference_split", None)
            combined.append(result)

    groups = defaultdict(set)
    for row, group in zip(combined, group_keys(combined)):
        groups[group].add(row["split"])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("Connected video/source-actor group crosses splits")
    counts = Counter((row["split"], row["label"]) for row in combined)
    if any(counts[(split, label)] == 0 for split in ("train", "validation", "test") for label in ("0", "1")):
        raise ValueError("Each split must contain both classes")
    summary = {
        "sample_every": sample_every,
        "matched_pairs": len(matched),
        "matched_targets": len({key[0] for key in matched}),
        "real_unmatched": len(indexed[0].keys() - indexed[1].keys()),
        "fake_unmatched": len(indexed[1].keys() - indexed[0].keys()),
        "connected_groups": len(groups),
        "split_label_counts": {f"{split}_{label}": count for (split, label), count in sorted(counts.items())},
    }
    return combined, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--fake", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--sample-every", type=int, default=60)
    args = parser.parse_args()
    if args.sample_every < 1:
        raise ValueError("sample-every must be positive")
    rows, summary = pair_crops(read_csv(args.videos), read_csv(args.real), read_csv(args.fake), args.sample_every)
    fields = list(dict.fromkeys(column for row in rows for column in row))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    read_training_manifest(args.output)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()