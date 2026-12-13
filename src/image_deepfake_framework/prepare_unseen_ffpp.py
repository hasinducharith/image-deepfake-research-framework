#!/usr/bin/env python3
"""Stage FF++ manipulated clips whose target and source videos are held out."""

import argparse
import csv
import re
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def select_candidates(names, video_rows, method):
    split_by_target = {}
    for row in video_rows:
        target = row["target_video_id"]
        split = row["split"]
        if target in split_by_target and split_by_target[target] != split:
            raise ValueError(f"Video ID crosses splits: {target}")
        split_by_target[target] = split
    held_out = {target for target, split in split_by_target.items() if split == "test"}
    candidates = []
    seen_targets = set()
    for name in sorted(names):
        path = PurePosixPath(name)
        match = re.fullmatch(r"(\d{3})_(\d{3})\.mp4", path.name)
        if len(path.parts) != 3 or path.parts[:2] != ("FaceForensics++_C23", method) or not match:
            continue
        target, source = match.groups()
        if target not in held_out or source not in held_out:
            continue
        if target in seen_targets:
            raise ValueError(f"Duplicate held-out target: {target}")
        seen_targets.add(target)
        candidates.append((name, target, source))
    if not candidates:
        raise ValueError("No eligible held-out videos found")
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    parser.add_argument("--method", choices=("Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"), default="Deepfakes")
    args = parser.parse_args()
    if args.output_dir.exists() or args.metadata_output.exists():
        raise FileExistsError("Output directory and metadata must not already exist")
    with args.videos.open(newline="", encoding="utf-8") as handle:
        video_rows = list(csv.DictReader(handle))
    with ZipFile(args.archive) as archive:
        candidates = select_candidates(archive.namelist(), video_rows, args.method)
        args.output_dir.mkdir(parents=True)
        rows = []
        for name, target, source in candidates:
            output_path = args.output_dir / PurePosixPath(name).name
            with archive.open(name) as source_file, output_path.open("xb") as output_file:
                shutil.copyfileobj(source_file, output_file)
            rows.append({
                "video_path": str(output_path),
                "label": "1",
                "dataset": f"FFPP-C23-{args.method}-unseen",
                "source_video": f"FFPP_C23_{target}",
                "canonical_source_video": f"FFPP_C23_{target}",
                "source_identity": f"FFPP_C23_video_{source}",
                "target_identity": f"FFPP_C23_video_{target}",
                "manipulation": args.method,
                "split": "test",
                "target_video_id": target,
                "source_video_id": source,
            })
    args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
    with args.metadata_output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Held-out {args.method} videos staged: {len(rows)}")
    print(f"Metadata: {args.metadata_output}")


if __name__ == "__main__":
    main()