#!/usr/bin/env python3
"""Run a trained checkpoint on a test-only image manifest."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

from train_classifier import (
    PREDICTION_COLUMNS,
    build_classifier,
    make_dataset,
    predict,
    select_device,
    write_csv,
)

REQUIRED_COLUMNS = {"image_path", "label", "dataset", "split"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-dataset")
    parser.add_argument("--run-seed", type=int)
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
        if (row.get("split") or "").strip() != "test":
            raise ValueError(f"Row {row_number}: split must be test")
        if row["label"] not in {"0", "1"}:
            raise ValueError(f"Row {row_number}: label must be 0 or 1")
        for column in REQUIRED_COLUMNS - {"label", "split"}:
            if not (row.get(column) or "").strip():
                raise ValueError(f"Row {row_number}: {column} cannot be empty")
            row[column] = row[column].strip()
        if not Path(row["image_path"]).is_file():
            raise ValueError(f"Row {row_number}: image_path is not a file: {row['image_path']}")
        row["split"] = "test"
        row["degradation"] = (row.get("degradation") or "clean").strip() or "clean"
        row["degradation_severity"] = (
            (row.get("degradation_severity") or "none").strip() or "none"
        )
        row["degradation_seed"] = (row.get("degradation_seed") or "").strip()

    return rows


def read_run_config(checkpoint_path: Path) -> Dict[str, object]:
    config_path = checkpoint_path.parent / "run_config.json"
    if not config_path.is_file():
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid run configuration: {config_path}")
    return config


def build_prediction_rows(
    rows: Sequence[Dict[str, str]],
    probabilities: Sequence[float],
    model_name: str,
    train_dataset: str,
    run_seed: int,
) -> List[Dict[str, str]]:
    if len(rows) != len(probabilities):
        raise ValueError("Each test row must have exactly one predicted probability")

    predictions = []
    for row, probability in zip(rows, probabilities):
        predictions.append(
            {
                "model": model_name,
                "train_dataset": train_dataset,
                "test_dataset": row["dataset"],
                "split": "test",
                "run_seed": str(run_seed),
                "sample_id": row.get("source_image_path") or row["image_path"],
                "label": row["label"],
                "probability": f"{probability:.8f}",
                "source_identity": row.get("source_identity", ""),
                "target_identity": row.get("target_identity", ""),
                "source_video": row.get("source_video", ""),
                "degradation": row["degradation"],
                "degradation_severity": row["degradation_severity"],
                "degradation_seed": row["degradation_seed"],
            }
        )
    return predictions


def infer(arguments: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader

    if arguments.batch_size < 1 or arguments.num_workers < 0:
        raise ValueError("batch-size must be positive and num-workers cannot be negative")
    if not arguments.checkpoint.is_file():
        raise ValueError(f"Checkpoint is not a file: {arguments.checkpoint}")

    checkpoint = torch.load(
        arguments.checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, dict) or not {
        "model",
        "state_dict",
        "image_size",
    }.issubset(checkpoint):
        raise ValueError("Checkpoint is missing model, state_dict, or image_size")

    config = read_run_config(arguments.checkpoint)
    train_dataset = arguments.train_dataset or config.get("train_dataset")
    run_seed = arguments.run_seed if arguments.run_seed is not None else config.get("seed")
    if not train_dataset or run_seed is None:
        raise ValueError(
            "Training dataset and run seed must be in run_config.json or passed as arguments"
        )

    rows = read_test_manifest(arguments.input)
    model = build_classifier(str(checkpoint["model"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    device = select_device(torch)
    model = model.to(device)
    dataset = make_dataset(rows, int(checkpoint["image_size"]))
    loader = DataLoader(
        dataset,
        batch_size=arguments.batch_size,
        shuffle=False,
        num_workers=arguments.num_workers,
    )
    probabilities = predict(model, loader, rows, device, torch)
    prediction_rows = build_prediction_rows(
        rows,
        probabilities,
        str(checkpoint["model"]),
        str(train_dataset),
        int(run_seed),
    )
    write_csv(arguments.output, prediction_rows, PREDICTION_COLUMNS)
    print(f"Test images scored: {len(rows)}")
    print(f"Conditions represented: {len({(row['degradation'], row['degradation_severity']) for row in rows})}")
    print(f"Device: {device}")
    print(f"Predictions: {arguments.output}")


def main() -> None:
    infer(parse_args())


if __name__ == "__main__":
    main()