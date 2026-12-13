#!/usr/bin/env python3
"""Train a transfer-learning face-image classifier from split manifests."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np

from apply_corruptions import CORRUPTIONS, transform_image

REQUIRED_COLUMNS = {
    "image_path",
    "label",
    "dataset",
    "source_video",
    "source_identity",
    "split",
}
PREDICTION_COLUMNS = [
    "model",
    "train_dataset",
    "test_dataset",
    "split",
    "run_seed",
    "sample_id",
    "label",
    "probability",
    "source_identity",
    "target_identity",
    "source_video",
    "degradation",
    "degradation_severity",
    "degradation_seed",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--external-test-input",
        type=Path,
        help="Optional test-only manifest from one external dataset",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--model",
        choices=("efficientnet_b0", "resnet18"),
        default="efficientnet_b0",
    )
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--augmentation",
        choices=("none", "image_quality"),
        default="none",
    )
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def read_training_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        rows = [dict(row) for row in reader]

    if not rows:
        raise ValueError("The input manifest contains no rows")

    for row_number, row in enumerate(rows, start=2):
        if row["split"].strip() not in {"train", "validation", "test"}:
            raise ValueError(f"Row {row_number}: split must be train, validation, or test")
        if row["label"] not in {"0", "1"}:
            raise ValueError(f"Row {row_number}: label must be 0 or 1")
        for column in REQUIRED_COLUMNS - {"label"}:
            if not row[column].strip():
                raise ValueError(f"Row {row_number}: {column} cannot be empty")
            row[column] = row[column].strip()
        if not Path(row["image_path"]).is_file():
            raise ValueError(f"Row {row_number}: image_path is not a file: {row['image_path']}")

    splits = {row["split"] for row in rows}
    missing_splits = {"train", "validation", "test"} - splits
    if missing_splits:
        raise ValueError(f"Manifest is missing split(s): {', '.join(sorted(missing_splits))}")

    return rows


def read_external_test_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        rows = [dict(row) for row in reader]

    if not rows:
        raise ValueError("The external test manifest contains no rows")

    for row_number, row in enumerate(rows, start=2):
        if (row.get("split") or "").strip() != "test":
            raise ValueError(f"Row {row_number}: external test split must be test")
        if row["label"] not in {"0", "1"}:
            raise ValueError(f"Row {row_number}: label must be 0 or 1")
        for column in REQUIRED_COLUMNS - {"label", "split"}:
            if not (row.get(column) or "").strip():
                raise ValueError(f"Row {row_number}: {column} cannot be empty")
            row[column] = row[column].strip()
        if not Path(row["image_path"]).is_file():
            raise ValueError(
                f"Row {row_number}: image_path is not a file: {row['image_path']}"
            )
        row["split"] = "test"

    return rows


def select_test_rows(
    train_dataset: str,
    internal_test_rows: Sequence[Dict[str, str]],
    external_test_rows: Sequence[Dict[str, str]] | None = None,
) -> List[Dict[str, str]]:
    if external_test_rows is None:
        return list(internal_test_rows)
    if not external_test_rows:
        raise ValueError("The external test manifest contains no rows")
    external_datasets = {row["dataset"] for row in external_test_rows}
    if len(external_datasets) != 1:
        raise ValueError("External test rows must come from exactly one dataset")
    if train_dataset in external_datasets:
        raise ValueError("External test rows must come from a dataset different from training")
    return list(external_test_rows)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(torch):
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_classifier(model_name: str, pretrained: bool):
    import torch.nn as nn
    from torchvision import models

    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        return model

    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model

    raise ValueError(f"Unsupported model: {model_name}")


def augment_training_image(image: np.ndarray) -> np.ndarray:
    corruption = random.choice(tuple(CORRUPTIONS))
    severity = random.choice(CORRUPTIONS[corruption])
    return transform_image(image, corruption, severity, random.getrandbits(32))


def make_dataset(
    rows: Sequence[Dict[str, str]], image_size: int, augmentation: str = "none"
):
    import torch
    from torch.utils.data import Dataset

    if augmentation not in {"none", "image_quality"}:
        raise ValueError(f"Unsupported training augmentation: {augmentation}")

    class FaceImageDataset(Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            row = rows[index]
            image = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode image: {row['image_path']}")
            if augmentation == "image_quality":
                image = augment_training_image(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
            image = image.astype(np.float32) / 255.0
            image = (image - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
                [0.229, 0.224, 0.225], dtype=np.float32
            )
            tensor = torch.from_numpy(image.transpose(2, 0, 1).copy())
            label = torch.tensor(float(row["label"]), dtype=torch.float32)
            return tensor, label, index

    return FaceImageDataset()


def predict(model, loader, rows, device, torch):
    model.eval()
    predictions = [None] * len(rows)
    with torch.no_grad():
        for images, _, indexes in loader:
            logits = model(images.to(device)).reshape(-1)
            probabilities = torch.sigmoid(logits).cpu().tolist()
            for index, probability in zip(indexes.tolist(), probabilities):
                predictions[index] = float(probability)
    if any(probability is None for probability in predictions):
        raise RuntimeError("Prediction output is incomplete")
    return predictions


def evaluate_loss(model, loader, criterion, device, torch) -> float:
    model.eval()
    total_loss = 0.0
    sample_count = 0
    with torch.no_grad():
        for images, labels, _ in loader:
            logits = model(images.to(device)).reshape(-1)
            labels = labels.to(device)
            total_loss += float(criterion(logits, labels).item()) * len(labels)
            sample_count += len(labels)
    if sample_count == 0:
        raise ValueError("Cannot evaluate an empty data split")
    return total_loss / sample_count


def write_csv(path: Path, rows: Sequence[Dict[str, str]], fieldnames: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train(arguments: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score
    from torch.utils.data import DataLoader

    if arguments.epochs < 1 or arguments.batch_size < 1 or arguments.patience < 1:
        raise ValueError("epochs, batch-size, and patience must be positive")
    if arguments.learning_rate <= 0 or arguments.image_size < 32 or arguments.num_workers < 0:
        raise ValueError("Invalid learning rate, image size, or worker count")
    augmentation = getattr(arguments, "augmentation", "none")
    if augmentation not in {"none", "image_quality"}:
        raise ValueError(f"Unsupported training augmentation: {augmentation}")

    rows = read_training_manifest(arguments.input)
    train_rows = [row for row in rows if row["split"] == "train"]
    validation_rows = [row for row in rows if row["split"] == "validation"]
    internal_test_rows = [row for row in rows if row["split"] == "test"]
    train_datasets = {row["dataset"] for row in train_rows}
    if len(train_datasets) != 1:
        raise ValueError("Training rows must come from exactly one dataset")
    train_dataset = next(iter(train_datasets))
    if {row["dataset"] for row in validation_rows} != {train_dataset}:
        raise ValueError("Validation rows must come from the training dataset")
    external_test_input = getattr(arguments, "external_test_input", None)
    external_test_rows = (
        read_external_test_manifest(external_test_input)
        if external_test_input
        else None
    )
    test_rows = select_test_rows(train_dataset, internal_test_rows, external_test_rows)

    seed_everything(arguments.seed)
    device = select_device(torch)
    train_data = make_dataset(train_rows, arguments.image_size, augmentation)
    validation_data = make_dataset(validation_rows, arguments.image_size)
    test_data = make_dataset(test_rows, arguments.image_size)
    train_generator = torch.Generator().manual_seed(arguments.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=arguments.batch_size,
        shuffle=True,
        num_workers=arguments.num_workers,
        generator=train_generator,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=arguments.batch_size,
        shuffle=False,
        num_workers=arguments.num_workers,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=arguments.batch_size,
        shuffle=False,
        num_workers=arguments.num_workers,
    )

    model = build_classifier(arguments.model, arguments.pretrained).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=arguments.learning_rate)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = arguments.output_dir / "best_model.pt"
    history_rows = []
    best_validation_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, arguments.epochs + 1):
        model.train()
        total_train_loss = 0.0
        train_count = 0
        for images, labels, _ in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images).reshape(-1)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_train_loss += float(loss.item()) * len(labels)
            train_count += len(labels)

        validation_loss = evaluate_loss(model, validation_loader, criterion, device, torch)
        validation_probabilities = predict(
            model, validation_loader, validation_rows, device, torch
        )
        validation_auc = ""
        validation_labels = [int(row["label"]) for row in validation_rows]
        if len(set(validation_labels)) == 2:
            validation_auc = f"{roc_auc_score(validation_labels, validation_probabilities):.6f}"
        history_rows.append(
            {
                "epoch": str(epoch),
                "train_loss": f"{total_train_loss / train_count:.6f}",
                "validation_loss": f"{validation_loss:.6f}",
                "validation_auc": validation_auc,
            }
        )
        print(
            f"Epoch {epoch}/{arguments.epochs}: "
            f"train_loss={total_train_loss / train_count:.6f} "
            f"validation_loss={validation_loss:.6f} "
            f"validation_auc={validation_auc or 'undefined'}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            torch.save(
                {
                    "model": arguments.model,
                    "state_dict": best_state,
                    "image_size": arguments.image_size,
                    "pretrained": arguments.pretrained,
                    "augmentation": augmentation,
                },
                checkpoint_path,
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= arguments.patience:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    test_probabilities = predict(model, test_loader, test_rows, device, torch)
    predictions = []
    for row, probability in zip(test_rows, test_probabilities):
        predictions.append(
            {
                "model": arguments.model,
                "train_dataset": train_dataset,
                "test_dataset": row["dataset"],
                "split": "test",
                "run_seed": str(arguments.seed),
                "sample_id": row.get("source_image_path") or row["image_path"],
                "label": row["label"],
                "probability": f"{probability:.8f}",
                "source_identity": row["source_identity"],
                "target_identity": row.get("target_identity", ""),
                "source_video": row["source_video"],
                "degradation": row.get("degradation", "clean") or "clean",
                "degradation_severity": row.get("degradation_severity", "none") or "none",
                "degradation_seed": row.get("degradation_seed", ""),
            }
        )

    write_csv(
        arguments.output_dir / "training_history.csv",
        history_rows,
        ["epoch", "train_loss", "validation_loss", "validation_auc"],
    )
    write_csv(arguments.output_dir / "predictions.csv", predictions, PREDICTION_COLUMNS)
    config = vars(arguments).copy()
    config.update(
        {
            "input": str(arguments.input),
            "external_test_input": (
                str(external_test_input) if external_test_input else None
            ),
            "output_dir": str(arguments.output_dir),
            "device": str(device),
            "train_dataset": train_dataset,
            "train_images": len(train_rows),
            "validation_images": len(validation_rows),
            "test_images": len(test_rows),
            "augmentation": augmentation,
            "external_test_manifest": (
                str(external_test_input) if external_test_input else None
            ),
            "checkpoint": str(checkpoint_path),
        }
    )
    with (arguments.output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
        handle.write("\n")

    print(f"Device: {device}")
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Test predictions: {arguments.output_dir / 'predictions.csv'}")


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()