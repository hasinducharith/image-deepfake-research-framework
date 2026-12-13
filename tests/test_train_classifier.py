import argparse
import csv
import json
import random
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from train_classifier import (
    augment_training_image,
    read_external_test_manifest,
    read_training_manifest,
    select_test_rows,
    train,
)

try:
    import torch
except ModuleNotFoundError:
    torch = None


class TrainingManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.rows = []
        for split, label in (("train", "0"), ("validation", "1"), ("test", "0")):
            image_path = self.root / f"{split}.png"
            image_path.write_bytes(b"test image placeholder")
            self.rows.append(
                {
                    "image_path": str(image_path),
                    "label": label,
                    "dataset": "dataset_a",
                    "source_video": f"video_{split}",
                    "source_identity": f"identity_{split}",
                    "split": split,
                }
            )
        self.manifest_path = self.root / "manifest.csv"

    def write_manifest(self, rows):
        with self.manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def test_reads_complete_manifest_with_existing_image_paths(self):
        self.write_manifest(self.rows)

        rows = read_training_manifest(self.manifest_path)

        self.assertEqual({row["split"] for row in rows}, {"train", "validation", "test"})

    def test_requires_all_splits(self):
        self.write_manifest(self.rows[:2])

        with self.assertRaisesRegex(ValueError, r"Manifest is missing split\(s\): test"):
            read_training_manifest(self.manifest_path)

    def test_rejects_missing_image(self):
        self.rows[0]["image_path"] = str(self.root / "missing.png")
        self.write_manifest(self.rows)

        with self.assertRaisesRegex(ValueError, "image_path is not a file"):
            read_training_manifest(self.manifest_path)

    def test_quality_augmentation_is_reproducible_and_preserves_shape(self):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        image[16:48, 16:48] = 255

        random.seed(17)
        first = augment_training_image(image)
        random.seed(17)
        second = augment_training_image(image)

        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, image.shape)
        self.assertEqual(first.dtype, np.uint8)

    def test_external_manifest_accepts_only_test_rows(self):
        external_row = {
            **self.rows[2],
            "dataset": "dataset_b",
            "split": "test",
        }
        self.write_manifest([external_row])

        rows = read_external_test_manifest(self.manifest_path)

        self.assertEqual(rows[0]["dataset"], "dataset_b")
        self.assertEqual(rows[0]["split"], "test")

    def test_external_manifest_rejects_validation_rows(self):
        external_row = {
            **self.rows[1],
            "dataset": "dataset_b",
        }
        self.write_manifest([external_row])

        with self.assertRaisesRegex(ValueError, "external test split must be test"):
            read_external_test_manifest(self.manifest_path)

    def test_external_rows_must_come_from_a_different_dataset(self):
        external_rows = [{"dataset": "dataset_a"}]

        with self.assertRaisesRegex(ValueError, "different from training"):
            select_test_rows("dataset_a", [self.rows[2]], external_rows)

    def test_external_rows_replace_internal_test_rows(self):
        external_rows = [
            {"dataset": "dataset_b", "split": "test", "image_path": "external.png"}
        ]

        selected_rows = select_test_rows("dataset_a", [self.rows[2]], external_rows)

        self.assertEqual(selected_rows, external_rows)

    @unittest.skipUnless(torch is not None, "Install the training extras for model training")
    def test_cross_dataset_training_scores_only_external_test_manifest(self):
        image_root = self.root / "images"
        image_root.mkdir()
        source_rows = []
        for split, count in (("train", 4), ("validation", 2), ("test", 2)):
            for index in range(count):
                image_path = image_root / f"{split}_{index}.png"
                image = np.full(
                    (64, 64, 3), 32 if index % 2 == 0 else 220, dtype=np.uint8
                )
                cv2.imwrite(str(image_path), image)
                source_rows.append(
                    {
                        "image_path": str(image_path),
                        "label": str(index % 2),
                        "dataset": "dataset_a",
                        "source_video": f"source_{split}_{index}",
                        "source_identity": f"source_identity_{split}_{index}",
                        "split": split,
                    }
                )

        source_manifest = self.root / "source_manifest.csv"
        with source_manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=source_rows[0].keys())
            writer.writeheader()
            writer.writerows(source_rows)

        external_rows = []
        for index in range(2):
            image_path = image_root / f"external_{index}.png"
            image = np.full(
                (64, 64, 3), 220 if index % 2 == 0 else 32, dtype=np.uint8
            )
            cv2.imwrite(str(image_path), image)
            external_rows.append(
                {
                    "image_path": str(image_path),
                    "label": str(index % 2),
                    "dataset": "dataset_b",
                    "source_video": f"external_video_{index}",
                    "source_identity": f"external_identity_{index}",
                    "split": "test",
                }
            )
        external_manifest = self.root / "external_test.csv"
        with external_manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=external_rows[0].keys())
            writer.writeheader()
            writer.writerows(external_rows)

        output_dir = self.root / "cross_dataset_run"
        train(
            argparse.Namespace(
                input=source_manifest,
                external_test_input=external_manifest,
                output_dir=output_dir,
                model="resnet18",
                seed=42,
                epochs=1,
                batch_size=2,
                learning_rate=0.0001,
                patience=1,
                image_size=64,
                num_workers=0,
                pretrained=False,
                augmentation="image_quality",
            )
        )

        with (output_dir / "predictions.csv").open(
            "r", newline="", encoding="utf-8"
        ) as handle:
            predictions = list(csv.DictReader(handle))
        with (output_dir / "run_config.json").open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        self.assertEqual(len(predictions), len(external_rows))
        self.assertEqual({row["test_dataset"] for row in predictions}, {"dataset_b"})
        self.assertEqual(config["external_test_manifest"], str(external_manifest))


if __name__ == "__main__":
    unittest.main()