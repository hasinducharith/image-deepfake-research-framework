import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from evaluate_predictions import read_predictions
from predict_classifier import infer
from predict_classifier import build_prediction_rows, read_test_manifest

try:
    import torch
except ModuleNotFoundError:
    torch = None


class TestPredictionManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.image_path = self.root / "variant.png"
        self.image_path.write_bytes(b"test image placeholder")
        self.row = {
            "image_path": str(self.image_path),
            "label": "1",
            "dataset": "external_dataset",
            "split": "test",
            "source_video": "target_001",
            "source_identity": "identity_001",
            "target_identity": "identity_002",
            "degradation": "gaussian_noise",
            "degradation_severity": "10",
            "degradation_seed": "12345",
        }

    def write_manifest(self, row):
        path = self.root / "test_manifest.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=row.keys())
            writer.writeheader()
            writer.writerow(row)
        return path

    def test_reads_only_test_rows_and_keeps_degradation_metadata(self):
        rows = read_test_manifest(self.write_manifest(self.row))

        self.assertEqual(rows[0]["degradation"], "gaussian_noise")
        self.assertEqual(rows[0]["degradation_seed"], "12345")

    def test_rejects_non_test_rows(self):
        with self.assertRaisesRegex(ValueError, "split must be test"):
            read_test_manifest(self.write_manifest({**self.row, "split": "train"}))

    def test_prediction_rows_match_evaluator_contract(self):
        predictions = build_prediction_rows(
            [self.row], [0.875], "resnet18", "FaceForensics++", 42
        )

        self.assertEqual(predictions[0]["probability"], "0.87500000")
        self.assertEqual(predictions[0]["train_dataset"], "FaceForensics++")
        self.assertEqual(predictions[0]["test_dataset"], "external_dataset")
        self.assertEqual(predictions[0]["sample_id"], str(self.image_path))
        self.assertEqual(predictions[0]["degradation_seed"], "12345")
        self.assertEqual(predictions[0]["split"], "test")

    @unittest.skipUnless(torch is not None, "Install the training extras for checkpoint inference")
    def test_checkpoint_inference_scores_corruption_manifest(self):
        from train_classifier import build_classifier

        run_dir = self.root / "run"
        run_dir.mkdir()
        model = build_classifier("resnet18", pretrained=False)
        checkpoint_path = run_dir / "best_model.pt"
        torch.save(
            {
                "model": "resnet18",
                "state_dict": model.state_dict(),
                "image_size": 64,
                "pretrained": False,
            },
            checkpoint_path,
        )
        (run_dir / "run_config.json").write_text(
            json.dumps({"train_dataset": "training_dataset", "seed": 42}),
            encoding="utf-8",
        )

        clean_path = self.root / "clean.png"
        corrupted_path = self.root / "corrupted.png"
        image = np.full((64, 64, 3), 127, dtype=np.uint8)
        cv2.imwrite(str(clean_path), image)
        cv2.imwrite(str(corrupted_path), 255 - image)
        manifest_rows = [
            {**self.row, "image_path": str(clean_path), "degradation": "clean", "degradation_severity": "none", "degradation_seed": ""},
            {**self.row, "image_path": str(corrupted_path), "degradation": "jpeg", "degradation_severity": "25", "degradation_seed": "12345"},
        ]
        manifest_path = self.write_manifest(manifest_rows[0])
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=manifest_rows[0].keys())
            writer.writeheader()
            writer.writerows(manifest_rows)
        output_path = self.root / "predictions.csv"

        infer(
            argparse.Namespace(
                checkpoint=checkpoint_path,
                input=manifest_path,
                output=output_path,
                batch_size=2,
                num_workers=0,
                train_dataset=None,
                run_seed=None,
            )
        )

        predictions = read_predictions(output_path)
        self.assertEqual(len(predictions), 2)
        self.assertEqual({row["degradation"] for row in predictions}, {"clean", "jpeg"})
        jpeg_prediction = next(row for row in predictions if row["degradation"] == "jpeg")
        self.assertEqual(jpeg_prediction["degradation_seed"], "12345")
        self.assertEqual(jpeg_prediction["train_dataset"], "training_dataset")


if __name__ == "__main__":
    unittest.main()