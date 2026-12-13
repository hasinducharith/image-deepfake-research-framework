import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from apply_corruptions import (
    CORRUPTIONS,
    generate_variants,
    read_test_manifest,
    transform_image,
    write_manifest,
)


class ApplyCorruptionsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.image_path = self.root / "test_image.png"
        image = np.zeros((40, 56, 3), dtype=np.uint8)
        image[:, 28:, :] = 255
        cv2.imwrite(str(self.image_path), image)
        self.row = {
            "image_path": str(self.image_path),
            "label": "1",
            "dataset": "test_dataset",
            "split": "test",
            "source_video": "video_001",
        }

    def test_each_corruption_preserves_image_dimensions(self):
        image = cv2.imread(str(self.image_path), cv2.IMREAD_COLOR)

        for corruption, severities in CORRUPTIONS.items():
            for severity in severities:
                with self.subTest(corruption=corruption, severity=severity):
                    transformed = transform_image(image, corruption, severity, seed=10)
                    self.assertEqual(transformed.shape, image.shape)
                    self.assertEqual(transformed.dtype, np.uint8)

    def test_noise_is_deterministic_for_a_fixed_seed(self):
        image = cv2.imread(str(self.image_path), cv2.IMREAD_COLOR)

        first = transform_image(image, "gaussian_noise", 10, seed=42)
        second = transform_image(image, "gaussian_noise", 10, seed=42)

        np.testing.assert_array_equal(first, second)

    def test_generates_clean_and_corrupted_rows_with_seed_metadata(self):
        rows = generate_variants(
            [self.row], self.root / "variants", ["jpeg"], seed=42
        )

        self.assertEqual(len(rows), 1 + len(CORRUPTIONS["jpeg"]))
        self.assertEqual(rows[0]["degradation"], "clean")
        self.assertEqual(rows[0]["image_path"], str(self.image_path))
        self.assertEqual(rows[0]["source_image_path"], str(self.image_path))
        self.assertTrue(all(row["split"] == "test" for row in rows))
        self.assertTrue(all(row["source_image_path"] == str(self.image_path) for row in rows))
        self.assertTrue(all(row["degradation_seed"] for row in rows[1:]))
        self.assertTrue(all(Path(row["image_path"]).is_file() for row in rows[1:]))

        manifest_path = self.root / "variants" / "robustness_manifest.csv"
        write_manifest(manifest_path, rows)
        with manifest_path.open(newline="", encoding="utf-8") as handle:
            saved_rows = list(csv.DictReader(handle))
        self.assertEqual(len(saved_rows), len(rows))

    def test_rejects_non_test_manifest_rows(self):
        manifest_path = self.root / "manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.row.keys())
            writer.writeheader()
            writer.writerow({**self.row, "split": "train"})

        with self.assertRaisesRegex(ValueError, "split must be test"):
            read_test_manifest(manifest_path)


if __name__ == "__main__":
    unittest.main()