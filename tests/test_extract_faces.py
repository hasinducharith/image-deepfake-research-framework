import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from extract_faces import extract_row, read_video_rows


class ReadVideoRowsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.video_path = self.root / "video.mp4"
        self.video_path.write_bytes(b"video")
        self.csv_path = self.root / "videos.csv"
        self.row = {
            "video_path": str(self.video_path),
            "label": "0",
            "dataset": "test_dataset",
            "source_video": "video_001",
            "source_identity": "identity_001",
            "manipulation": "real",
        }

    def write_csv(self, row):
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.row.keys())
            writer.writeheader()
            writer.writerow(row)

    def test_reads_valid_video_metadata(self):
        self.write_csv(self.row)

        rows = read_video_rows(self.csv_path)

        self.assertEqual(rows[0]["source_identity"], "identity_001")

    def test_rejects_invalid_label(self):
        self.write_csv({**self.row, "label": "fake"})

        with self.assertRaisesRegex(ValueError, "label must be 0 or 1"):
            read_video_rows(self.csv_path)

    def test_rejects_blank_identity(self):
        self.write_csv({**self.row, "source_identity": " "})

        with self.assertRaisesRegex(ValueError, "source_identity cannot be empty"):
            read_video_rows(self.csv_path)

    def test_rejects_missing_video_file(self):
        missing_path = self.root / "missing.mp4"
        self.write_csv({**self.row, "video_path": str(missing_path)})

        with self.assertRaisesRegex(ValueError, "video_path is not a file"):
            read_video_rows(self.csv_path)

    def test_extract_row_names_include_manipulation_variant(self):
        detector = Mock()
        detector.detectMultiScale.return_value = [(10, 10, 50, 50)]
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        image_paths = []

        def extract_variant(manipulation):
            capture = Mock()
            capture.isOpened.return_value = True
            capture.read.side_effect = [(True, frame), (False, None)]
            row = {
                **self.row,
                "label": "1",
                "manipulation": manipulation,
                "split": "train",
            }
            with patch("extract_faces.cv2.VideoCapture", return_value=capture), patch(
                "extract_faces.cv2.imwrite",
                side_effect=lambda path, *_: image_paths.append(Path(path)) or True,
            ):
                return extract_row(row, detector, self.root / "crops", 1, 224, 16)

        first_records, _, _ = extract_variant("end_to_end")
        second_records, _, _ = extract_variant("end_to_end_level_1")

        self.assertNotEqual(first_records[0]["image_path"], second_records[0]["image_path"])
        self.assertEqual(len(set(image_paths)), 2)
        self.assertEqual(first_records[0]["split"], "train")


if __name__ == "__main__":
    unittest.main()