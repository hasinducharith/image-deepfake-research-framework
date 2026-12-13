import tempfile
import unittest
from pathlib import Path

from audit_dataset_overlap import find_overlaps, read_metadata


class DatasetOverlapTests(unittest.TestCase):
    def test_reports_only_canonical_video_ids_shared_across_datasets(self):
        rows = [
            {
                "dataset": "ffpp",
                "source_video": "source_01",
                "canonical_source_video": "youtube_abc",
                "image_path": "ffpp_1.jpg",
            },
            {
                "dataset": "ffpp",
                "source_video": "source_01",
                "canonical_source_video": "youtube_abc",
                "image_path": "ffpp_2.jpg",
            },
            {
                "dataset": "deeperforensics",
                "source_video": "target_01",
                "canonical_source_video": "youtube_abc",
                "image_path": "df_1.jpg",
            },
            {
                "dataset": "celebdf",
                "source_video": "celeb_01",
                "canonical_source_video": "different_video",
                "image_path": "celeb_1.jpg",
            },
        ]

        report = find_overlaps(rows)

        self.assertEqual(len(report), 1)
        self.assertEqual(report[0]["overlap_type"], "canonical_source_video")
        self.assertEqual(report[0]["overlap_key"], "youtube_abc")
        rows_by_dataset = {
            report[0]["dataset_a"]: report[0]["image_rows_a"],
            report[0]["dataset_b"]: report[0]["image_rows_b"],
        }
        self.assertEqual(rows_by_dataset["ffpp"], "2")
        self.assertEqual(rows_by_dataset["deeperforensics"], "1")

    def test_reports_exact_image_duplicates_when_requested(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_a = root / "image_a.jpg"
            image_b = root / "image_b.jpg"
            image_a.write_bytes(b"same image bytes")
            image_b.write_bytes(b"same image bytes")
            rows = [
                {"dataset": "dataset_a", "image_path": str(image_a)},
                {"dataset": "dataset_b", "image_path": str(image_b)},
            ]

            report = find_overlaps(rows, hash_images=True)

        self.assertEqual(len(report), 1)
        self.assertEqual(report[0]["overlap_type"], "sha256_image")
        self.assertEqual(report[0]["image_rows_a"], "1")
        self.assertEqual(report[0]["image_rows_b"], "1")

    def test_metadata_requires_dataset_and_image_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "metadata.csv"
            path.write_text("dataset\nffpp\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Missing required columns: image_path"):
                read_metadata(path)


if __name__ == "__main__":
    unittest.main()