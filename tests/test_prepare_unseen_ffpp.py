import unittest

from prepare_unseen_ffpp import select_candidates


class SelectCandidatesTests(unittest.TestCase):
    def test_requires_both_video_ids_in_test(self):
        videos = [
            {"target_video_id": "001", "split": "test"},
            {"target_video_id": "002", "split": "test"},
            {"target_video_id": "003", "split": "train"},
        ]
        names = [
            "FaceForensics++_C23/Deepfakes/001_002.mp4",
            "FaceForensics++_C23/Deepfakes/002_003.mp4",
            "FaceForensics++_C23/FaceSwap/001_002.mp4",
        ]
        self.assertEqual(select_candidates(names, videos, "Deepfakes"), [(names[0], "001", "002")])

    def test_rejects_split_conflict(self):
        rows = [{"target_video_id": "001", "split": "test"}, {"target_video_id": "001", "split": "train"}]
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            select_candidates([], rows, "Deepfakes")

    def test_rejects_duplicate_target(self):
        rows = [{"target_video_id": target, "split": "test"} for target in ("001", "002", "003")]
        names = ["FaceForensics++_C23/Deepfakes/001_002.mp4", "FaceForensics++_C23/Deepfakes/001_003.mp4"]
        with self.assertRaisesRegex(ValueError, "Duplicate held-out target"):
            select_candidates(names, rows, "Deepfakes")


if __name__ == "__main__":
    unittest.main()