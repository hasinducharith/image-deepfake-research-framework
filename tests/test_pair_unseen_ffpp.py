import unittest

from pair_unseen_ffpp import pair_unseen


class PairUnseenTests(unittest.TestCase):
    def setUp(self):
        self.video = {"source_video": "FFPP_C23_001", "source_identity": "video_002", "target_identity": "video_001", "dataset": "unseen", "split": "test", "manipulation": "Deepfakes"}
        self.fake = {**self.video, "label": "1", "frame_index": "60", "face_index": "0", "image_path": "unseen.jpg"}
        crop = {"source_video": "FFPP_C23_001", "frame_index": "60", "face_index": "0", "split": "test", "dataset": "baseline", "source_identity": "actor", "target_identity": "", "image_path": "baseline.jpg"}
        self.real = {**crop, "label": "0"}
        self.baseline_fake = {**crop, "label": "1"}

    def test_pairs_same_target_and_frame(self):
        unseen, baseline, summary = pair_unseen([self.real, self.baseline_fake], [self.fake, {**self.fake, "frame_index": "120"}], [self.video])
        self.assertEqual(len(unseen), 2)
        self.assertEqual(len(baseline), 2)
        self.assertEqual(summary["unmatched_unseen_crops"], 1)
        self.assertEqual(unseen[0]["source_identity"], "video_001")

    def test_rejects_wrong_split_and_metadata(self):
        with self.assertRaisesRegex(ValueError, "fake test rows"):
            pair_unseen([self.real, self.baseline_fake], [{**self.fake, "split": "train"}], [self.video])
        with self.assertRaisesRegex(ValueError, "conflicts"):
            pair_unseen([self.real, self.baseline_fake], [{**self.fake, "source_identity": "wrong"}], [self.video])


if __name__ == "__main__":
    unittest.main()