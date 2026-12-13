import unittest

from pair_target_crops import pair_crops


class PairTargetCropsTests(unittest.TestCase):
    def setUp(self):
        self.videos = []
        self.real = []
        self.fake = []
        for target, split in (("001", "train"), ("002", "validation"), ("003", "test")):
            base = {"dataset": "paired", "source_video": f"video_{target}", "canonical_source_video": f"video_{target}", "split": split, "target_video_id": target}
            self.videos.append({**base, "label": "0", "source_identity": f"target_{target}", "target_identity": ""})
            self.videos.append({**base, "label": "1", "source_identity": f"actor_{target}", "target_identity": f"target_{target}"})
            crop = {"image_path": f"{target}.jpg", "frame_index": "60", "face_index": "0"}
            self.real.append({**crop, "label": "0", "source_video": f"video_{target}", "source_identity": f"target_{target}", "split": split})
            self.fake.append({**crop, "label": "1", "source_identity": f"actor_{target}", "target_video_id": target, "reference_split": split})

    def test_exact_matching_and_unmatched_counts(self):
        self.fake.append({**self.fake[0], "frame_index": "120"})
        self.fake.append({**self.fake[0], "frame_index": "10"})
        self.fake[1]["reference_split"] = "val"
        rows, summary = pair_crops(self.videos, self.real, self.fake)
        self.assertEqual(len(rows), 6)
        self.assertEqual(summary["matched_pairs"], 3)
        self.assertEqual(summary["fake_unmatched"], 1)
        self.assertEqual(rows[1]["target_identity"], "target_001")

    def test_duplicate_and_conflicting_split_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate crop key"):
            pair_crops(self.videos, self.real, self.fake + [self.fake[0]])
        self.fake[0]["reference_split"] = "test"
        with self.assertRaisesRegex(ValueError, "conflicts"):
            pair_crops(self.videos, self.real, self.fake)

    def test_shared_actor_across_splits_is_rejected(self):
        self.videos[3]["source_identity"] = self.videos[1]["source_identity"]
        self.fake[1]["source_identity"] = self.fake[0]["source_identity"]
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            pair_crops(self.videos, self.real, self.fake)


if __name__ == "__main__":
    unittest.main()