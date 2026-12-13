import unittest

from prepare_manifest import assign_groups, group_keys


class AssignGroupsTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "source_identity": f"identity_{index}",
                "label": str(index % 2),
            }
            for index in range(12)
        ]

    def test_assignments_are_deterministic(self):
        first = assign_groups(self.rows, seed=42)
        second = assign_groups(self.rows, seed=42)

        self.assertEqual(first, second)
        self.assertEqual(set(first.values()), {"train", "validation", "test"})

    def test_each_split_contains_both_labels_when_feasible(self):
        assignments = assign_groups(self.rows, seed=42)

        for split in ("train", "validation", "test"):
            labels = {
                row["label"]
                for row in self.rows
                if assignments[row["source_identity"]] == split
            }
            self.assertEqual(labels, {"0", "1"})

    def test_all_samples_from_an_identity_stay_together(self):
        rows = self.rows + [
            {"source_identity": "identity_0", "label": "1"},
        ]
        assignments = assign_groups(rows, seed=42)

        self.assertEqual(
            assignments[rows[0]["source_identity"]],
            assignments[rows[-1]["source_identity"]],
        )

    def test_requires_three_identity_groups(self):
        rows = [
            {"source_identity": "identity_0", "label": "0"},
            {"source_identity": "identity_1", "label": "1"},
        ]

        with self.assertRaisesRegex(ValueError, "At least 3 independent groups"):
            assign_groups(rows, seed=42)

    def test_linked_source_and_target_identities_stay_together(self):
        rows = [
            {
                "dataset": "dataset_a",
                "source_identity": "donor_a",
                "target_identity": "target_a",
                "label": "1",
            },
            {
                "dataset": "dataset_a",
                "source_identity": "donor_b",
                "target_identity": "target_a",
                "label": "1",
            },
            {
                "dataset": "dataset_a",
                "source_identity": "target_a",
                "target_identity": "",
                "label": "0",
            },
        ] + [
            {
                "dataset": "dataset_a",
                "source_identity": f"identity_{index}",
                "target_identity": "",
                "label": str(index % 2),
            }
            for index in range(8)
        ]

        groups = group_keys(rows)
        assignments = assign_groups(rows, seed=42)

        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[0], groups[2])
        self.assertEqual(assignments[groups[0]], assignments[groups[1]])
        self.assertEqual(assignments[groups[0]], assignments[groups[2]])

        identity_splits = {}
        for row, group in zip(rows, groups):
            for identity in (row["source_identity"], row["target_identity"]):
                if identity:
                    identity_splits.setdefault(identity, set()).add(assignments[group])
        self.assertTrue(all(len(splits) == 1 for splits in identity_splits.values()))

    def test_samples_from_the_same_source_video_stay_together(self):
        rows = [
            {
                "dataset": "dataset_a",
                "source_video": "shared_video",
                "source_identity": "identity_a",
                "label": "0",
            },
            {
                "dataset": "dataset_a",
                "source_video": "shared_video",
                "source_identity": "identity_b",
                "label": "1",
            },
        ] + [
            {
                "dataset": "dataset_a",
                "source_video": f"video_{index}",
                "source_identity": f"identity_{index}",
                "label": str(index % 2),
            }
            for index in range(8)
        ]

        groups = group_keys(rows)
        assignments = assign_groups(rows, seed=42)

        self.assertEqual(groups[0], groups[1])
        self.assertEqual(assignments[groups[0]], assignments[groups[1]])


if __name__ == "__main__":
    unittest.main()