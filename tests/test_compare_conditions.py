import unittest

from compare_conditions import compare_conditions
from compare_interventions import compare_all_interventions, compare_interventions


class CompareConditionsTests(unittest.TestCase):
    def make_rows(self):
        rows = []
        values = (
            ("id_1", "video_1", 0, 0.05, 0.20),
            ("id_1", "video_1", 1, 0.60, 0.70),
            ("id_2", "video_2", 0, 0.20, 0.65),
            ("id_2", "video_2", 1, 0.80, 0.35),
            ("id_3", "video_3", 0, 0.25, 0.60),
            ("id_3", "video_3", 1, 0.75, 0.40),
            ("id_4", "video_4", 0, 0.30, 0.55),
            ("id_4", "video_4", 1, 0.70, 0.45),
        )
        for index, (identity, video, label, clean_probability, degraded_probability) in enumerate(values):
            base = {
                "model": "resnet18",
                "train_dataset": "dataset_a",
                "test_dataset": "dataset_b",
                "run_seed": "7",
                "sample_id": f"sample_{index}",
                "label": str(label),
                "source_identity": identity,
                "source_video": video,
                "target_identity": "",
                "split": "test",
            }
            rows.append(
                {
                    **base,
                    "probability": str(clean_probability),
                    "degradation": "clean",
                    "degradation_severity": "none",
                }
            )
            rows.append(
                {
                    **base,
                    "probability": str(degraded_probability),
                    "degradation": "jpeg",
                    "degradation_severity": "25",
                }
            )
        return rows

    def test_paired_bootstrap_is_deterministic_and_reports_metric_deltas(self):
        rows = self.make_rows()

        first = compare_conditions(rows, bootstrap_samples=100, seed=42)
        second = compare_conditions(rows, bootstrap_samples=100, seed=42)

        self.assertEqual(first, second)
        auc = next(row for row in first if row["metric"] == "roc_auc")
        self.assertEqual(auc["clean_value"], "1.000000")
        self.assertLess(float(auc["delta_degraded_minus_clean"]), 0)
        self.assertEqual(auc["matched_images"], "8")
        self.assertEqual(auc["identity_groups"], "4")
        self.assertTrue(auc["ci_lower"])
        self.assertTrue(auc["ci_upper"])

    def test_unmatched_images_are_reported_and_not_paired(self):
        rows = self.make_rows()
        rows = [row for row in rows if row["sample_id"] != "sample_0" or row["degradation"] == "clean"]

        comparisons = compare_conditions(rows, bootstrap_samples=50, seed=2)

        auc = next(row for row in comparisons if row["metric"] == "roc_auc")
        self.assertEqual(auc["matched_images"], "7")
        self.assertEqual(auc["unmatched_clean_images"], "1")
        self.assertEqual(auc["unmatched_degraded_images"], "0")

    def test_rejects_duplicate_sample_condition_pair(self):
        rows = self.make_rows()
        duplicate = dict(rows[0])
        rows.append(duplicate)

        with self.assertRaisesRegex(ValueError, "Duplicate sample_id in clean predictions"):
            compare_conditions(rows, bootstrap_samples=10)

    def test_rejects_label_mismatch_in_a_pair(self):
        rows = self.make_rows()
        degraded = next(row for row in rows if row["degradation"] == "jpeg")
        degraded["label"] = "1" if degraded["label"] == "0" else "0"

        with self.assertRaisesRegex(ValueError, "Labels differ between clean and jpeg"):
            compare_conditions(rows, bootstrap_samples=10)

    def test_leaves_ci_blank_when_only_one_identity_group_is_available(self):
        rows = self.make_rows()
        for row in rows:
            row["source_identity"] = "one_identity"
            row["source_video"] = "one_video"

        comparisons = compare_conditions(rows, bootstrap_samples=50, seed=2)

        auc = next(row for row in comparisons if row["metric"] == "roc_auc")
        self.assertEqual(auc["identity_groups"], "1")
        self.assertEqual(auc["ci_lower"], "")
        self.assertEqual(auc["ci_upper"], "")

    def test_intervention_compares_identical_condition_and_groups(self):
        rows = self.make_rows()
        baseline = [{**row, "degradation": "gaussian_noise", "degradation_severity": "20", "degradation_seed": "5"} for row in rows if row["degradation"] == "clean"]
        augmented = [{**row, "degradation": "gaussian_noise", "degradation_severity": "20", "degradation_seed": "5"} for row in rows if row["degradation"] == "jpeg"]
        result = compare_interventions(baseline, augmented, "gaussian_noise", "20", bootstrap_samples=20, seed=42)
        auc = next(row for row in result if row["metric"] == "roc_auc")
        self.assertEqual(auc["baseline_value"], "1.000000")
        self.assertLess(float(auc["delta_augmented_minus_baseline"]), 0)
        self.assertEqual(auc["matched_images"], "8")
        self.assertEqual(auc["connected_groups"], "4")

    def test_intervention_rejects_mismatched_images_or_metadata(self):
        rows = self.make_rows()
        baseline = [row for row in rows if row["degradation"] == "clean"]
        augmented = [dict(row) for row in baseline]
        with self.assertRaisesRegex(ValueError, "same non-empty image set"):
            compare_interventions(baseline, augmented[:-1], "clean", "none", bootstrap_samples=10)
        augmented[0]["source_video"] = "different"
        with self.assertRaisesRegex(ValueError, "Conflicting metadata"):
            compare_interventions(baseline, augmented, "clean", "none", bootstrap_samples=10)

    def test_all_interventions_compares_every_condition(self):
        rows = self.make_rows()
        baseline = [{**row, "degradation": "clean", "degradation_severity": "none", "degradation_seed": "5"} for row in rows if row["degradation"] == "clean"]
        augmented = [{**row, "degradation_seed": "5"} for row in rows if row["degradation"] == "clean"]
        augmented += [{**row, "degradation": "gaussian_noise", "degradation_severity": "20", "degradation_seed": "5"} for row in rows if row["degradation"] == "jpeg"]
        results = compare_all_interventions(baseline + [{**row, "degradation": "gaussian_noise", "degradation_severity": "20", "degradation_seed": "5"} for row in baseline], augmented, bootstrap_samples=20, seed=42)
        conditions = {(row["test_degradation"], row["test_severity"]) for row in results}
        self.assertEqual(conditions, {("clean", "none"), ("gaussian_noise", "20")})
        self.assertEqual(len(results), 14)


if __name__ == "__main__":
    unittest.main()