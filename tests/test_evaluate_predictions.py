import tempfile
import unittest
from pathlib import Path

from evaluate_predictions import compute_metrics, evaluate_by_condition, read_predictions


class ComputeMetricsTests(unittest.TestCase):
    def test_known_metrics_for_separable_predictions(self):
        metrics = compute_metrics([0, 0, 1, 1], [0.1, 0.4, 0.8, 0.9], calibration_bins=10)

        self.assertEqual(float(metrics["roc_auc"]), 1.0)
        self.assertEqual(float(metrics["f1_at_threshold"]), 1.0)
        self.assertEqual(float(metrics["balanced_accuracy"]), 1.0)
        self.assertEqual(float(metrics["equal_error_rate"]), 0.0)
        self.assertEqual(float(metrics["brier_score"]), 0.055)
        self.assertEqual(float(metrics["expected_calibration_error"]), 0.2)
        self.assertEqual(float(metrics["mean_confidence_correct"]), 0.8)
        self.assertEqual(float(metrics["high_confidence_error_rate"]), 0.0)

    def test_single_class_condition_leaves_auc_and_eer_blank(self):
        metrics = compute_metrics([0, 0], [0.1, 0.8])

        self.assertEqual(metrics["roc_auc"], "")
        self.assertEqual(metrics["equal_error_rate"], "")
        self.assertEqual(metrics["balanced_accuracy"], "")

    def test_conditions_are_grouped_separately(self):
        rows = [
            {
                "model": "cnn",
                "train_dataset": "A",
                "test_dataset": "B",
                "run_seed": "21",
                "degradation": "clean",
                "degradation_severity": "none",
                "label": "0",
                "probability": "0.1",
                "source_identity": "id_1",
                "target_identity": "id_2",
                "source_video": "vid_1",
            },
            {
                "model": "cnn",
                "train_dataset": "A",
                "test_dataset": "B",
                "run_seed": "21",
                "degradation": "jpeg",
                "degradation_severity": "25",
                "label": "0",
                "probability": "0.8",
                "source_identity": "id_1",
                "target_identity": "id_2",
                "source_video": "vid_1",
            },
        ]

        results = evaluate_by_condition(rows)

        self.assertEqual(len(results), 2)
        self.assertEqual({row["degradation"] for row in results}, {"clean", "jpeg"})
        self.assertTrue(all(row["run_seed"] == "21" for row in results))
        self.assertTrue(all(row["identity_count"] == "2" for row in results))

    def test_repeated_training_seeds_are_not_pooled(self):
        base_row = {
            "model": "cnn",
            "train_dataset": "A",
            "test_dataset": "B",
            "degradation": "clean",
            "degradation_severity": "none",
            "label": "0",
            "probability": "0.1",
        }

        results = evaluate_by_condition(
            [{**base_row, "run_seed": "1"}, {**base_row, "run_seed": "2"}]
        )

        self.assertEqual(len(results), 2)
        self.assertEqual({row["run_seed"] for row in results}, {"1", "2"})

    def test_prediction_reader_rejects_out_of_range_probability(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "predictions.csv"
            path.write_text(
                "model,train_dataset,test_dataset,split,label,probability\n"
                "cnn,A,B,test,0,1.1\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "probability must be finite and in \\[0, 1\\]"):
                read_predictions(path)


if __name__ == "__main__":
    unittest.main()