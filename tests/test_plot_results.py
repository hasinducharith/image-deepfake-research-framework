import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

from plot_results import generate_figures, read_metrics


class PlotResultsTests(unittest.TestCase):
    def make_rows(self):
        rows = []
        for seed, offset in (("1", 0.0), ("2", 0.02)):
            for test_dataset, base_auc in (("FFPP", 0.98), ("CelebDF", 0.82)):
                rows.append(
                    {
                        "model": "resnet18",
                        "train_dataset": "FFPP",
                        "test_dataset": test_dataset,
                        "run_seed": seed,
                        "degradation": "clean",
                        "degradation_severity": "none",
                        "roc_auc": f"{base_auc + offset:.6f}",
                    }
                )
                for degradation, severities, base_drop in (
                    ("jpeg", ("75", "50", "25"), 0.02),
                    ("resize", ("0.75", "0.5", "0.25"), 0.03),
                    ("blur", ("0.5", "1.0", "2.0"), 0.04),
                    ("gaussian_noise", ("5", "10", "20"), 0.05),
                ):
                    for index, severity in enumerate(severities):
                        rows.append(
                            {
                                "model": "resnet18",
                                "train_dataset": "FFPP",
                                "test_dataset": test_dataset,
                                "run_seed": seed,
                                "degradation": degradation,
                                "degradation_severity": severity,
                                "roc_auc": f"{base_auc + offset - base_drop * (index + 1):.6f}",
                            }
                        )
        return rows

    @unittest.skipUnless(
        sys.version_info >= (3, 10) and importlib.util.find_spec("matplotlib"),
        "Figure rendering requires the Python 3.10+ training environment",
    )
    def test_writes_heatmap_and_degradation_curves(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "figures"
            figures = generate_figures(self.make_rows(), output_dir)

            self.assertEqual(len(figures), 2)
            self.assertTrue((output_dir / "cross_dataset_auc_resnet18.png").is_file())
            self.assertTrue((output_dir / "degradation_auc_resnet18.png").is_file())
            self.assertTrue(all(path.stat().st_size > 1000 for path in figures))

    def test_reader_rejects_invalid_auc_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "metrics.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "model",
                        "train_dataset",
                        "test_dataset",
                        "run_seed",
                        "degradation",
                        "degradation_severity",
                        "roc_auc",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "model": "resnet18",
                        "train_dataset": "A",
                        "test_dataset": "B",
                        "run_seed": "1",
                        "degradation": "clean",
                        "degradation_severity": "none",
                        "roc_auc": "1.5",
                    }
                )

            with self.assertRaisesRegex(ValueError, "roc_auc must be finite and in \\[0, 1\\]"):
                read_metrics(path)


if __name__ == "__main__":
    unittest.main()