"""Synthetic assertions only. No official records or network access in unit tests."""
import unittest
from unittest.mock import patch
from evaluate_official_csv import ALIASES, SEEDS, FIXED_TEXT, main, parse_checked_csv, validate_aggregate_output


class AggregateSafetyTests(unittest.TestCase):
    def fixture(self):
        return {
            **FIXED_TEXT,
            "source_rows": 100,
            "eligible_employed_rows": 80,
            "mapping_coverage_by_predeclared_feature": {alias: True for alias in ALIASES},
            "versions": {"numpy": "1.2", "pandas": "2.3", "scikit-learn": "1.7"},
            "seeds": SEEDS,
            "minimum_cluster_size": 10,
            "results": {"2": {"withheld": False, "silhouette_encoded": 0.2,
                              "seed_ari": {"pairs": 3, "min_ari": 0.8, "mean_ari": 0.9}}},
            "status": "restricted exploratory baseline, not a validated research finding",
            "prior_eligibility_mapping_complete": True,
        }

    def test_accepts_aggregate_fixture(self):
        validate_aggregate_output(self.fixture())

    def test_rejects_row_labels_and_individual_text_fields(self):
        for key in ("labels", "raw_rows", "answers", "respondents"):
            with self.subTest(key=key):
                report = self.fixture()
                report["results"]["2"][key] = ["synthetic"]
                with self.assertRaises(ValueError):
                    validate_aggregate_output(report)

    def test_rejects_unexpected_counts_and_small_population(self):
        report = self.fixture()
        report["results"]["2"]["cluster_sizes"] = [5, 75]
        with self.assertRaises(ValueError):
            validate_aggregate_output(report)
        report = self.fixture()
        report["eligible_employed_rows"] = 5
        with self.assertRaises(ValueError):
            validate_aggregate_output(report)

    def test_rejects_arbitrary_metadata_text_and_withheld_metrics(self):
        report = self.fixture()
        report["scope"] = "unexpected synthetic respondent text"
        with self.assertRaises(ValueError):
            validate_aggregate_output(report)
        report = self.fixture()
        report["results"]["2"]["withheld"] = True
        with self.assertRaises(ValueError):
            validate_aggregate_output(report)

    def test_rejects_noncanonical_csv_before_parsing(self):
        with self.assertRaises(ValueError):
            parse_checked_csv(b"synthetic fixture only")

    @patch("evaluate_official_csv.download_csv")
    def test_missing_authorization_never_downloads(self, download):
        with self.assertRaises(SystemExit) as exc:
            main(["--official-v2", "--out", "never-written.json"])
        self.assertEqual(exc.exception.code, 2)
        download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
