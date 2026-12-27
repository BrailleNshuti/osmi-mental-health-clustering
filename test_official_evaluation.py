"""Synthetic assertions only. No official records or network access in unit tests."""
import unittest
import json
import os
import tempfile
from pathlib import Path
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

    def test_rejects_impossible_metric_domains_and_counts(self):
        changes = [
            (('eligible_employed_rows',), 101),
            (('eligible_employed_rows',), 19),
            (('source_rows',), True),
            (('results', '2', 'silhouette_encoded'), 1.01),
            (('results', '2', 'silhouette_encoded'), -1.01),
            (('results', '2', 'davies_bouldin_encoded'), -0.01),
            (('results', '2', 'shuffled_silhouette'), 5),
            (('results', '2', 'prior_eligibility_augmentation_ari'), -0.5001),
            (('results', '2', 'seed_ari', 'pairs'), 2),
            (('results', '2', 'seed_ari', 'pairs'), 1.5),
            (('results', '2', 'seed_ari', 'min_ari'), 0.95),
            (('results', '2', 'seed_ari', 'mean_ari'), 1.2),
            (('results', '2', 'seed_ari', 'min_ari'), -0.5001),
            (('results', '2', 'silhouette_encoded'), float('nan')),
            (('results', '2', 'subsample_ari'), {'pairs': 4, 'min': 0.1, 'mean': 0.5}),
            (('results', '2', 'subsample_ari'), {'pairs': 0, 'min': 0.1, 'mean': 0.5}),
        ]
        for path, value in changes:
            with self.subTest(path=path, value=value):
                report = self.fixture()
                target = report
                for part in path[:-1]:
                    target = target[part]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    validate_aggregate_output(report)

    def test_valid_boundary_metrics_and_suppressed_models(self):
        report = self.fixture()
        report['results']['2'].update(silhouette_encoded=-1.0, davies_bouldin_encoded=0.0,
                                     prior_eligibility_augmentation_ari=1.0,
                                     subsample_ari={'pairs': 1, 'min': -0.5, 'mean': -0.5})
        validate_aggregate_output(report)
        report['results']['6'] = {'withheld': True}
        validate_aggregate_output(report)

    def authorized(self, csv, out):
        return ['--authorized-local-evaluation', '--csv', str(csv), '--out', str(out)]

    def test_same_input_output_is_refused_without_clobber(self):
        with tempfile.TemporaryDirectory() as temp:
            csv = Path(temp) / 'fictional.csv'
            csv.write_bytes(b'fictional input sentinel')
            with patch('evaluate_official_csv.evaluate', return_value=self.fixture()) as evaluate:
                with self.assertRaises(SystemExit):
                    main(self.authorized(csv, csv))
                evaluate.assert_not_called()
            self.assertEqual(csv.read_bytes(), b'fictional input sentinel')

    def test_hardlink_alias_is_refused_without_clobber(self):
        with tempfile.TemporaryDirectory() as temp:
            csv = Path(temp) / 'fictional.csv'
            alias = Path(temp) / 'report.json'
            csv.write_bytes(b'fictional input sentinel')
            try:
                os.link(csv, alias)
            except OSError as exc:
                self.skipTest(f'Hardlinks unavailable on temporary filesystem: {type(exc).__name__}')
            with patch('evaluate_official_csv.evaluate', return_value=self.fixture()) as evaluate:
                with self.assertRaises(SystemExit):
                    main(self.authorized(csv, alias))
                evaluate.assert_not_called()
            self.assertEqual(csv.read_bytes(), b'fictional input sentinel')
            self.assertEqual(alias.read_bytes(), b'fictional input sentinel')

    def test_source_archive_without_git_refuses_inside_code_output(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / 'source-archive'
            archive.mkdir()
            out = archive / 'fictional-report.json'
            with (patch('evaluate_official_csv.__file__', str(archive / 'evaluate_official_csv.py')),
                  patch('evaluate_official_csv.download_csv', return_value=b'fictional') as download,
                  patch('evaluate_official_csv.evaluate', return_value=self.fixture())):
                with self.assertRaises(SystemExit):
                    main(['--authorized-local-evaluation', '--official-v2', '--out', str(out)])
                download.assert_not_called()
            self.assertFalse(out.exists())

    def test_existing_unrelated_output_is_refused_before_download(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'existing-report.json'
            out.write_bytes(b'existing sentinel')
            with patch('evaluate_official_csv.download_csv', return_value=b'fictional') as download, \
                 patch('evaluate_official_csv.evaluate', return_value=self.fixture()):
                with self.assertRaises(SystemExit):
                    main(['--authorized-local-evaluation', '--official-v2', '--out', str(out)])
                download.assert_not_called()
            self.assertEqual(out.read_bytes(), b'existing sentinel')

    def test_late_created_output_is_not_clobbered(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            csv, out = d / 'fictional.csv', d / 'report.json'
            csv.write_bytes(b'fictional')
            def race(_):
                out.write_bytes(b'late sentinel')
                return self.fixture()
            with patch('evaluate_official_csv.evaluate', side_effect=race):
                with self.assertRaises(SystemExit):
                    main(self.authorized(csv, out))
            self.assertEqual(out.read_bytes(), b'late sentinel')
            self.assertEqual(set(d.iterdir()), {csv, out})

    def test_symlink_alias_refused_without_clobber(self):
        with tempfile.TemporaryDirectory() as temp:
            csv = Path(temp) / 'fictional.csv'
            alias = Path(temp) / 'report.json'
            csv.write_bytes(b'fictional input sentinel')
            try:
                alias.symlink_to(csv)
            except OSError as exc:
                self.skipTest(f'Symlink unavailable: {type(exc).__name__}')
            with patch('evaluate_official_csv.evaluate', return_value=self.fixture()) as evaluate:
                with self.assertRaises(SystemExit):
                    main(self.authorized(csv, alias))
                evaluate.assert_not_called()
            self.assertEqual(csv.read_bytes(), b'fictional input sentinel')
            self.assertTrue(alias.is_symlink())

    def test_failed_publication_removes_only_own_temp_file(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            csv, out = d / 'fictional.csv', d / 'report.json'
            csv.write_bytes(b'fictional')
            with (patch('evaluate_official_csv.evaluate', return_value=self.fixture()),
                  patch('evaluate_official_csv.os.link', side_effect=OSError('synthetic link failure'))):
                with self.assertRaises(SystemExit):
                    main(self.authorized(csv, out))
            self.assertFalse(out.exists())
            self.assertEqual(csv.read_bytes(), b'fictional')
            self.assertEqual(set(d.iterdir()), {csv})

    def test_missing_output_parent_refused_before_download(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'missing-directory' / 'report.json'
            with patch('evaluate_official_csv.download_csv', return_value=b'fictional') as download:
                with self.assertRaises(SystemExit):
                    main(['--authorized-local-evaluation', '--official-v2', '--out', str(out)])
                download.assert_not_called()
            self.assertFalse(out.parent.exists())

    def test_missing_source_refused_before_modeling(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            with patch('evaluate_official_csv.evaluate') as modeling:
                with self.assertRaises(SystemExit):
                    main(self.authorized(d / 'missing.csv', d / 'report.json'))
                modeling.assert_not_called()
            self.assertEqual(list(d.iterdir()), [])

    def test_successful_report_is_complete_new_json(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            csv, out = d / 'fictional.csv', d / 'report.json'
            csv.write_bytes(b'fictional')
            with patch('evaluate_official_csv.evaluate', return_value=self.fixture()):
                main(self.authorized(csv, out))
            expected = json.loads(json.dumps(self.fixture()))
            self.assertEqual(json.loads(out.read_text(encoding='utf-8')), expected)
            self.assertEqual(csv.read_bytes(), b'fictional')
            self.assertEqual(set(d.iterdir()), {csv, out})

    def test_rejects_small_or_zero_population_complement(self):
        for eligible in (97, 100):
            report = self.fixture()
            report['eligible_employed_rows'] = eligible
            with self.subTest(eligible=eligible), self.assertRaisesRegex(ValueError, 'complement'):
                validate_aggregate_output(report)

    def test_evaluator_aborts_small_complement_before_modeling(self):
        import pandas as pd
        from evaluate_official_csv import OSMI_SCHEMA_CANDIDATE, PRIOR, evaluate
        schema = OSMI_SCHEMA_CANDIDATE
        n = 100
        for excluded in (0, 3):
            with self.subTest(excluded=excluded):
                frame = pd.DataFrame({schema.employment: ['No']*(n-excluded)+['Yes']*excluded,
                                      **{col: ['Yes']*n for col in schema.core},
                                      PRIOR: ['Yes']*n})
                with (patch('evaluate_official_csv.parse_checked_csv', return_value=frame),
                      patch('evaluate_official_csv.safe_report') as modeling):
                    with self.assertRaisesRegex(ValueError, 'complement'):
                        evaluate(b'fictional input, parser intentionally replaced')
                    modeling.assert_not_called()

    def test_actual_evaluator_generated_synthetic_aggregate_passes_guard(self):
        import numpy as np
        import pandas as pd
        from threadpoolctl import threadpool_limits
        from evaluate_official_csv import OSMI_SCHEMA_CANDIDATE, PRIOR, evaluate

        schema = OSMI_SCHEMA_CANDIDATE
        rng = np.random.default_rng(42)
        n = 280
        frame = pd.DataFrame({schema.employment: ['No'] * (n-20) + ['Yes'] * 20,
                              **{column: rng.choice(['Yes', 'No'], n) for column in schema.core},
                              PRIOR: rng.choice(['Yes', 'No'], n)})
        with (patch('evaluate_official_csv.parse_checked_csv', return_value=frame),
              threadpool_limits(limits=1)):
            report = evaluate(b'fictional input, parser intentionally replaced')
        validate_aggregate_output(report)
        self.assertEqual(report['eligible_employed_rows'], n-20)
        self.assertTrue(any(not x['withheld'] for x in report['results'].values()))

    def test_rejects_wrong_size_before_checksum_or_parsing(self):
        with (patch('evaluate_official_csv.hashlib.sha256', side_effect=AssertionError('unexpected hash')),
              patch('evaluate_official_csv.csv.reader', side_effect=AssertionError('unexpected parse'))):
            with self.assertRaisesRegex(ValueError, 'Unexpected canonical CSV byte count'):
                parse_checked_csv(b"synthetic fixture only")

    def test_rejects_same_size_wrong_checksum_before_parsing(self):
        fixture = b'x' * 1_104_203  # invented bytes, never official records
        with patch('evaluate_official_csv.csv.reader', side_effect=AssertionError('unexpected parse')):
            with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
                parse_checked_csv(fixture)

    @patch("evaluate_official_csv.download_csv")
    def test_missing_authorization_never_downloads(self, download):
        with self.assertRaises(SystemExit) as exc:
            main(["--official-v2", "--out", "never-written.json"])
        self.assertEqual(exc.exception.code, 2)
        download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
