import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from analysis import (MISSING, UNSURE, NOT_APPLICABLE, OTHER, SYNTHETIC_SCHEMA, response,
    load_reviewed_csv, employed_population, core_features, diagnostic_features,
    label_agreement, safe_crosstab, exploratory_report, compare_k, make_synthetic)


class SchemaTests(unittest.TestCase):
    def manifest(self, path):
        return {'approved': True, 'source': 'fictional test fixture', 'license_review': 'synthetic',
                'privacy_review': 'synthetic', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

    def test_denies_unapproved_path_before_open(self):
        with patch('pathlib.Path.open', side_effect=AssertionError('unexpected input read')):
            with self.assertRaises(PermissionError):
                load_reviewed_csv('unapproved.csv', SYNTHETIC_SCHEMA, {})

    def test_original_duplicate_header_is_never_silently_mangled(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'fixture.csv'
            path.write_text('employment,benefits,benefits,awareness,discussion,comfort,treatment\n', encoding='utf-8')
            with patch('pandas.read_csv', side_effect=AssertionError('unexpected row load')):
                with self.assertRaisesRegex(ValueError, 'duplicate CSV headers'):
                    load_reviewed_csv(path, SYNTHETIC_SCHEMA, self.manifest(path))

    def test_allowlist_excludes_unnecessary_response_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'fictional.csv'
            frame = make_synthetic(n=40).assign(export_row_key='SYNTHETIC-SENTINEL')
            frame.to_csv(path, index=False)
            received = load_reviewed_csv(path, SYNTHETIC_SCHEMA, self.manifest(path))
            self.assertNotIn('export_row_key', received)
            self.assertEqual(len(received), 40)
            mismatch = self.manifest(path); mismatch['sha256'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load_reviewed_csv(path, SYNTHETIC_SCHEMA, mismatch)

    def test_parse_uses_exact_reviewed_bytes_even_if_path_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'fictional.csv'
            original = make_synthetic(n=40).assign(benefits='yes')
            original.to_csv(path, index=False)
            approval = self.manifest(path)
            real_read_csv = pd.read_csv

            def change_path_then_parse(source, *args, **kwargs):
                original.assign(benefits='no').to_csv(path, index=False)
                return real_read_csv(source, *args, **kwargs)

            with patch('pandas.read_csv', side_effect=change_path_then_parse):
                received = load_reviewed_csv(path, SYNTHETIC_SCHEMA, approval)
            self.assertTrue(received['benefits'].eq('yes').all())
            self.assertTrue(real_read_csv(path)['benefits'].eq('no').all())

    def test_missing_unsure_negative_not_applicable_and_other_are_distinct(self):
        self.assertEqual([response(x) for x in [None, 'Not sure', 'No', 'N/A', 'synthetic arbitrary text']],
                         [MISSING, UNSURE, 'NO', NOT_APPLICABLE, OTHER])

    def test_unmapped_core_text_requires_explicit_codebook_review(self):
        frame = make_synthetic()
        frame.loc[:, SYNTHETIC_SCHEMA.core[0]] = 'arbitrary fictional input'
        pop, _ = employed_population(frame, SYNTHETIC_SCHEMA)
        with self.assertRaisesRegex(ValueError, 'Unmapped core response categories'):
            core_features(pop, SYNTHETIC_SCHEMA)

    def test_primary_features_exclude_treatment_demographics_and_branching(self):
        frame = make_synthetic()
        pop, _ = employed_population(frame, SYNTHETIC_SCHEMA)
        X = core_features(pop, SYNTHETIC_SCHEMA)
        extra = diagnostic_features(pop, SYNTHETIC_SCHEMA)
        self.assertEqual(tuple(X.columns), SYNTHETIC_SCHEMA.core)
        self.assertTrue({'age_band','prior_eligible','prior_block_presence'}.issubset(extra.columns))
        self.assertTrue(set(extra['prior_block_presence']) <= {'NONE','PARTIAL','ALL'})


class EvaluationTests(unittest.TestCase):
    def test_ari_compares_membership_not_numeric_labels_or_metric(self):
        self.assertEqual(label_agreement([np.array([0,0,1,1]), np.array([1,1,0,0])])['min_ari'], 1.0)
        self.assertLess(label_agreement([np.array([0,0,1,1]), np.array([0,1,0,1])])['min_ari'], 1.0)

    def test_small_observed_cell_withholds_entire_table(self):
        self.assertEqual(safe_crosstab([0]*9+[1]*11, ['YES']*20, min_cell=10), {'withheld': True})
        retained = safe_crosstab([0]*10+[1]*10, ['YES']*20, min_cell=10)
        self.assertFalse(retained['withheld'])
        self.assertEqual(retained['counts']['0']['YES'], 10)

    def test_k_comparison_returns_only_aggregate_results_and_no_winner(self):
        outcomes = compare_k(make_synthetic(), SYNTHETIC_SCHEMA)
        self.assertEqual([x['k'] for x in outcomes], [2,3,4,5,6])
        self.assertTrue(all('withheld' in x for x in outcomes))
        self.assertTrue(any(not x['withheld'] for x in outcomes))
        self.assertTrue(all('labels' not in x and 'winner' not in x for x in outcomes))

    def test_aggregate_report_with_fixed_synthetic_fixture(self):
        a = exploratory_report(make_synthetic(), SYNTHETIC_SCHEMA)
        b = exploratory_report(make_synthetic(), SYNTHETIC_SCHEMA)
        self.assertEqual(a, b)
        self.assertFalse(a['model_withheld'])
        self.assertIn('not external validation', a['scope'])
        self.assertEqual(a['seed_stability']['pairs'], 3)
        self.assertEqual(a['subsample_stability']['pairs'], 3)
        self.assertIn('prior_block_presence', a['diagnostic_crosstabs'])
        self.assertEqual(set(a['diagnostic_augmentation_ari']), {'demographics_only','branching_only','combined'})
        self.assertIsNotNone(a['prior_eligibility_vs_block_presence'])
        self.assertNotIn('labels', a)
        self.assertNotIn('rows', a)
        self.assertNotIn('SYNTHETIC-SENTINEL', str(a))


if __name__ == '__main__':
    unittest.main()
