"""A validity hold cannot change scores or suppress clean pooled endpoints."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import mist_er_scientific_hold as m

SITE = Path(__file__).resolve().parents[1]


class MistERScientificHold(unittest.TestCase):
    def snapshot(self):
        value = json.loads((SITE / 'dist/data/index.json').read_text())
        return value, {r['id']: r for r in value['runs']}

    def test_exact_source_scope_and_branch_counts(self):
        value = m.load_input()
        self.assertEqual(value['scopes'], [{'dataset': 'MIST', 'marker': 'ER'}])
        self.assertEqual(len(value['runs']), 33)
        self.assertEqual(sum(len(r['evaluation_ids']) for r in value['runs'].values()), 56)
        self.assertEqual([value['branch_counts'][s]['reversed'] for s in ('train', 'val', 'test')], [2634, 633, 886])
        self.assertEqual(value['cross_marker_identity_counts']['reversed_branch_target_identical_to_other_marker_A_HE'], 2235)

    def test_whole_historical_objects_are_unchanged_and_only_56_endpoints_held(self):
        data, runs = self.snapshot()
        before = {(r['id'], e['id']): copy.deepcopy(e) for r in runs.values() for e in r['evaluations']}
        public = m.apply(data, runs)
        self.assertEqual(public['affected_run_records'], 33)
        self.assertEqual(public['held_evaluation_records'], 56)
        self.assertEqual(before, {(r['id'], e['id']): e for r in runs.values() for e in r['evaluations']})
        self.assertEqual(sum(m.evaluation_held(r, e) for r in runs.values() for e in r['evaluations']), 56)
        self.assertEqual(sum(bool(e.get('rankable')) for e in before.values()) -
                         sum(m.effective_rankable(r, e) for r in runs.values() for e in r['evaluations']), 56)
        self.assertTrue(all(not m.effective_rankable(r, e) for r in runs.values() for e in r['evaluations']
                            if e['dataset'] == 'MIST' and e['marker'] == 'ER'))

    def test_clean_other_dataset_endpoints_of_pooled_models_remain_eligible(self):
        data, runs = self.snapshot(); m.apply(data, runs)
        clean = [(r, e) for r in runs.values() if r.get('scientific_hold')
                 for e in r['evaluations'] if e['dataset'] == 'IHC4BC']
        self.assertEqual(len(clean), 20)
        self.assertTrue(all(m.effective_rankable(r, e) for r, e in clean))
        self.assertTrue(all(r['training_data_warning'] for r, _ in clean))

    def test_ordinary_other_markers_and_datasets_are_unchanged(self):
        data, runs = self.snapshot(); before = copy.deepcopy(runs); m.apply(data, runs)
        affected = set(m.load_input()['runs'])
        for rid in set(runs) - affected:
            self.assertEqual(before[rid], runs[rid])

    def test_another_training_source_or_modified_metric_cannot_inherit_hold(self):
        for key in ('source', 'metric'):
            data, runs = self.snapshot(); row = runs['breast_marker_native__dclgan_MIST_ER_20261203']
            if key == 'source': row['source_sha256'] = '0' * 64
            else: row['evaluations'][0]['metrics']['lpips'] += 1e-8
            with self.assertRaises(ValueError): m.apply(data, runs)

    def test_repeat_is_exact_and_missing_hold_or_audit_is_rejected(self):
        data, runs = self.snapshot(); m.apply(data, runs); first = copy.deepcopy((data, runs))
        m.apply(data, runs); self.assertEqual(first, (data, runs)); m.validate_public_hold(data, runs)
        runs['unet_MIST_ER'].pop('scientific_hold')
        with self.assertRaises(ValueError): m.validate_public_hold(data, runs)
        m.apply(data, runs); data['mist_er_scientific_hold']['proof_sha256'] = '0' * 64
        with self.assertRaises(ValueError): m.validate_public_hold(data, runs)

    def test_hold_requires_exact_endpoint_scope_and_manifest(self):
        data, runs = self.snapshot(); m.apply(data, runs)
        row = runs['unet_MIST_ER']; evaluation = copy.deepcopy(row['evaluations'][0])
        self.assertTrue(m.evaluation_held(row, evaluation))
        for key, value in (('dataset', 'IHC4BC'), ('marker', 'PR'), ('manifest_sha256', '0' * 64), ('id', 'new-reviewed-lineage')):
            other = copy.deepcopy(evaluation); other[key] = value
            self.assertFalse(m.evaluation_held(row, other))

    def test_csv_keeps_original_rankable_and_metrics_with_separate_effective_column(self):
        from refresh_completed_results import export_results
        data, runs = self.snapshot(); m.apply(data, runs); data['runs'] = list(runs.values())
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp); (dist / 'downloads').mkdir(); export_results(dist, data)
            with (dist / 'downloads/results.csv').open() as stream:
                reader = csv.DictReader(stream); rows = list(reader)
            self.assertEqual(len(rows), sum(len(r['evaluations']) for r in runs.values()))
            self.assertEqual(sum(r['rankable'] == 'True' and r['comparison_rankable'] == 'False' for r in rows), 56)
            held = [r for r in rows if r['scientific_hold_reason']]
            self.assertEqual(len(held), 56)
            self.assertTrue(all(r['dataset'] == 'MIST' and r['marker'] == 'ER' and r['lpips'] for r in held))

    def test_fixture_change_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fixture.json'; path.write_text(m.INPUT.read_text() + ' ')
            with mock.patch.object(m, 'INPUT', path):
                with self.assertRaises(ValueError): m.load_input()

    def test_removing_the_whole_validity_layer_or_an_affected_run_fails_closed(self):
        data, runs = self.snapshot(); m.apply(data, runs)
        data.pop('scientific_holds'); data.pop('mist_er_scientific_hold')
        for run in runs.values(): run.pop('scientific_hold', None)
        with self.assertRaises(ValueError): m.validate_public_hold(data, runs)
        m.apply(data, runs); runs.pop('unet_MIST_ER')
        with self.assertRaises(ValueError): m.validate_public_hold(data, runs)

    def test_a_new_run_cannot_escape_the_original_manifest_hold(self):
        data, runs = self.snapshot()
        extra = copy.deepcopy(runs['unet_MIST_ER']); extra['id'] = 'future_source_reviewed_run'
        extra.pop('scientific_hold', None); extra.pop('training_data_warning', None)
        runs[extra['id']] = extra
        with self.assertRaisesRegex(ValueError, 'Additional MIST ER endpoint'):
            m.apply(data, runs)
        for evaluation in extra['evaluations']:
            evaluation['manifest_sha256'] = 'f' * 64
        m.apply(data, runs)
        self.assertNotIn('scientific_hold', runs[extra['id']])

    def test_atlas_marks_held_only_cells_blocked_and_retains_clean_other_markers(self):
        from build_visual_summary import build
        data, runs = self.snapshot(); m.apply(data, runs); data['runs'] = list(runs.values())
        old = json.loads((SITE / 'dist/data/visual-summary.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp); (dist / 'data').mkdir()
            (dist / 'data/index.json').write_text(json.dumps(data))
            (dist / 'data/runs').symlink_to(SITE / 'dist/data/runs', target_is_directory=True)
            summary = build(dist, Path(tmp), activity_override=(old['activity'], old.get('provenance', [])))
        self.assertEqual(len(summary['scientific_holds'][m.CODE]['affected_run_ids']), 33)
        held_cells = []
        for row in summary['coverage']['rows']:
            for cell in row['cells']:
                if not cell['held_evaluation_records']: continue
                held_cells.append(cell)
                self.assertEqual(cell['dataset'], 'MIST')
                self.assertTrue(cell['scientific_hold_reason'])
                self.assertEqual(cell['reason'], cell['scientific_hold_reason'])
                if cell['evaluated_runs']:
                    self.assertEqual(cell['status'], 'evaluated')
                else:
                    self.assertEqual(cell['status'], 'blocked')
        self.assertTrue(any(cell['status'] == 'blocked' for cell in held_cells))
        self.assertTrue(any(cell['status'] == 'evaluated' for cell in held_cells))
        self.assertEqual(summary['scale']['held_evaluation_records'], 56)


if __name__ == '__main__':
    unittest.main()
