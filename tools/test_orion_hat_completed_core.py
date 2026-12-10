"""Portable, metadata-only controls for the fixed four-run HAT publication."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import orion_hat_completed_core as core


class CompletedOrionHat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet = core.load_packet()

    def rows(self):
        rows = {}
        for rid, approved in self.packet['runs'].items():
            rows[rid] = dict(id=rid, model='hat', datasets=['orion'], task='mif', marker='H&E',
                crop_size=approved['training_crop_size'], sources=[dict(file='historical-source.json')],
                evaluations=copy.deepcopy(approved['historical_evaluations']),
                curves={'val/lpips': [[1000, .9]]}, gallery=[dict(label='historical preview')],
                distributions={'historical': {'unchanged': True}}, configuration={'original': True},
                training_hours=99.5, local_evaluation=dict(cache_backfill=dict(status='complete', processed=232)))
        rows['unrelated'] = dict(id='unrelated', model='unchanged', datasets=['another'],
                                  evaluations=[dict(id='old-other', metrics=dict(psnr=1))])
        return rows

    def integrate(self, rows):
        with tempfile.TemporaryDirectory() as workspace:
            return core.integrate(workspace, rows)

    @staticmethod
    def merged(rows, result):
        merged = copy.deepcopy(rows)
        for rid, metadata in result['run_updates'].items():
            merged[rid].update(copy.deepcopy(metadata))
        for item in result['evaluations']:
            if item['new_evaluation']:
                merged[item['run_id']]['evaluations'].append(copy.deepcopy(item['evaluation']))
        return merged

    def test_exact_eight_full_splits_are_separate_from_metadata_patches(self):
        before = self.rows()
        frozen = copy.deepcopy(before)
        result = self.integrate(before)
        self.assertEqual(before, frozen)
        self.assertEqual(set(result['run_updates']), set(core.RUN_IDS))
        self.assertEqual(len(result['evaluations']), 8)
        for rid, metadata in result['run_updates'].items():
            for key in ('evaluations', 'curves', 'gallery', 'configuration', 'distributions', 'training_hours', 'crop_size'):
                self.assertNotIn(key, metadata)
            self.assertFalse(metadata['execution_active'])
            self.assertEqual(metadata['evaluation_crop_size'], 256)
            self.assertFalse(metadata['all_optional_literature_metrics_complete'])
        for item in result['evaluations']:
            evaluation = item['evaluation']
            self.assertTrue(item['new_evaluation'])
            self.assertEqual(evaluation['n'], {'val': 12402, 'test': 10952}[evaluation['split']])
            self.assertEqual(evaluation['comparison_protocol'], core.PROTOCOL)
            self.assertEqual(set(evaluation['metrics']), {'psnr', 'ssim', 'mae', 'delta_e76', 'lpips'})
            self.assertEqual(evaluation['crop_size'], 256)

    def test_all_old_objects_and_original_training_crop_preserved(self):
        before = self.rows()
        merged = self.merged(before, self.integrate(before))
        self.assertEqual(merged['unrelated'], before['unrelated'])
        for rid in core.RUN_IDS:
            self.assertEqual(merged[rid]['evaluations'][:2], before[rid]['evaluations'])
            for key in ('curves', 'gallery', 'configuration', 'distributions', 'training_hours', 'crop_size'):
                self.assertEqual(merged[rid][key], before[rid][key])
            self.assertEqual(len(merged[rid]['evaluations']), 4)
            self.assertEqual(merged[rid]['local_evaluation']['cache_backfill'],
                             before[rid]['local_evaluation']['cache_backfill'])

    def test_exact_repeat_is_idempotent(self):
        first = self.merged(self.rows(), self.integrate(self.rows()))
        result = self.integrate(first)
        self.assertTrue(all(not row['new_evaluation'] for row in result['evaluations']))
        self.assertEqual(self.merged(first, result), first)

    def test_changed_previously_published_metric_rejected(self):
        rows = self.merged(self.rows(), self.integrate(self.rows()))
        rows[core.RUN_IDS[0]]['evaluations'][-1]['metrics']['psnr'] += 1
        with self.assertRaises(ValueError):
            self.integrate(rows)

    def test_original1024_selection_and_monitor_are_immutable(self):
        for index in (0, 1):
            with self.subTest(index=index):
                rows = self.rows()
                rows[core.RUN_IDS[0]]['evaluations'][index]['metrics']['psnr'] += .1
                with self.assertRaises(ValueError):
                    self.integrate(rows)

    def test_duplicate_existing_result_rejected(self):
        rows = self.merged(self.rows(), self.integrate(self.rows()))
        rows[core.RUN_IDS[0]]['evaluations'].append(copy.deepcopy(rows[core.RUN_IDS[0]]['evaluations'][-1]))
        with self.assertRaises(ValueError):
            self.integrate(rows)

    def test_foreign_model_domain_marker_or_training_crop_rejected(self):
        for key, value in (('model', 'swinir'), ('datasets', ['BCI']), ('task', 'ihc'),
                           ('marker', 'ER'), ('crop_size', 256), ('checkpoint_sha256', '0' * 64)):
            with self.subTest(key=key):
                rows = self.rows()
                rows[core.RUN_IDS[0]][key] = value
                with self.assertRaises(ValueError):
                    self.integrate(rows)

    def test_missing_original_run_rejected(self):
        rows = self.rows()
        rows.pop(core.RUN_IDS[-1])
        with self.assertRaises(ValueError):
            self.integrate(rows)

    def test_tampered_public_fixture_rejected(self):
        packet = copy.deepcopy(self.packet)
        packet['runs'][core.RUN_IDS[0]]['evaluations'][0]['n'] = 16
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tampered.json'
            path.write_text(json.dumps(packet))
            with patch.object(core, 'FIXTURE', path):
                with self.assertRaises(ValueError):
                    core.load_packet()

    def test_private_capture_cannot_bypass_missing_independent_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / core.ROOT
            root.mkdir(parents=True)
            (root / 'completion_capture_20261210T070142Z.private.json').write_text('{}')
            with self.assertRaises(ValueError):
                core.load_packet(tmp)

    def test_same_protocol_has_explicit_precision_and_selection_disclosures(self):
        self.assertIn('box11 SSIM helper', self.packet['source_disclosure'])
        self.assertIn('no new modern adequacy gate', self.packet['training_completion_basis'])
        self.assertEqual(self.packet['metric_asset_context']['runtime_distribution_versions']['lpips'], '0.1.4')
        for row in self.packet['runs'].values():
            self.assertEqual(row['evaluation_crop_size'], 256)
            self.assertIn(row['training_crop_size'], (128, 256))
            for evaluation in row['evaluations']:
                self.assertIn('FP32', evaluation['metric_protocol'])
                self.assertIn('fixed before full VAL and TEST', evaluation['selection'])

    def test_public_fixture_contains_no_private_paths_or_identifiers(self):
        text = core.FIXTURE.read_text()
        for marker in ('/home/', '/Users/', '/sofia/', 'vsc20775', 'patient_id', 'case_id'):
            self.assertNotIn(marker, text)


if __name__ == '__main__':
    unittest.main()
