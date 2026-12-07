import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import orion_completed_core as core


class CompletedOrionTest(unittest.TestCase):
    def row(self):
        return dict(id=core.RID, model='i2imamba', datasets=['orion'], sources=[],
                    evaluations=[dict(id='historical-val', split='val', n=12402,
                                      metrics=dict(psnr=23.40581120892583))],
                    curves={'val/lpips': [[80000, .21907205925105444]]},
                    gallery=[{'label': 'historical preview'}])

    def test_exact_full_test_added_without_changing_validation_or_curves(self):
        before = self.row()
        with tempfile.TemporaryDirectory() as workspace:
            result = core.integrate(workspace, {core.RID: before})
        after = result['run_updates'][core.RID]
        self.assertEqual(after['evaluations'][0], before['evaluations'][0])
        self.assertEqual(after['curves'], before['curves'])
        self.assertEqual(after['gallery'], before['gallery'])
        self.assertEqual(len(before['evaluations']), 1)
        test = after['evaluations'][1]
        self.assertEqual(test['n'], 10952)
        self.assertEqual(test['checkpoint_sha256'], core.CHECKPOINT)
        self.assertEqual(test['manifest_sha256'], core.MANIFEST)
        self.assertFalse(test['partial'])
        self.assertTrue(after['test_evaluation_complete'])
        self.assertNotIn('checkpoint_sha256', after['evaluations'][0])

    def test_repeat_is_exactly_idempotent(self):
        with tempfile.TemporaryDirectory() as workspace:
            first = core.integrate(workspace, {core.RID: self.row()})
            second = core.integrate(workspace, first['run_updates'])
        self.assertEqual(first['run_updates'], second['run_updates'])
        self.assertFalse(second['evaluations'][0]['new_evaluation'])

    def test_previously_published_changed_test_is_rejected(self):
        with tempfile.TemporaryDirectory() as workspace:
            rows = core.integrate(workspace, {core.RID: self.row()})['run_updates']
            rows[core.RID]['evaluations'][1]['metrics']['psnr'] += 1
            with self.assertRaises(ValueError):
                core.integrate(workspace, rows)

    def test_tampered_fixture_is_rejected(self):
        body = json.loads(core.FIXTURE.read_text())
        body['evaluation']['n'] = 16
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tampered.json'
            path.write_text(json.dumps(body))
            with patch.object(core, 'FIXTURE', path):
                with self.assertRaises(ValueError):
                    core.load_packet()

    def test_no_private_paths_or_identifiers_in_public_packet(self):
        text = core.FIXTURE.read_text()
        for marker in ('/Users/', '/home/', '/sofia/', 'vsc20775', 'patient_id', 'case_id'):
            self.assertNotIn(marker, text)


if __name__ == '__main__':
    unittest.main()
