"""Portable, source-only controls; no model imports, inference, arrays or services."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import orion_histdist_completed_core as core


class CompletedHistDiST(unittest.TestCase):
    def row(self):
        return dict(id=core.RID, model='histdist', datasets=['orion'], marker='H&E', sources=[{'sheet': 'ORION runs', 'row': 51}],
                    evaluations=[dict(id='historical-val', split='val', n=12402, metrics=dict(lpips=.39614489033921574))],
                    curves={'val/lpips': [[2000, .39422332029789686]]}, gallery=[{'label': 'historical preview'}])

    def apply(self, runs, result):
        out = copy.deepcopy(runs)
        for rid, metadata in result['run_updates'].items():
            self.assertNotIn('evaluations', metadata)
            out[rid].update(copy.deepcopy(metadata))
        for row in result['evaluations']:
            evaluation = row['evaluation']
            if not any(e['id'] == evaluation['id'] for e in out[row['run_id']]['evaluations']):
                out[row['run_id']]['evaluations'].append(copy.deepcopy(evaluation))
        return out

    def test_portable_full_test_and_partial_patch_preserve_all_old_science(self):
        runs = {core.RID: self.row()}
        before = copy.deepcopy(runs)
        with tempfile.TemporaryDirectory() as workspace:
            result = core.integrate(workspace, runs)
        self.assertEqual(runs, before)
        self.assertNotIn('evaluations', result['run_updates'][core.RID])
        after = self.apply(runs, result)[core.RID]
        for key in ('curves', 'gallery'):
            self.assertEqual(after[key], before[core.RID][key])
        self.assertEqual(after['evaluations'][0], before[core.RID]['evaluations'][0])
        self.assertNotIn('checkpoint_sha256', after['evaluations'][0])
        test = after['evaluations'][1]
        self.assertEqual(test['n'], 10952)
        self.assertEqual(test['coverage'], {key: 10952 for key in core.METRICS})
        self.assertEqual(test['checkpoint_sha256'], core.CHECKPOINT)
        self.assertEqual(test['manifest_sha256'], core.MANIFEST)
        self.assertEqual(test['comparison_protocol'], 'ORION native256 box11 AlexNet core sums v1')
        self.assertIn('BF16', test['native_execution_profile'])
        self.assertNotIn('checkpoint_qualified', after)

    def test_repeat_is_exactly_idempotent(self):
        runs = {core.RID: self.row()}
        with tempfile.TemporaryDirectory() as workspace:
            result = core.integrate(workspace, runs)
            first = self.apply(runs, result)
            again = core.integrate(workspace, first)
            second = self.apply(first, again)
        self.assertEqual(first, second)
        self.assertFalse(again['evaluations'][0]['new_evaluation'])

    def test_changed_existing_test_is_rejected(self):
        with tempfile.TemporaryDirectory() as workspace:
            runs = {core.RID: self.row()}
            rows = self.apply(runs, core.integrate(workspace, runs))
            rows[core.RID]['evaluations'][-1]['metrics']['psnr'] += 1
            with self.assertRaises(ValueError):
                core.integrate(workspace, rows)

    def test_wrong_run_or_selected_checkpoint_is_rejected(self):
        for change in ({'datasets': ['BCI']}, {'model': 'palette'}, {'marker': 'ER'}, {'checkpoint_sha256': '0' * 64}):
            row = self.row()
            row.update(change)
            with tempfile.TemporaryDirectory() as workspace:
                with self.assertRaises(ValueError):
                    core.integrate(workspace, {core.RID: row})

    def test_altered_fixture_and_subset_are_rejected(self):
        body = json.loads(core.FIXTURE.read_text())
        body['evaluation']['n'] = 8
        with tempfile.TemporaryDirectory() as workspace:
            path = Path(workspace) / 'changed.json'
            path.write_text(json.dumps(body))
            with patch.object(core, 'FIXTURE', path):
                with self.assertRaises(ValueError):
                    core.load_packet()
                with patch.object(core, 'FIXTURE_SHA256', core.sha(path)):
                    with self.assertRaises(ValueError):
                        core.load_packet()

    def test_changed_private_qualification_fails_closed(self):
        with tempfile.TemporaryDirectory() as workspace:
            base = Path(workspace) / core.ROOT
            base.mkdir(parents=True)
            (base / 'qualification_audit.private.json').write_text('{}')
            with self.assertRaises(ValueError):
                core.load_packet(workspace)

    def test_no_private_paths_or_identifiers_or_array_payloads(self):
        text = core.FIXTURE.read_text()
        for marker in ('/Users/', '/home/', '/sofia/', 'vsc20775', '143.129.', 'patient_id', 'case_id', 'target_path'):
            self.assertNotIn(marker, text)
        packet = core.load_packet()
        self.assertFalse(packet['chemical_HE_intensities_as_condition'])
        self.assertFalse(packet['standalone_OS_exit_code_receipt_available'])
        self.assertFalse(packet['optional_metrics_complete'])
        self.assertEqual(len(packet['native_pretrained_assets']), 15)


if __name__ == '__main__':
    unittest.main()
