"""Fourteen native reference migrations stay status-only until final proof."""
import ast
import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

import reference_breast_status as adapter
import test_recent_breast_status as first
from breast_campaign_results import queue_rows
from native_breast_status import native_digest
from refresh_breast_campaigns import verify_preserved


def fixture(root):
    # Reuse only the prior synthetic receipt builder, leaving the prior module
    # and its real source/review constants unchanged after the context exits.
    with patch.object(first, 'adapter', adapter):
        plan, review, release = first.fixture(root)
    value = adapter.read(plan)
    for task in value['tasks']:
        path = root / 'configs' / Path(task['config']).name; cfg = yaml.safe_load(path.read_text())
        sheaf = task['model'] == 'sheafstain'; batch = 2 if sheaf else 1
        ref = math.ceil(task['full_split_counts']['train'] / 4) // batch
        horizon = (400 if sheaf else 50) * ref
        cfg['train'].update(batch_size=batch, constant_epochs=200 if sheaf else 40,
                            decay_epochs=200 if sheaf else 10, max_steps=horizon,
                            reference_steps_per_epoch=ref)
        cfg['validation']['early_stopping']['warmup_checks'] = math.ceil(horizon / cfg['train']['validate_every'])
        cfg['paired_protocol']['native_schedule_continuation']['minimum']['horizon'] = horizon
        cfg['native_continuation'].update(target_minimum_updates=horizon,
             reference_steps_per_epoch=ref, original_reference_steps_per_epoch=200 if sheaf else 1600,
             reference_correction=True, private_late_feature_probe_required=sheaf,
             parent_capture_sha256=adapter.SHEAF_CAPTURE_SHA256 if sheaf else adapter.STOPPED_CAPTURE_SHA256)
        if sheaf:
            cfg['train']['vfm_fm_start_step'] = 350 * ref
            cfg['model'].update(target_stain='dab', checkpoint='/sofia/projects/2026_059/virtual_staining/models/foundation/uni/pytorch_model.bin',
                                checkpoint_sha256='56ef09b44a25dc5c7eedc55551b3d47bcd17659a7a33837cf9abc9ec4e2ffb40')
            task['pretrained_assets'] = [dict(path=cfg['model']['checkpoint'], sha256=cfg['model']['checkpoint_sha256'])]
            cfg['paired_protocol']['native_asset_sha256'] = {cfg['model']['checkpoint']: cfg['model']['checkpoint_sha256']}
        path.write_text(yaml.safe_dump(cfg)); task.update(config_sha256=adapter.sha(path),
            scientific_config_sha256=native_digest(cfg), native_continuation=cfg['native_continuation'])
    first.write(plan, value)
    proof = adapter.read(review); proof.update(campaign_sha256=adapter.sha(plan), control_review_sha256=adapter.CONTROL_SHA256)
    first.write(review, proof)
    proof = adapter.read(release); proof['campaign_sha256'] = adapter.sha(plan); first.write(release, proof)
    return plan, review, release


def binding(plan, review):
    return patch.multiple(adapter, CAMPAIGN_SHA256=adapter.sha(plan), REVIEW_SHA256=adapter.sha(review))


class ReferenceStatusControls(unittest.TestCase):
    def test_actual_released_fourteen_source_configuration_and_resources(self):
        root = Path(__file__).resolve().parents[2] / 'artifacts/breast_recent_reference_migrations_20261130'
        if not (root / 'deployment/release_receipt.json').exists():
            self.skipTest('Actual release artifacts are local immutable evidence, not a CI fixture')
        rows = adapter.reviewed(root / 'prepared/campaign.json', root / 'independent_source_review.json', root / 'deployment/release_receipt.json')
        self.assertEqual(len(rows), 14)
        self.assertEqual({r['job'] for r in rows.values()}, {f'1690546_{i}' for i in range(14)})

    def test_exact_fourteen_flat_review_control_parent_and_reference_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, review, release = fixture(Path(tmp))
            with binding(plan, review): rows = adapter.reviewed(plan, review, release)
            self.assertEqual(len(rows), 14)
            self.assertEqual(sum(row['task']['model'] == 'sheafstain' for row in rows.values()), 10)
            self.assertEqual(sum(row['task']['model'] == 'm2plgan' for row in rows.values()), 4)
            self.assertEqual(len({row['task'][key]['path'] for row in rows.values()
                                  for key in ['parent_checkpoint', 'parent_selected_checkpoint']}), 28)

    def test_missing_release_quiescence_control_or_exact_resources_rejected(self):
        for field in ['released', 'quiescence', 'control', 'resources', 'jobs']:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                plan, review, release = fixture(Path(tmp)); proof = adapter.read(release)
                if field == 'released': proof.pop('released_utc')
                elif field == 'quiescence': proof['parent_quiescence']['passed'] = False
                elif field == 'resources': proof['actual_held_resource_review'][0]['fields']['ReqTRES'] = 'cpu=96,node=1,gres/gpu=1'
                elif field == 'jobs': proof['task_job_ids'][0] = proof['task_job_ids'][1]
                else:
                    v = adapter.read(review); v['control_review_sha256'] = '0' * 64; first.write(review, v)
                first.write(release, proof)
                with binding(plan, review), self.assertRaises(ValueError): adapter.reviewed(plan, review, release)

    def test_changed_future_phase_or_old_prefix_cannot_pass_even_resealed_metadata(self):
        for change in ['reference', 'late_feature', 'probe', 'old_decay', 'capture', 'parent_sha']:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); plan, review, release = fixture(root); value = adapter.read(plan)
                task = next(t for t in value['tasks'] if t['model'] == 'sheafstain')
                path = root / 'configs' / Path(task['config']).name; cfg = yaml.safe_load(path.read_text())
                if change == 'reference': cfg['train']['reference_steps_per_epoch'] -= 1
                elif change == 'late_feature': cfg['train']['vfm_fm_start_step'] = 70000
                elif change == 'probe': cfg['native_continuation']['private_late_feature_probe_required'] = False
                elif change == 'old_decay': cfg['native_continuation']['parent_step'] = 40200; task['parent_step'] = 40200
                elif change == 'capture': cfg['native_continuation']['parent_capture_sha256'] = '0' * 64
                else: cfg['native_continuation']['parent_checkpoint']['sha256'] = 'invalid'; task['parent_checkpoint']['sha256'] = 'invalid'
                task['native_continuation'] = cfg['native_continuation']; path.write_text(yaml.safe_dump(cfg))
                task['config_sha256'] = adapter.sha(path); task['scientific_config_sha256'] = native_digest(cfg)
                first.write(plan, value)
                for proof_path in (review, release):
                    proof = adapter.read(proof_path); proof['campaign_sha256'] = adapter.sha(plan); first.write(proof_path, proof)
                with binding(plan, review), self.assertRaises(ValueError): adapter.reviewed(plan, review, release)

    def test_no_parent_scores_or_failure_flags_are_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, review, release = fixture(Path(tmp))
            with binding(plan, review): rows = adapter.reviewed(plan, review, release)
            parent = dict(id='retained-parent', state='Failed / needs attention', execution_active=False,
                          execution_phase='failed', evaluations=[dict(id=str(i), rankable=True, metrics={'ssim': .9}) for i in range(666)],
                          gallery=[{'pred': 'original.png'}])
            original = copy.deepcopy(parent); data = {'models': [{'id': m, 'name': m} for m in adapter.MODELS]}
            snapshot = dict(captured_utc='2026-11-30T13:00:00Z', targets=[], queue={'returncode': 0, 'stdout': ''}, accounting={'returncode': 0, 'stdout': ''})
            for rid, row in rows.items():
                task = row['task']
                snapshot['targets'].append(dict(run_dir=task['run_dir'], job_id=row['job'], model=task['model'], dataset=task['dataset'], marker=task['marker'],
                    metadata={'config.yml': {'exists': True, 'sha256': adapter.sha(row['config']), 'text': row['config'].read_text()},
                              'final_evaluation.json': {'data': {'rankable': True, 'fake_score': 999}}}))
                snapshot['queue']['stdout'] += f"{row['job']}|reference|PENDING|0:00|Priority|gres/gpu:4|\n"
            result = adapter.integrate(data, {parent['id']: parent}, snapshot, queue_rows(snapshot), rows)
            self.assertEqual(parent, original)
            self.assertEqual(verify_preserved({(parent['id'], e['id']): e for e in parent['evaluations']}, {'runs': [parent, *result]}), 666)
            self.assertTrue(all(run['evaluations'] == [] and not run['evaluation_complete'] and not run['native_adequacy_verified'] for run in result))
            self.assertTrue(all(run['native_gate_verification_pending'] and run['execution_active'] for run in result))
            self.assertTrue(all(run['late_feature_start_step'] == 350 * run['native_reference_steps_per_epoch']
                                for run in result if run['model'] == 'sheafstain'))
            policy = adapter.admit({'eligible_run_ids': ['retained-parent'], 'status_only_run_ids': []}, rows, review, release)
            self.assertEqual(set(policy['status_only_run_ids']), set(rows))

    def test_new_cli_branch_precedes_full_serialization(self):
        path = Path(__file__).with_name('refresh_breast_campaigns.py'); source = path.read_text(); ast.parse(source)
        self.assertLess(source.index('from reference_breast_status import'), source.index("    full=[]"))
        self.assertIn("'--reference-continuation-'", source)


if __name__ == '__main__': unittest.main()
