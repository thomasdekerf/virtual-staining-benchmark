"""Status-only native continuation boundaries; no export, scores or SSH."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

import recent_breast_status as adapter
from breast_campaign_results import queue_rows
from native_breast_status import native_digest
from refresh_breast_campaigns import verify_preserved

COUNTS = {
    ('BCI', 'HER2'): (3311, 585, 977), ('HER2Match', 'HER2'): (11610, 3582, 5980),
    ('MIST', 'HER2'): (3841, 901, 900), ('MIST', 'ER'): (3268, 785, 1100),
    ('MIST', 'PR'): (3735, 704, 700), ('MIST', 'Ki67'): (3661, 600, 1100),
    ('IHC4BC', 'HER2'): (15434, 3491, 1804), ('IHC4BC', 'ER'): (18663, 3685, 3786),
    ('IHC4BC', 'PR'): (16756, 4335, 3880), ('IHC4BC', 'Ki67'): (15424, 2439, 2805),
}


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def fixture(root):
    """Synthetic receipt, with the exact real reviewed configuration structure."""
    configs = root / 'configs'; configs.mkdir()
    tasks = []; resources = []; jobs = []
    for index, (model, dataset, marker) in enumerate(sorted(adapter.TASKS)):
        ident = f'{model}_{dataset}_{marker}'; job = f'900000_{index}'; jobs.append(job)
        counts = dict(zip(('train', 'val', 'test'), COUNTS[dataset, marker]))
        reference = math.ceil(counts['train'] / 4)
        horizon = 250000 if model == 'pixrestore' else 50 * reference
        manifest = {s: 'a' * 64 for s in counts}
        parent = '/sofia/projects/2026_059/virtual_staining/original_fixture/runs/' + ident
        def checkpoint(name):
            return dict(path=parent + '/' + name, sha256='b' * 64,
                        identity=dict(inode=123 + index, bytes=4096, mtime_ns=1, ctime_ns=1,
                                      nlink=1, device=44, allocated_bytes=4096))
        native = dict(schema='recent_native_breast_continuation_v1', target_minimum_updates=horizon,
                      parent_checkpoint=checkpoint('last.pt'), parent_selected_checkpoint=checkpoint('best.pt'),
                      parent_step=10000, parent_best_step=4000, parent_run_dir=parent,
                      reference_steps_per_epoch=reference, original_reference_steps_per_epoch=reference,
                      legacy_rng_boundary_disclosed=False, historical_rng_trajectory_reconstructed=True,
                      old_parent_files_readonly=True, gate_weights_never_initialize_production=True)
        minimum = dict(kind='updates', horizon=horizon, patience=8,
                       guard_field='warmup_steps' if model == 'pixrestore' else 'warmup_checks')
        train = dict(max_steps=horizon, until_plateau=True, lr=.0001 if model == 'pixrestore' else .0002,
                     batch_size=4 if model == 'pixrestore' else 1, validate_every=2000, max_seconds=10800,
                     optimizer='adamw' if model == 'pixrestore' else 'adam',
                     betas=[.9, .95] if model == 'pixrestore' else [.5, .999],
                     schedule='constant' if model == 'pixrestore' else 'native_epoch_linear',
                     reference_steps_per_epoch=reference, constant_epochs=40, decay_epochs=10)
        if model == 'pixrestore': train['weight_decay'] = .01
        else: train['min_lr_ratio'] = .05
        cfg = dict(seed=42, model={'name': model}, train=train,
                   data=dict(datasets=[dataset], marker=marker, crop_size=256, unpaired=False),
                   validation=dict(weights='ema' if model == 'pixrestore' else 'online',
                                   early_stopping=dict(enabled=True, patience=8, warmup_steps=250001 if model == 'pixrestore' else 10000,
                                                       warmup_checks=math.ceil(horizon / 2000))),
                   ema=dict(enabled=model == 'pixrestore', decay=.9999),
                   breast_protocol=dict(split_counts=counts, manifest_sha256=manifest),
                   paired_protocol=dict(split_counts=counts, manifest_sha256=manifest,
                                        canonical_source_fingerprint=adapter.SOURCE_SHA256, native_asset_sha256={},
                                        native_schedule_continuation={'minimum': minimum}), native_continuation=native)
        config = configs / (ident + '.yml'); config.write_text(yaml.safe_dump(cfg))
        tasks.append(dict(index=index, id=ident, model=model, dataset=dataset, marker=marker,
                          source_sha256=adapter.SOURCE_SHA256, per_task_gpus=4, code_dir=adapter.ROOT + '/code',
                          config=adapter.ROOT + '/configs/' + config.name, config_sha256=adapter.sha(config),
                          scientific_config_sha256=native_digest(cfg), run_dir=adapter.ROOT + '/runs/' + ident,
                          smoke_run=adapter.ROOT + '/technical_gates/' + ident, full_split_counts=counts,
                          expected_counts=counts, manifest_sha256=manifest, pretrained_assets=[], fresh_from_scratch=False,
                          native_continuation=native, parent_checkpoint=native['parent_checkpoint'],
                          parent_selected_checkpoint=native['parent_selected_checkpoint'], parent_step=10000,
                          parent_best_step=4000, parent_run_dir=parent,
                          public_run_id='recent_native_continuation__' + ident + '_20261130',
                          parent_public_run_id='architecture__' + ident + '_20261129'))
        resources.append(dict(job=job, task=ident, fields=dict(NumCPUs='96', **{'CPUs/Task': '96'},
                          Command=adapter.ROOT + '/train.slurm', WorkDir=adapter.ROOT, ArrayTaskId=str(index),
                          Requeue='1', MinMemoryCPU='7712M', NumTasks='1', NumNodes='1-1', TimeLimit='04:00:00',
                          ReqTRES='cpu=96,mem=723G,node=1,gres/gpu=4')))
    plan = root / 'campaign.json'; review = root / 'review.json'; release = root / 'release.json'
    write(plan, dict(tasks=tasks, source_sha256=adapter.SOURCE_SHA256, remote_root=adapter.ROOT, world_size=4,
                     test_used_for_selection=False, original_parent_files_preserved=True))
    write(review, dict(adapter.ROLE_SHA256, passed=True, source_sha256=adapter.SOURCE_SHA256,
                       campaign_sha256=adapter.sha(plan)))
    write(release, dict(source_sha256=adapter.SOURCE_SHA256, campaign_sha256=adapter.sha(plan),
                        remote_root=adapter.ROOT, released_utc='2026-11-30T00:00:00Z', task_job_ids=jobs,
                        actual_held_resource_review=resources, parent_quiescence={'passed': True},
                        storage_admission={'passed': True}))
    return plan, review, release


def bind_fixture(plan, review):
    return patch.multiple(adapter, CAMPAIGN_SHA256=adapter.sha(plan), REVIEW_SHA256=adapter.sha(review))


class RecentNativeStatusControls(unittest.TestCase):
    def test_exact_actual_fifteen_released_configuration_schema(self):
        root = Path(__file__).resolve().parents[2] / 'artifacts/breast_recent_continuations_20261130'
        if not (root / 'deployment/release_receipt.json').exists():
            self.skipTest('Actual release evidence is a local immutable artifact, not a CI fixture')
        rows = adapter.reviewed(root / 'prepared/campaign.json', root / 'independent_source_review.json', root / 'deployment/release_receipt.json')
        self.assertEqual(len(rows), 15)
        self.assertEqual({r['job'] for r in rows.values()}, {f'1690450_{i}' for i in range(15)})
        self.assertTrue(all('min_lr_ratio' not in yaml.safe_load(r['config'].read_text())['train']
                            for r in rows.values() if r['task']['model'] == 'pixrestore'))

    def test_fifteen_synthetic_released_rows_use_flat_review_not_plan_role_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, review, release = fixture(Path(tmp))
            with bind_fixture(plan, review):
                rows = adapter.reviewed(plan, review, release)
            self.assertEqual(len(rows), 15)
            self.assertEqual(sum(r['task']['model'] == 'pixrestore' for r in rows.values()), 10)

    def test_unreleased_unadmitted_duplicate_or_wrong_resources_reject(self):
        for field in ('release', 'storage', 'parent', 'job', 'duplicate_resource', 'gpu', 'workdir', 'time', 'index'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                plan, review, release = fixture(Path(tmp)); value = adapter.read(release)
                if field == 'release': value.pop('released_utc')
                elif field == 'storage': value['storage_admission']['passed'] = False
                elif field == 'parent': value['parent_quiescence']['passed'] = False
                elif field == 'job': value['task_job_ids'][1] = value['task_job_ids'][0]
                elif field == 'duplicate_resource': value['actual_held_resource_review'].append(copy.deepcopy(value['actual_held_resource_review'][0]))
                elif field == 'gpu': value['actual_held_resource_review'][0]['fields']['ReqTRES'] = 'cpu=96,node=1,gres/gpu=1'
                elif field == 'workdir': value['actual_held_resource_review'][0]['fields']['WorkDir'] = '/another/run'
                elif field == 'time': value['actual_held_resource_review'][0]['fields']['TimeLimit'] = '00:10:00'
                else: value['actual_held_resource_review'][0]['fields']['ArrayTaskId'] = '1'
                write(release, value)
                with bind_fixture(plan, review), self.assertRaises(ValueError): adapter.reviewed(plan, review, release)

    def test_corrupt_config_or_independent_review_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, review, release = fixture(Path(tmp))
            with bind_fixture(plan, review):
                config = next((Path(tmp) / 'configs').iterdir()); config.write_text(config.read_text() + '\n')
                with self.assertRaises(ValueError): adapter.reviewed(plan, review, release)
            changed = adapter.read(review); changed['passed'] = False; write(review, changed)
            with bind_fixture(plan, review), self.assertRaises(ValueError): adapter.reviewed(plan, review, release)

    def test_future_sheaf_or_ihc_m2pl_not_admitted_by_initial_fifteen_review(self):
        for model, dataset, marker in [('sheafstain', 'BCI', 'HER2'), ('m2plgan', 'IHC4BC', 'HER2'), ('m2plgan', 'MIST', 'PR')]:
            with self.subTest(model=model, dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                plan, review, release = fixture(Path(tmp)); value = adapter.read(plan)
                value['tasks'][0].update(model=model, dataset=dataset, marker=marker); write(plan, value)
                a = adapter.read(review); a['campaign_sha256'] = adapter.sha(plan); write(review, a)
                a = adapter.read(release); a['campaign_sha256'] = adapter.sha(plan); write(release, a)
                with bind_fixture(plan, review), self.assertRaises(ValueError): adapter.reviewed(plan, review, release)

    def test_status_integration_preserves_all_666_parent_scores_and_gallery(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, review, release = fixture(Path(tmp))
            with bind_fixture(plan, review): rows = adapter.reviewed(plan, review, release)
            data = {'models': [{'id': model, 'name': model} for model in adapter.MODELS]}
            evaluations = [dict(id=str(i), rankable=True, metrics={'ssim': .9}, evidence={'sha256': 'a' * 64}) for i in range(666)]
            parent = dict(id='retained-parent', evaluations=evaluations, gallery=[{'pred': 'original.png'}], curves={'val/lpips': [[1, .5]]})
            old = copy.deepcopy(parent); snapshot = dict(captured_utc='2026-11-30T11:40:00Z', targets=[],
                         queue={'returncode': 0, 'stdout': ''}, accounting={'returncode': 0, 'stdout': ''})
            for rid, row in rows.items():
                task = row['task']; text = row['config'].read_text()
                snapshot['targets'].append(dict(run_dir=task['run_dir'], job_id=row['job'], model=task['model'],
                    dataset=task['dataset'], marker=task['marker'], metadata={
                    'config.yml': {'exists': True, 'text': text, 'sha256': adapter.sha(row['config'])},
                    'training_source.json': {'data': dict(source_sha256=adapter.SOURCE_SHA256, scientific_config_sha256=task['scientific_config_sha256'], model=task['model'], world_size=4)},
                    'launch_state.json': {'data': {'phase': 'production_training'}},
                    'final_evaluation.json': {'data': {'rankable': True, 'fake_score': 999}}}))
                snapshot['queue']['stdout'] += f"{row['job']}|native|PENDING|0:00|Priority|gres/gpu:4|\n"
            result = adapter.integrate(data, {parent['id']: parent}, snapshot, queue_rows(snapshot), rows)
            self.assertEqual(parent, old)
            self.assertTrue(all(not r['evaluations'] and not r['evaluation_complete'] and not r['native_adequacy_verified'] for r in result))
            self.assertTrue(all(r['execution_active'] and r['scheduler_status'] == 'PENDING' for r in result))
            self.assertEqual(verify_preserved({(parent['id'], e['id']): e for e in evaluations}, {'runs': [parent, *result]}), 666)
            policy = {'eligible_run_ids': ['retained-parent'], 'status_only_run_ids': []}
            admitted = adapter.admit(policy, rows, review, release)
            self.assertEqual(set(admitted['status_only_run_ids']), set(rows))
            self.assertEqual(policy['status_only_run_ids'], [])
            failed = copy.deepcopy(snapshot); failed['targets'][0]['metadata']['launch_state.json']['data']['phase'] = 'failed'
            observed = adapter.integrate(data, {}, failed, queue_rows(failed), rows)
            first = observed[0]; self.assertFalse(first['execution_active']); self.assertIn('Failed', first['state'])


if __name__ == '__main__': unittest.main()
