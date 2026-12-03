"""Scientific-boundary controls for the native2 execution-only overlay."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import hemit_added49_execution as m


def encoded(value, path=None):
    text = json.dumps(value)
    result = dict(text=text, bytes=len(text.encode()), sha256=hashlib.sha256(text.encode()).hexdigest(), complete=True)
    if path is not None:
        result['path'] = path
    return result


def fixture_task(model='m2plgan'):
    cfg = dict(model=dict(name=model), train=dict(max_steps=46500, max_seconds=100),
               paired_protocol=dict(status='untrained'))
    task = dict(model=model, scientific_config_sha256=m.recipe_digest(cfg), parent_checkpoint='/retained/last.pt',
                parent_step=26000, parent_public_run_id='retained_parent', config_sha256='a' * 64,
                config=m.ROOT + '/configs/' + model + '.yml', parent_best_step=2000,
                native_minimum=dict(kind='updates', horizon=46500, patience=8))
    return task, cfg


def production_snapshot(model='m2plgan', *, gate=True, status=True):
    task, cfg = fixture_task(model)
    source = dict(source_sha256=m.SOURCE, controller_sha256=m.CONTROLLER,
                  scientific_config_sha256=task['scientific_config_sha256'], code_dir=m.ROOT + '/code',
                  model=model, dataset='HEMIT', world_size=4, parent_public_run_id='retained_parent')
    row = dict(run={'training_source.json': encoded(source), 'launch_state.json': encoded(dict(model=model, dataset='HEMIT', phase='production_training' if gate else 'gpu_smoke'))}, gate={})
    if gate:
        row['gate']['smoke_receipt.json'] = encoded(dict(recipe=cfg, passed=True))
    if status:
        row['run']['status.json'] = encoded(dict(step=26100, complete=False))
        row['run']['continuation_provenance.json'] = encoded(dict(parent_checkpoint='/retained/last.pt', parent_step=26000,
            copied_parent_history_once=True, historical_stochastic_state_preserved=True, legacy_rng_boundary_disclosed=False))
    for section, items in row.items():
        folder = m.ROOT + '/runs/' + model if section == 'run' else m.ROOT + '/technical_gates/' + model + '_HEMIT_DAPI_CD3_panCK'
        for name, metadata in items.items():
            metadata['path'] = folder + '/' + name
    return dict(models={model: row}), task, cfg


class ExecutionBoundaries(unittest.TestCase):
    def test_existing_current_source_gate_progress_and_timestamp_cannot_regress(self):
        current = dict(status_as_of='2026-12-03T08:30:00+00:00', last_step=26100, gate_passed=True)
        now = '2026-12-03T08:31:00+00:00'
        m.verify_nonregression(now, current, dict(last_step=26200, gate_passed=True))
        for captured, execution in [('2026-12-03T08:29:00+00:00', dict(last_step=26200, gate_passed=True)),
                                    (now, dict(last_step=26099, gate_passed=True)),
                                    (now, dict(last_step=26200, gate_passed=False))]:
            with self.assertRaises(ValueError):
                m.verify_nonregression(captured, current, execution)

    def test_native_training_heldout_evaluation_and_cleanup_have_distinct_useful_GPU_kinds(self):
        self.assertEqual(m.allocation_kind('production_training', 'training'), ('native training', True))
        self.assertEqual(m.allocation_kind('gpu_smoke', 'checking'), ('native update/resume check', True))
        for phase in ['held_out_evaluation', 'evaluation_paused_for_requeue']:
            self.assertEqual(m.allocation_kind(phase, 'checking'), ('held-out evaluation', True))
        for phase in ['complete', 'failed', 'evaluation_failed']:
            self.assertEqual(m.allocation_kind(phase, 'checking'), ('execution cleanup', False))

    def test_ordinary_released_four_GPU_queue_and_explicit_terminal_failure(self):
        base = dict(read_only=True, no_models_loaded=True,
                    queue=dict(returncode=0, stdout='99_0|native2|PENDING|0:00|Priority|gres/gpu:4|\n'),
                    accounting=dict(returncode=0, stdout=''))
        self.assertEqual(m.observed_job(base, '99_0')['status'], 'queued')
        failed = copy.deepcopy(base)
        failed['queue']['stdout'] = ''
        failed['accounting']['stdout'] = '99_0|FAILED|1:0|00:00:12|\n'
        # Slurm -P does not use a trailing delimiter on this capture contract.
        failed['accounting']['stdout'] = '99_0|FAILED|1:0|00:00:12\n'
        self.assertEqual(m.observed_job(failed, '99_0')['status'], 'failed')
        failed['accounting']['stdout'] = '99_0|COMPLETED|0:0|00:00:12\n'
        self.assertEqual(m.observed_job(failed, '99_0')['status'], 'checking')
        for raw, expected in [('OUT_OF_MEMORY', 'OUT_OF_MEMORY'), ('CANCELLED by 1234', 'CANCELLED'), ('FAILED+', 'FAILED')]:
            failed['accounting']['stdout'] = '99_0      |' + raw + '          |1:0|00:00:12\n'
            self.assertEqual(m.observed_job(failed, '99_0')['state'], expected)

    def test_queue_absence_held_or_wrong_GPU_never_becomes_completion(self):
        for line in ['', '99_0|native2|PENDING|0:00|JobHeldUser|gres/gpu:4|\n',
                     '99_0|native2|RUNNING|0:10|acc001|gres/gpu:2|acc001\n']:
            snapshot = dict(read_only=True, no_models_loaded=True, queue=dict(returncode=0, stdout=line),
                            accounting=dict(returncode=0, stdout=''))
            with self.assertRaises(ValueError):
                m.observed_job(snapshot, '99_0')

    def test_release_requires_both_actual_tasks_and_complete_book(self):
        submission = dict(task_job_ids=['99_0', '99_1'], source_sha256=m.SOURCE, campaign_sha256=m.CAMPAIGN)
        release = dict(source_sha256=m.SOURCE, campaign_sha256=m.CAMPAIGN, task_job_ids=['99_0', '99_1'], released_utc='2026-12-03T08:20:00+00:00', storage_admission=dict(passed=True, owner_groups=75))
        self.assertEqual(m.validate_release(release, submission, {}), dict(m2plgan='99_0', pixrestore='99_1'))
        for change in [dict(task_job_ids=['99_1', '99_0']), dict(task_job_ids=['99_0']),
                       dict(storage_admission=dict(passed=True, owner_groups=74)), dict(released_utc=None),
                       dict(source_sha256=None), dict(campaign_sha256='0' * 64)]:
            value = dict(release, **change)
            with self.assertRaises(ValueError):
                m.validate_release(value, submission, {})

    def test_gate_and_source_and_parent_initialization_before_any_progress(self):
        snapshot, task, cfg = production_snapshot()
        calls = []
        result = m.production_observation(snapshot, 'm2plgan', task, cfg, lambda *args: calls.append(args))
        self.assertTrue(result['gate_passed'])
        self.assertTrue(result['production_progress_evidence_imported'])
        self.assertEqual(result['last_step'], 26100)
        self.assertEqual(result['new_optimizer_updates'], 100)
        self.assertEqual(len(calls), 1)
        for section, name in [('gate', 'smoke_receipt.json'), ('run', 'continuation_provenance.json'), ('run', 'training_source.json')]:
            bad = copy.deepcopy(snapshot)
            del bad['models']['m2plgan'][section][name]
            with self.assertRaises(ValueError):
                m.production_observation(bad, 'm2plgan', task, cfg, lambda *_: None)

    def test_staged_metadata_hash_changed_recipe_or_source_fail_closed(self):
        snapshot, task, cfg = production_snapshot()
        bad = copy.deepcopy(snapshot)
        bad['models']['m2plgan']['run']['status.json']['text'] += ' '
        with self.assertRaises(ValueError):
            m.production_observation(bad, 'm2plgan', task, cfg, lambda *_: None)
        for which in ['source', 'recipe', 'parent']:
            bad = copy.deepcopy(snapshot)
            if which == 'source':
                row = m.captured_metadata(bad, 'm2plgan', 'run', 'training_source.json')
                row['source_sha256'] = '0' * 64
                bad['models']['m2plgan']['run']['training_source.json'] = encoded(row)
            elif which == 'recipe':
                row = m.captured_metadata(bad, 'm2plgan', 'gate', 'smoke_receipt.json')
                row['recipe']['model']['name'] = 'different'
                bad['models']['m2plgan']['gate']['smoke_receipt.json'] = encoded(row)
            else:
                row = m.captured_metadata(bad, 'm2plgan', 'run', 'continuation_provenance.json')
                row['parent_checkpoint'] = '/technical/last.pt'
                bad['models']['m2plgan']['run']['continuation_provenance.json'] = encoded(row)
            with self.assertRaises(ValueError):
                m.production_observation(bad, 'm2plgan', task, cfg, lambda *_: None)

    def test_gate_metadata_or_another_model_status_cannot_be_recooked_as_production(self):
        snapshot, task, cfg = production_snapshot()
        for path in [m.ROOT + '/technical_gates/m2plgan_HEMIT_DAPI_CD3_panCK/status.json',
                     m.ROOT + '/runs/pixrestore/status.json', None]:
            bad = copy.deepcopy(snapshot)
            bad['models']['m2plgan']['run']['status.json']['path'] = path
            with self.assertRaises(ValueError):
                m.production_observation(bad, 'm2plgan', task, cfg, lambda *_: None)

    def test_no_production_files_has_zero_claims_and_technical_status_is_not_imported(self):
        snapshot, task, cfg = production_snapshot(gate=False, status=False)
        snapshot['models']['m2plgan']['gate']['status.json'] = encoded(dict(step=26004, complete=True))
        observed = m.production_observation(snapshot, 'm2plgan', task, cfg, lambda *_: self.fail('No actual full gate exists'))
        self.assertFalse(observed['gate_passed'])
        self.assertEqual(observed['last_step'], 0)
        self.assertEqual(observed['new_optimizer_updates'], 0)
        self.assertFalse(observed['production_progress_evidence_imported'])

    def test_existing_policy_preserved_and_exclusion_not_promoted(self):
        policy = dict(models={model: {} for model in m.MODELS}, eligible_run_ids=['old'], status_only_run_ids=['old_status'], excluded_runs={})
        old = copy.deepcopy(policy)
        result = m.admitted_policy(policy, {})
        self.assertEqual(policy, old)
        self.assertEqual(set(result['eligible_run_ids']), {'old', *m.RUN_IDS.values()})
        self.assertFalse(result['hemit_added49_execution_review']['scores_authorized'])
        policy['excluded_runs'][m.RUN_IDS['pixrestore']] = 'excluded recipe'
        with self.assertRaises(ValueError):
            m.admitted_policy(policy, {})

    def test_integrate_adds_two_status_records_and_three_decisions_without_touching_old_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            package = workspace / m.PACKAGE
            (package / 'prepared_v3/configs').mkdir(parents=True)
            (package / 'source_manifest.json').write_text('{}')
            tasks, configs = {}, {}
            for model in m.MODELS:
                tasks[model], configs[model] = fixture_task(model)
                (package / ('prepared_v3/configs/' + model + '.yml')).write_text('output_dir: /sofia/private/test\nsource: /Users/private/test\n')
            old_runs = {}
            rows = []
            for index in range(46):
                model = 'nafnet' if index == 0 else 'old_model_' + str(index)
                rid = 'hemit_dataset__nafnet_seed42' if index == 0 else 'old_run_' + str(index)
                rows.append(dict(model=model, name=model, run_id=rid if index < 34 else None,
                                 status='evaluated' if index < 31 else 'failed' if index < 34 else 'blocked_model', reason='original reason'))
                if index < 34:
                    old_runs[rid] = dict(id=rid, model=model, evaluations=[dict(id='sentinel', metrics=dict(value=index))],
                                         curves={'sentinel': [[0, index]]}, normalization=dict(physical_intensity_calibration=False, canonical_reindex=[2, 1, 0]))
            original = copy.deepcopy(old_runs)
            data = dict(hemit_campaign=dict(rows=copy.deepcopy(rows), model_families=34), gpu_activity=dict(jobs=[]))
            release = dict(source_sha256=m.SOURCE, campaign_sha256=m.CAMPAIGN, task_job_ids=['99_0', '99_1'], released_utc='2026-12-03T08:20:00+00:00', storage_admission=dict(passed=True, owner_groups=75))
            submission = dict(task_job_ids=['99_0', '99_1'], source_sha256=m.SOURCE, campaign_sha256=m.CAMPAIGN)
            refs = {}
            for name, value in [('release', release), ('submission', submission)]:
                path = workspace / (name + '.json')
                path.write_text(json.dumps(value))
                refs[name] = dict(path=str(path), sha256=m.sha(path))
            snapshot = dict(schema='HEMIT_native2_execution_snapshot_v1', captured_utc='2026-12-03T08:21:00+00:00', read_only=True, no_models_loaded=True,
                            **refs, actual_campaign_sha256=m.CAMPAIGN, actual_source_inventory_sha256=m.sha(package / 'source_manifest.json'), actual_source_files_verified=811,
                            queue=dict(returncode=0, stdout='99_0|native2|PENDING|0:00|Priority|gres/gpu:4|\n99_1|native2|RUNNING|0:10|acc001|gres/gpu:4|acc001\n'),
                            accounting=dict(returncode=0, stdout=''), models={model: dict(run={}, gate={}) for model in m.MODELS})
            path = workspace / 'capture.json'
            path.write_text(json.dumps(snapshot))
            catalog = dict(decisions=[dict(model=model, reason='compatible numerical objective') for model in m.MODELS] +
                                    [dict(model='sheafstain', decision='INCOMPATIBLE_PUBLISHED_OBJECTIVE', verified_scientific_blocker='DAB objective unavailable')])
            binding = dict(tasks=tasks, configs=configs, catalog=catalog, paths=[], review=dict(source_files_verified=811), verify_gate=lambda *_: None)
            policy = dict(models={model: {} for model in m.MODELS}, eligible_run_ids=[], excluded_runs={})
            def register(run):
                old_runs[run['id']] = run
            def fresh(rid, model, dataset):
                return dict(id=rid, model=model, name=model, datasets=[dataset])
            with patch.object(m, 'reviewed_binding', return_value=binding):
                result = m.integrate(workspace, data, old_runs, register, fresh, lambda p, label: dict(file=str(p), label=label), policy=policy, snapshot_path=path)
            self.assertEqual(data['hemit_campaign']['rows'][:46], rows)
            self.assertEqual(len(data['hemit_campaign']['rows']), 49)
            self.assertEqual(data['hemit_campaign']['model_families'], 36)
            self.assertEqual(data['hemit_campaign']['catalog_families'], 49)
            self.assertEqual(data['hemit_campaign']['catalog_methods'], 49)
            self.assertTrue(all(old_runs[rid] == old for rid, old in original.items()))
            self.assertEqual(len(old_runs), 36)
            for rid in m.RUN_IDS.values():
                self.assertNotIn('/sofia/', old_runs[rid]['configuration'])
                self.assertNotIn('/Users/', old_runs[rid]['configuration'])
                self.assertFalse(any(old_runs[rid][key] for key in ('evaluations', 'curves', 'gallery', 'distributions', 'training_complete', 'evaluation_complete', 'gate_passed')))
            self.assertFalse(result['scientific_result_authorization'])


if __name__ == '__main__':
    unittest.main()
