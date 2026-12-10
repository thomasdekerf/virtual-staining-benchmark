"""Portable publication lifecycle controls; no private workspace or ML runtime."""
import copy
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import refresh_completed_results as m

SITE = Path(__file__).resolve().parents[1]


class CompletedPublisher(unittest.TestCase):
    def packet(self):
        return dict(original_run_ids=list(m.LOCAL_HAT_CHECKPOINTS), source_sha256=copy.deepcopy(m.LOCAL_HAT_SOURCES),
            runner_sha256=m.LOCAL_HAT_RUNNER, device='NVIDIA RTX 4080 SUPER (Ubuntu)',
            captured_utc='2026-12-07T21:12:43+00:00', runs=[dict(run_id=rid,
                checkpoint_sha256=cp, status='running' if i == 0 else 'queued', stage='full_validation',
                training_crop=128 if '_long128_' in rid else 256, evaluation_crop=256,
                val=dict(processed=0, expected=12402), test=dict(processed=0, expected=10952))
                for i, (rid, cp) in enumerate(m.LOCAL_HAT_CHECKPOINTS.items())])

    def runs(self):
        return {rid: dict(id=rid, model='hat', datasets=['orion'], scheduler_status='COMPLETED',
            training_complete=True, evaluations=[dict(id='old', metrics={'ssim': .4})],
            curves={'val/loss': [[2000, .3]]}, gallery=[{'old': 'keep'}]) for rid in m.LOCAL_HAT_CHECKPOINTS}

    def test_exact_local_queue_changes_no_scores_curves_or_H200_counts(self):
        runs = self.runs(); before = copy.deepcopy(runs); index = {'gpu_activity': {'own_training_gpus': 0, 'own_evaluation_gpus': 0}}
        m.apply_local_activity(index, runs, self.packet())
        for rid in runs:
            for key in ('evaluations', 'curves', 'gallery', 'training_complete'):
                self.assertEqual(runs[rid][key], before[rid][key])
            self.assertTrue(runs[rid]['execution_active'])
        self.assertEqual(index['gpu_activity'], {'own_training_gpus': 0, 'own_evaluation_gpus': 0})

    def test_duplicate_foreign_checkpoint_source_and_noninteger_progress_rejected(self):
        for mutate in [lambda p: p['runs'].__setitem__(1, copy.deepcopy(p['runs'][0])),
            lambda p: p['original_run_ids'].__setitem__(0, 'foreign'),
            lambda p: p['runs'][0].update(checkpoint_sha256='0' * 64),
            lambda p: p['source_sha256'].update({'data.py': '0' * 64}),
            lambda p: p.update(runner_sha256='0' * 64),
            lambda p: p['runs'][0]['val'].update(processed=True),
            lambda p: p['runs'][0].update(status='invented')]:
            packet = self.packet(); mutate(packet)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError): m.apply_local_activity({}, self.runs(), packet)

    def test_local_terminal_states_clear_previous_running_flags_without_scores(self):
        for terminal in ('complete', 'failed', 'paused'):
            runs = self.runs(); packet = self.packet(); m.apply_local_activity({}, runs, packet)
            packet['runs'][0]['status'] = terminal
            if terminal == 'complete':
                for split in ('val', 'test'): packet['runs'][0][split]['processed'] = packet['runs'][0][split]['expected']
            m.apply_local_activity({}, runs, packet); row = runs[packet['runs'][0]['run_id']]
            self.assertFalse(row['execution_active']); self.assertEqual(row['execution_failed'], terminal == 'failed')
            self.assertEqual(row['scheduler_status'], 'LOCAL_EVALUATION_' + terminal.upper())
            self.assertEqual(row['evaluations'], self.runs()[row['id']]['evaluations'])

    def test_incomplete_count_cannot_claim_local_completion(self):
        packet = self.packet(); packet['runs'][0]['status'] = 'complete'
        with self.assertRaises(ValueError): m.apply_local_activity({}, self.runs(), packet)

    def full_runs(self):
        data = m.read(SITE / 'dist/data/index.json')
        return {r['id']: m.read(SITE / 'dist/data/runs' / (r['id'] + '.json')) for r in data['runs']}

    def test_exact_nine_ORION_reports_preserve_history_and_replay_idempotently(self):
        runs = self.full_runs(); original = copy.deepcopy(runs)
        prior = m.objects(original.values())
        with TemporaryDirectory() as workspace:
            changes, proofs = m.collect_orion_full_core(workspace, runs)
            first = copy.deepcopy(runs)
            again, _ = m.collect_orion_full_core(workspace, runs)
        self.assertEqual(len(changes), 9)
        self.assertEqual(set(proofs), set(m.ORION_FULL_CORE_COLLECTORS))
        self.assertTrue(all(not row['new_evaluation'] for row in again))
        self.assertEqual(runs, first)
        self.assertTrue(all(m.objects(runs.values()).get(k) == v for k, v in prior.items()))
        affected = {row['run_id'] for row in changes}
        for rid in runs:
            if rid not in affected:
                self.assertEqual(runs[rid], original[rid])
            else:
                for key in ('curves', 'gallery', 'configuration', 'distributions', 'training_hours', 'crop_size'):
                    self.assertEqual(runs[rid].get(key), original[rid].get(key))
        self.assertTrue(all(row['evaluation']['comparison_protocol'] ==
            'ORION native256 box11 AlexNet core sums v1' for row in changes))

    def test_reviewed_completion_replaces_stale_activity_without_H200_allocation(self):
        runs = self.full_runs(); index = dict(gpu_activity=dict(own_training_gpus=0, own_evaluation_gpus=0))
        with TemporaryDirectory() as tmp:
            site = Path(tmp); (site / 'dist/data').mkdir(parents=True)
            m.collect_orion_full_core(tmp, runs)
            m.apply_local_activity(index, runs, self.packet())
            before = copy.deepcopy(m.objects(runs.values()))
            packet = m.reconcile_completed_local_activity(site, tmp, index, runs)
            self.assertEqual(packet['remaining_estimate_hours'], 0)
            self.assertTrue(packet['full_core_results_published'])
            self.assertFalse(packet['all_optional_literature_metrics_complete'])
            self.assertTrue(all(row['status'] == 'complete' and row['val']['processed'] == 12402
                and row['test']['processed'] == 10952 for row in packet['runs']))
            for rid in m.LOCAL_HAT_CHECKPOINTS:
                self.assertEqual(runs[rid]['state'], 'Evaluated')
                self.assertFalse(runs[rid]['execution_active'])
            self.assertEqual(m.objects(runs.values()), before)
            self.assertEqual(index['gpu_activity'], dict(own_training_gpus=0, own_evaluation_gpus=0))

    def test_completion_flags_cannot_replace_missing_or_changed_reviewed_report(self):
        with TemporaryDirectory() as tmp:
            site = Path(tmp); (site / 'dist/data').mkdir(parents=True)
            for corruption in ('missing', 'changed'):
                runs = self.full_runs(); m.collect_orion_full_core(tmp, runs)
                rid = next(iter(m.LOCAL_HAT_CHECKPOINTS))
                full = next(e for e in runs[rid]['evaluations'] if e.get('comparison_protocol') ==
                    'ORION native256 box11 AlexNet core sums v1' and e['split'] == 'test')
                if corruption == 'missing': runs[rid]['evaluations'].remove(full)
                else: full['metrics']['ssim'] += 1e-8
                runs[rid].update(evaluation_complete=True, full_core_evaluation_complete=True)
                with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                    m.reconcile_completed_local_activity(site, tmp, {}, runs)

    def test_metadata_patch_cannot_replace_entire_evaluation_history(self):
        result = dict(run_updates={'r': dict(evaluations=[])}, evaluations=[])
        with self.assertRaises(ValueError):
            m.merge_reviewed_result({'r': dict(evaluations=[{'id': 'old'}])}, result)

    def test_whole_old_object_is_preserved_without_retrofitting_unknown_checkpoint(self):
        old = dict(id='e', dataset='orion', marker='H&E', split='val', n=12402, protocol='legacy',
                   rankable=True, metrics={'ssim': .6}, evidence={'old': 'entire object'}, as_of='old')
        fresh = dict(copy.deepcopy(old), evidence={'new': 'corroborating receipt'}, as_of='new', checkpoint_sha256='a' * 64)
        runs = {'r': {'id': 'r', 'evaluations': [fresh]}}
        m.preserve_whole_evaluations(runs, {('r', 'e'): old})
        self.assertEqual(runs['r']['evaluations'], [old]); self.assertNotIn('checkpoint_sha256', runs['r']['evaluations'][0])
        runs['r']['evaluations'][0]['metrics']['ssim'] = .7
        with self.assertRaises(ValueError): m.preserve_whole_evaluations(runs, {('r', 'e'): old})

    def test_export_retains_both_run_compute_and_historical_metric_columns(self):
        with TemporaryDirectory() as d:
            root = Path(d); (root / 'downloads').mkdir()
            data = {'runs': [dict(id='r', name='HAT', training_hours=2., evaluations=[dict(dataset='orion', marker='H&E',
                split='val', protocol='old', n=3, rankable=True, metrics={'training_hours': 1., 'ssim': .5})])]}
            m.export_results(root, data)
            with (root / 'downloads/results.csv').open() as f:
                reader = csv.DictReader(f); rows = list(reader)
                self.assertEqual(len(reader.fieldnames), len(set(reader.fieldnames)))
            self.assertEqual(rows[0]['training_hours'], '1.0'); self.assertEqual(rows[0]['run_training_hours'], '2.0')

    def test_public_delta_survives_staging_repeats_and_rejects_rewritten_history(self):
        old = dict(id='original', metrics={'ssim': .4})
        added = dict(id='completed', metrics={'ssim': .6})
        baseline = {'runs': [dict(id='r', evaluations=[copy.deepcopy(old)])]}
        staged = {'r': dict(id='r', evaluations=[copy.deepcopy(old), added])}
        for _ in range(2):
            prior, new = m.public_result_delta(staged, baseline)
            self.assertEqual(len(prior), 1)
            self.assertEqual(new, {('r', 'completed')})
        self.assertEqual(m.public_result_delta(staged, {'runs': list(staged.values())})[1], set())
        staged['r']['evaluations'][0]['metrics']['ssim'] = .9
        with self.assertRaises(ValueError): m.public_result_delta(staged, baseline)

    def test_ordinary_default_hooks_replay_public_proofs_and_preserve_every_prior_object(self):
        data = m.read(SITE / 'dist/data/index.json')
        runs = {r['id']: m.read(SITE / 'dist/data/runs' / (r['id'] + '.json')) for r in data['runs']}
        prior = copy.deepcopy(m.objects(runs.values())); original = copy.deepcopy(runs)
        with TemporaryDirectory() as d:
            site = Path(d) / 'site'; (site / 'dist/data').mkdir(parents=True)
            (site / 'dist/downloads').mkdir()
            shutil.copyfile(SITE / 'dist/data/prediction-gallery.json', site / 'dist/data/prediction-gallery.json')
            policy = m.read(SITE / 'tools/published-models.json')
            out, _, changes = m.apply_default_reviewed_collectors(site, Path(d), data, runs, policy, lambda *args: {})
            m.preserve_whole_evaluations(runs, prior)
            self.assertTrue(all(m.objects(runs.values()).get(k) == v for k, v in prior.items()))
            self.assertEqual(out['gpu_activity']['own_training_gpus'], 0)
            for rid in set(runs) - ({x['run_id'] for x in changes} | __import__('breast_completed_curves').RUN_IDS):
                self.assertEqual(runs[rid], original[rid])

    def test_activity_override_retains_its_separate_historical_clock(self):
        import build_visual_summary as visual
        summary = m.read(SITE / 'dist/data/visual-summary.json')
        activity = copy.deepcopy(summary['activity']); activity['observed_utc'] = '2000-01-01T00:00:00+00:00'
        with TemporaryDirectory() as d, patch.object(visual, 'activity', side_effect=AssertionError('Private activity must not be reconstructed')):
            result = visual.build(SITE / 'dist', Path(d), activity_override=(activity, []))
        self.assertEqual(result['snapshot']['activity'], '2000-01-01T00:00:00+00:00')
        self.assertEqual(activity['observed_utc'], '2000-01-01T00:00:00+00:00')


if __name__ == '__main__': unittest.main()
