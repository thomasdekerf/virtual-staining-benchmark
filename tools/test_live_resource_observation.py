"""Read-only queue/capacity/archive overlays cannot create scientific results."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import live_resource_observation as m


class LiveResources(unittest.TestCase):
    def data(self):
        return dict(runs=[dict(id='old', model='hat', datasets=['orion'], training_job='1',
                    evaluations=[{'id': 'whole', 'metrics': {'ssim': .7}}], gallery=[{'keep': 1}], curves={'val/x': [[1, .2]]})],
            gpu_activity=dict(snapshot='old', jobs=[dict(job='1', run_id='old', model='hat', dataset='orion',
                gpus=4, status='RUNNING', kind='training')], preparation_jobs=[],
                own_training_gpus=4, own_running_training_jobs=1,
                limits={'remaining_allocation_balance': None}, blocked={'readiness_groups': {'SOURCE_NOT_VERIFIED': 1}}),
            deferred_training={'rows': [{'status': 'blocked', 'reason': 'Exact source/checkpoint evidence required'}]})

    def queue(self, text):
        return dict(command=m.QUEUE_COMMAND, returncode=0, stdout=text)

    def test_exact_snapshot_reports_17_pending_zero_H200_and_separate_Ubuntu(self):
        before = self.data(); after = m.overlay(before)
        self.assertEqual(before['gpu_activity']['own_training_gpus'], 4)
        a = after['gpu_activity']
        self.assertEqual(a['own_training_gpus'], 0); self.assertEqual(a['own_evaluation_gpus'], 0)
        self.assertEqual(a['own_preparation_gpus'], 0); self.assertEqual(a['pending_jobs'], 17)
        self.assertEqual(a['account_gpu_minute_limited_jobs'], 16)
        self.assertEqual(a['external_evaluations'][0]['device'], 'NVIDIA RTX 4080 SUPER')
        self.assertEqual(a['external_evaluations'][0]['gpus'], 1)
        self.assertEqual(a['partition']['free_schedulable_gpus'], 2)
        self.assertEqual(a['partition']['largest_free_gpus_per_node'], 1)

    def test_entire_scientific_and_deferred_payloads_are_unchanged(self):
        before = self.data(); after = m.overlay(before)
        self.assertEqual(before['runs'], after['runs'])
        self.assertEqual(before['deferred_training'], after['deferred_training'])
        self.assertEqual(before['gpu_activity']['blocked'], after['gpu_activity']['blocked'])
        self.assertEqual(before['gpu_activity']['limits'], after['gpu_activity']['limits'])
        self.assertFalse(after['archive_availability']['original_assets_verified'])
        self.assertTrue(after['archive_availability']['archive_volume_mounted'])
        self.assertEqual(m.overlay(after), after)

    def test_queue_absence_never_becomes_completion(self):
        after = m.overlay(self.data())['gpu_activity']['jobs'][0]
        self.assertEqual(after['status'], 'NOT_IN_CURRENT_QUEUE')
        self.assertFalse(after['current_queue_confirmed']); self.assertEqual(after['running_gpus'], 0)

    def test_expanded_logical_identity_and_project_scope(self):
        line = '7_2|name|RUNNING|0:10|acc001|gres/gpu:4|acc001|' + m.ACCOUNT + '|zen4_h200'
        self.assertEqual(m.parse_queue(self.queue(line))['7_2']['gpus'], 4)
        self.assertEqual(m.parse_queue(self.queue(line.replace(m.ACCOUNT, 'foreign-project'))), {})
        for bad in [line + '\n' + line, line.replace('7_2', '7_[2-4]'), line.replace('gres/gpu:4', 'unknown'), line + '|extra']:
            with self.subTest(bad=bad), self.assertRaises(ValueError): m.parse_queue(self.queue(bad))

    def test_unknown_current_job_is_never_guessed_to_be_training(self):
        value = m.load_observation(); value['queue'] = [dict(job='9', status='RUNNING', gpus=4, nodes='acc001', scheduler_pending_reason=None)]
        with patch.object(m, 'load_observation', return_value=value): after = m.overlay(self.data())['gpu_activity']
        self.assertEqual(after['own_training_gpus'], 0); self.assertEqual(after['own_unclassified_gpus'], 4)
        self.assertEqual(after['own_total_running_gpus'], 4)

    def test_training_evaluation_and_preparation_counts_are_disjoint(self):
        value = m.load_observation(); value['queue'] = [dict(job=str(i), status='RUNNING', gpus=4, nodes='acc001', scheduler_pending_reason=None) for i in [1, 2, 3]]
        before = self.data(); a = before['gpu_activity']
        a['jobs'].append(dict(job='2', status='RUNNING', gpus=4, kind='held-out evaluation'))
        a['preparation_jobs'] = [dict(job='3', status='RUNNING', gpus=4, kind='data preparation')]
        with patch.object(m, 'load_observation', return_value=value): after = m.overlay(before)['gpu_activity']
        self.assertEqual([after[k] for k in ['own_training_gpus', 'own_evaluation_gpus', 'own_preparation_gpus']], [4, 4, 4])
        self.assertEqual(after['own_total_running_gpus'], 12)

    def test_unavailable_hardware_and_duplicate_nodes_are_not_free(self):
        commands = [dict(command=['scontrol', 'show', 'partition', 'zen4_h200', '-o'], returncode=0,
            stdout='PartitionName=zen4_h200 TotalNodes=2 TRES=gres/gpu=16'),
            dict(command=['scontrol', 'show', 'node', 'acc[001-002]', '-o'], returncode=0,
            stdout='NodeName=acc001 Partitions=zen4_h200 State=MIXED CfgTRES=gres/gpu=8 AllocTRES=gres/gpu=4\nNodeName=acc002 Partitions=zen4_h200 State=DOWN+DRAIN+RESERVED CPUAlloc=0 AllocMem=0 CfgTRES=gres/gpu=8 AllocTRES=')]
        value = m.parse_partition(commands, 'now'); self.assertEqual(value['free_schedulable_gpus'], 4)
        commands[1]['stdout'] = commands[1]['stdout'].replace('NodeName=acc002', 'NodeName=acc001')
        with self.assertRaises(ValueError): m.parse_partition(commands, 'now')

    def test_tampered_fixture_cannot_change_archive_or_queue_claims(self):
        with TemporaryDirectory() as d:
            p = Path(d) / 'tampered.json'; p.write_text('{}')
            with patch.object(m, 'INPUT', p), self.assertRaises(ValueError): m.load_observation()


if __name__ == '__main__': unittest.main()
