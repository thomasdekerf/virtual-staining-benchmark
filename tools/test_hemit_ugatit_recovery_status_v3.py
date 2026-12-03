"""Bound terminal-evidence rejection controls; external HPC artifacts stay local."""
from pathlib import Path
import copy
import hashlib
import json
import sys
import unittest
from unittest.mock import patch

import hemit_ugatit_recovery_status_v3 as m

WORKSPACE = Path(__file__).resolve().parents[2]


class TerminalUGAT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (WORKSPACE/m.OBSERVATION_PATH).exists():
            raise unittest.SkipTest('Bound external terminal observation is not shipped with standalone site CI')
        before = set(sys.modules)
        cls.binding = m.base.reviewed_recovery(WORKSPACE)
        cls.observation = m.read(WORKSPACE/m.OBSERVATION_PATH)
        cls.snapshot = m.read(WORKSPACE/'artifacts/new_datasets_20261125/progress/20261203T085203Z.json')
        cls.manifest = m.read(WORKSPACE/m.base.PACKAGE/'source_manifest.json')
        assert not any(n == 'torch' or n.startswith(('torch.', 'virtual_staining')) for n in set(sys.modules)-before)

    def verify(self, observation=None, snapshot=None):
        return m.verify_failure_observation(observation or self.observation, snapshot or self.snapshot, self.binding, self.manifest)

    def edit_json(self, observation, name, mutate):
        row = observation['metadata'][name];value = json.loads(row['text']);mutate(value)
        row['text'] = json.dumps(value);row['bytes'] = len(row['text'].encode())
        row['sha256'] = hashlib.sha256(row['text'].encode()).hexdigest()

    def test_exact_actual_metadata_proves_terminal_not_production(self):
        d = self.verify();self.assertEqual(d['technical_step'], 4);self.assertEqual(d['production_step'], 0)
        self.assertFalse(d['completed_independent_gate']);self.assertFalse(d['numerical_failure_established'])
        self.assertTrue(d['first_leg_all_six_native_branches_verified'])
        self.assertFalse(d['final_resumed_shared_model_proof_independently_persisted'])
        self.assertFalse(d['unchanged_retry_authorized'])

    def test_queue_absence_without_positive_terminal_accounting_is_rejected(self):
        for field in ['returncode', 'stdout']:
            o = copy.deepcopy(self.observation);o['accounting'][field] = 1 if field == 'returncode' else ''
            with self.assertRaises(ValueError):self.verify(o)

    def test_active_or_wrong_resource_job_cannot_be_overwritten(self):
        s = copy.deepcopy(self.snapshot);s['queue']['stdout'] += m.JOB+'|UGAT|RUNNING|0:01|acc009|gres/gpu:4|acc009\n'
        with self.assertRaises(ValueError):self.verify(snapshot=s)
        o = copy.deepcopy(self.observation);o['actual_job']['stdout'] = o['actual_job']['stdout'].replace('NumCPUs=96', 'NumCPUs=48')
        with self.assertRaises(ValueError):self.verify(o)

    def test_foreign_source_or_partial_remote_inventory_rejected(self):
        for field in ['source', 'inventory']:
            o = copy.deepcopy(self.observation)
            if field == 'source':o['actual_source_sha256'] = m.base.OLD_SOURCE
            else:o['source_files_verified'].pop(next(iter(o['source_files_verified'])))
            with self.assertRaises(ValueError):self.verify(o)

    def test_created_production_or_gate_receipt_rejected(self):
        for name in ['runs/u_gat_it/status.json', 'runs/u_gat_it/final_evaluation.json', 'technical_gates/u_gat_it/smoke_receipt.json']:
            o = copy.deepcopy(self.observation);o['metadata'][name]['exists'] = True
            with self.assertRaises(ValueError):self.verify(o)

    def test_invalid_native_moments_or_shared_rank_rejected(self):
        for kind in ['precision', 'rank', 'resume']:
            o = copy.deepcopy(self.observation)
            def change(value):
                e = value['native_learned_evidence']
                if kind == 'precision':e['G_A']['adam_moment_dtype'] = 'torch.float32'
                elif kind == 'rank':e['rank_rng']['shared_model_rank_state']['checkpoint']['ranks'][3]['model']['sha256'] = '0'*64
                else:e['rank_rng']['shared_model_rank_state']['resume'] = {'invented': True}
            self.edit_json(o, 'technical_gates/u_gat_it/resume_provenance.json', change)
            with self.assertRaises(ValueError):self.verify(o)

    def test_partial_or_different_traceback_rejected(self):
        for kind in ['partial', 'traceback']:
            o = copy.deepcopy(self.observation);log = next(iter(o['logtails'].values()))
            if kind == 'partial':log['total_bytes'] += 1
            else:
                log['tail'] = log['tail'].replace("KeyError: 'model'", 'RuntimeError: unknown')
                log['tail_bytes'] = log['total_bytes'] = len(log['tail'].encode())
                log['tail_sha256'] = hashlib.sha256(log['tail'].encode()).hexdigest()
            with self.assertRaises(ValueError):self.verify(o)

    def parts(self):
        old = dict(id=m.OLD_RID, model='u_gat_it', source_sha256=m.base.OLD_SOURCE, normalization={'method': 'uint8/255'},
                   last_step=10001, curves={'val/lpips': [[10000, .4]]}, evaluations=[{'id': 'preserve-all', 'metrics': {'lpips': .4}}])
        rows = [dict(model='u_gat_it', run_id=m.OLD_RID, status='failed')]
        rows += [dict(model='other'+str(i), run_id='other'+str(i), status='evaluated') for i in range(33)]
        data = dict(hemit_campaign=dict(model_families=34, rows=rows), gpu_activity=dict(jobs=[dict(job='unrelated', status='RUNNING', dataset='BCI', gpus=4)]))
        runs = {m.OLD_RID: old}
        def register(run):runs[run['id']] = run
        def fresh(rid, model, dataset):return dict(id=rid, model=model, dataset=dataset)
        def source(p, label):return dict(file=str(Path(p).relative_to(WORKSPACE)), sha256=m.sha(p), label=label)
        return data, runs, register, fresh, source

    def test_repeat_status_preserves_entire_old_object_and_other_GPU_activity(self):
        parts = self.parts();old = copy.deepcopy(parts[1][m.OLD_RID]);diagnosis = self.verify()
        with patch.object(m, 'reviewed_failure', return_value=(self.binding, self.snapshot, diagnosis, [WORKSPACE/m.OBSERVATION_PATH])), \
             patch.object(m.base, 'admitted_policy', return_value={'status_only_run_ids': [m.RID]}):
            for _ in range(2):result = m.integrate(WORKSPACE, *parts, policy={})
        run = result['run'];self.assertEqual(parts[1][m.OLD_RID], old);self.assertEqual(run['state'], 'Failed')
        self.assertEqual(run['last_step'], 0);self.assertEqual(run['curves'], {});self.assertEqual(run['evaluations'], [])
        self.assertEqual(parts[0]['hemit_campaign']['model_families'], 34)
        self.assertEqual(parts[0]['gpu_activity']['own_training_gpus'], 4);self.assertEqual(parts[0]['gpu_activity']['hemit_running_gpus'], 0)
        self.assertEqual(len([v for v in parts[0]['gpu_activity']['jobs'] if v['job'] == m.JOB]), 1)

    def test_existing_scientific_evidence_cannot_be_cleared(self):
        for key, value in [('last_step', 4), ('curves', {'val/lpips': [[4, .6]]}), ('gate_passed', True), ('evaluations', [{'id': 'forged'}])]:
            parts = self.parts();parts[1][m.RID] = dict(source_sha256=m.base.SOURCE, config_sha256=m.base.CONFIG, **{key: value})
            before = copy.deepcopy(parts[:2])
            with patch.object(m, 'reviewed_failure', return_value=(self.binding, self.snapshot, self.verify(), [])):
                with self.assertRaises(ValueError):m.integrate(WORKSPACE, *parts, policy={})
            self.assertEqual(parts[:2], before)


if __name__ == '__main__':unittest.main()
