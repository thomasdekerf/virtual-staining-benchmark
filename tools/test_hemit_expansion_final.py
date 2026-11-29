"""Temporary metadata fixtures test rejection paths; no benchmark scores saved."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from hemit_expansion_final import (
    CHANNELS, COUNTS, _extract, declared_supersessions, qualify_final, recipe_digest, replay_adequacy, sha,
)


class ExpandedFinalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ready = dict(ready=True, dataset='HEMIT', split_counts=COUNTS,
            manifest_paths={s: 'manifests/' + s + '.csv' for s in COUNTS},
            manifest_sha256={s: char * 64 for s, char in zip(COUNTS, 'abc')}, normalization_sha256='d' * 64)
        self.cfg = dict(seed=42, model=dict(name='pyramid_resnet'), output_dir='/remote/runs/pyramid',
            data=dict(task='he_to_mif', dataset='HEMIT', target_space='mif',
                target_channels=list(CHANNELS), crop_size=256, geometry='native_pixels', target_mpp=None,
                normalization=dict(path='normalization.json', sha256='d' * 64),
                **{s + '_manifest': self.ready['manifest_paths'][s] for s in COUNTS}),
            train=dict(until_plateau=True, min_lr_ratio=.05, epochs=2, max_steps=20, validate_every=1),
            validation=dict(lpips=True, fp32=True, unpadded=True, selection_metric='lpips', selection_mode='min',
                early_stopping=dict(enabled=True, patience=8, min_delta=.0001, warmup_epochs=2, reset_during_warmup=True)),
            paired_protocol=dict(task='he_to_mif', target_space='mif', target_channels=list(CHANNELS),
                world_size=4, split_counts=COUNTS, manifest_sha256=self.ready['manifest_sha256'],
                lpips_interpretation='image_feature_distance_on_normalized_mif_channels',
                metric_protocol='UNIT FIXTURE: numeric channels; no scientific scores claimed',
                native_schedule_continuation=dict(minimum=dict(kind='epochs', horizon=2, patience=8))))
        self.task = dict(model='pyramid', per_task_gpus=4, run_dir=self.cfg['output_dir'],
            source_sha256='e' * 64, scientific_config_sha256=recipe_digest(self.cfg))
        self.history = [dict(epoch=i, global_step=i, validation=dict(lpips=.2 if i == 1 else .3, samples=630)) for i in range(1, 11)]
        self.profile = dict(kind='v1', source_sha256='e' * 64, model_names=dict(pyramid='pyramid_resnet'),
            controller_sha256='f' * 64, verify_gate=self.fixture_gate)
        self.gate = dict(passed=True, world_size=4, validation_tiles_recomputed=9,
            positive_learning_rate=True, actual_learned_optimizer_resume=True,
            source_sha256=self.task['source_sha256'], recipe=copy.deepcopy(self.cfg))
        self.files = {}
        self.write('history.jsonl', '\n'.join(json.dumps(r) for r in self.history) + '\n', raw=True)
        self.write('status.json', dict(complete=True, early_stop=True, budget_pause=False, epoch=10, step=10))
        self.write('training_source.json', dict(world_size=4, model='pyramid', dataset='HEMIT',
            source_sha256='e' * 64, scientific_config_sha256=self.task['scientific_config_sha256'], controller_sha256='f' * 64))
        self.report = dict(checkpoint='/remote/runs/pyramid/best.pt', checkpoint_sha256='1' * 64,
            position=dict(epoch=0, global_step=1), source_sha256='e' * 64,
            protocol=copy.deepcopy(self.cfg['paired_protocol']), full_split_counts=dict(val=630, test=945),
            clinical_score_evaluation=False, metric_protocol=self.cfg['paired_protocol']['metric_protocol'], evaluation_seconds=5.,
            full_splits={s: self.split(s) for s in ('val', 'test')})
        self.write('final_evaluation.json', self.report)
        self.completion = dict(complete=True, test_used_for_selection=False, source_sha256='e' * 64,
            scientific_config_sha256=self.task['scientific_config_sha256'],
            selected_checkpoint_sha256='1' * 64, final_report_sha256=sha(self.files['final_evaluation.json']),
            history_sha256=sha(self.files['history.jsonl']), adequacy=dict(adequate=True,
                last_full_validation_position=10, full_validation_checks=10, fresh_bad_checks_after_horizon=8,
                original_patience=8, test_used_for_selection=False, validation_field_count=630,
                minimum=copy.deepcopy(self.cfg['paired_protocol']['native_schedule_continuation']['minimum'])))
        self.write('training_complete.json', self.completion)

    @staticmethod
    def fixture_gate(gate, task, cfg):
        # Production uses only the extracted, exact reviewed source verifiers.
        if not (gate.get('passed') is True and gate.get('world_size') == 4
                and gate.get('validation_tiles_recomputed') == 9
                and gate.get('positive_learning_rate') is True
                and gate.get('actual_learned_optimizer_resume') is True):
            raise ValueError('UNIT FIXTURE native gate incomplete')

    def split(self, split):
        n = COUNTS[split]
        channels = {c: dict(mae=.02, psnr=30., ssim=.8, pcc_mean_defined_tiles=.4,
            pcc_defined_tiles=n - 1, pcc_total_tiles=n) for c in CHANNELS}
        metrics = dict(mae=.02, psnr=30., ssim=.8, lpips=.2)
        for c in CHANNELS:
            metrics['pcc_valid_fraction_' + c] = (n - 1) / n
            metrics['pcc_sum_per_tile_' + c] = .4 * (n - 1) / n
        return dict(n=n, manifest_sha256=self.ready['manifest_sha256'][split],
            per_dataset={'HEMIT': dict(n=n, metrics=metrics, fluorescence_channels=channels)})

    def write(self, name, value, raw=False):
        path = self.root / name
        path.write_text(value if raw else json.dumps(value))
        self.files[name] = path

    def qualify(self):
        return qualify_final(self.task, self.cfg, self.files, self.gate, self.profile,
            self.ready, 'unit-test-only', lambda p, label: dict(file=str(p), sha256=sha(p), label=label))

    def rebind(self):
        self.completion['final_report_sha256'] = sha(self.files['final_evaluation.json'])
        self.completion['history_sha256'] = sha(self.files['history.jsonl'])
        self.write('training_complete.json', self.completion)

    def test_only_final_report_supplies_scores_and_conditional_pcc_coverage(self):
        result = self.qualify()
        self.assertTrue(result['run_update']['training_complete'])
        self.assertEqual(len(result['evaluations']), 2)
        self.assertEqual(result['evaluations'][0]['metrics']['mif_lpips'], .2)
        self.assertNotEqual(result['evaluations'][0]['metrics']['mif_lpips'], self.history[-1]['validation']['lpips'])
        self.assertEqual(result['evaluations'][0]['coverage']['mif_DAPI_pcc'], 629)
        self.assertEqual(result['evaluations'][0]['fluorescence_channels']['DAPI']['pcc_undefined_tiles'], 1)

    def test_partial_reports_and_clinical_rgb_metrics_rejected_even_when_rehashed(self):
        for damage in ('partial', 'manifest', 'clinical', 'lab', 'channels'):
            with self.subTest(damage=damage):
                report = copy.deepcopy(self.report)
                if damage == 'partial': report['full_splits']['test']['n'] = 944
                if damage == 'manifest': report['full_splits']['test']['manifest_sha256'] = '0' * 64
                if damage == 'clinical': report['clinical_score_evaluation'] = True
                if damage == 'lab': report['full_splits']['val']['per_dataset']['HEMIT']['metrics']['delta_e76'] = 1.
                if damage == 'channels': report['full_splits']['val']['per_dataset']['HEMIT']['fluorescence_channels']['DAPI']['pcc_defined_tiles'] = 631
                self.write('final_evaluation.json', report); self.rebind()
                with self.assertRaises(ValueError): self.qualify()

    def test_budget_stop_or_missing_native_gate_never_becomes_final(self):
        for damage in ('budget', 'hard_cap', 'not_complete', 'zero_lr', 'not_resumed', 'partial_gate'):
            with self.subTest(damage=damage):
                self.gate.update(positive_learning_rate=True, actual_learned_optimizer_resume=True, validation_tiles_recomputed=9)
                status = dict(complete=True, early_stop=True, budget_pause=False, epoch=10, step=10)
                if damage == 'budget': status['budget_pause'] = True
                if damage == 'hard_cap': status['early_stop'] = False
                if damage == 'not_complete': status['complete'] = False
                if damage == 'zero_lr': self.gate['positive_learning_rate'] = False
                if damage == 'not_resumed': self.gate['actual_learned_optimizer_resume'] = False
                if damage == 'partial_gate': self.gate['validation_tiles_recomputed'] = 8
                self.write('status.json', status)
                with self.assertRaises(ValueError): self.qualify()

    def test_checkpoint_source_controller_or_history_tampering_rejected(self):
        self.write('history.jsonl', json.dumps(self.history[0]) + '\n', raw=True)
        with self.assertRaises(ValueError): self.qualify()
        self.rebind()
        with self.assertRaises(ValueError): self.qualify()
        self.write('history.jsonl', '\n'.join(json.dumps(r) for r in self.history) + '\n', raw=True); self.rebind()
        origin = json.loads(self.files['training_source.json'].read_text()); origin['controller_sha256'] = '0' * 64
        self.write('training_source.json', origin)
        with self.assertRaises(ValueError): self.qualify()

    def test_missing_middle_epochs_or_recent_improvement_breaks_patience(self):
        for rows in (self.history[:1] + self.history[2:], self.history[:-1] + [dict(epoch=10, validation=dict(lpips=.1, samples=630))]):
            with self.assertRaises(ValueError): replay_adequacy(self.cfg, rows, 'v1')

    def test_undefined_pcc_cannot_be_filled_with_fake_zero(self):
        row = self.report['full_splits']['test']['per_dataset']['HEMIT']['fluorescence_channels']['CD3']
        row.update(pcc_defined_tiles=0, pcc_mean_defined_tiles=0.)
        self.write('final_evaluation.json', self.report); self.rebind()
        with self.assertRaises(ValueError): self.qualify()
        row['pcc_mean_defined_tiles'] = None
        self.report['full_splits']['test']['per_dataset']['HEMIT']['metrics'].update(
            pcc_valid_fraction_CD3=0., pcc_sum_per_tile_CD3=0.)
        self.write('final_evaluation.json', self.report); self.rebind()
        result = self.qualify()
        self.assertNotIn('mif_CD3_pcc', result['evaluations'][1]['metrics'])
        self.assertEqual(result['evaluations'][1]['coverage']['mif_CD3_pcc'], 0)

    def test_two_stage_minimum_and_fresh_phase_two_patience(self):
        cfg = copy.deepcopy(self.cfg)
        cfg['train'].pop('epochs'); cfg['train'].update(max_steps=30000, stage_steps=[20000, 10000], validate_every=2000)
        cfg['paired_protocol']['native_schedule_continuation']['minimum'] = dict(kind='stages', horizon=30000, patience=8, stage_updates=[20000, 10000])
        rows = [dict(step=s, stage=1, stage_step=s, validation=dict(lpips=.3, samples=630)) for s in range(2000, 20001, 2000)]
        rows += [dict(step=20000+s, stage=2, stage_step=s, validation=dict(lpips=.2 if s==2000 else .3, samples=630)) for s in range(2000, 26001, 2000)]
        self.assertTrue(replay_adequacy(cfg, rows, 'v2')['adequate'])
        with self.assertRaises(ValueError): replay_adequacy(cfg, rows[:-1], 'v2')

    def test_dgr_exact_twelve_check_policy_cannot_qualify_after_eight(self):
        cfg = copy.deepcopy(self.cfg)
        cfg['model']['name'] = 'dgr'; cfg['train'].pop('epochs')
        cfg['train'].update(max_steps=20000, validate_every=500)
        cfg['validation']['early_stopping'].update(patience=12, warmup_checks=40)
        cfg['paired_protocol']['native_schedule_continuation']['minimum'] = dict(
            kind='updates', horizon=20000, guard_field='warmup_checks', patience=12)
        rows = [dict(step=s, validation=dict(lpips=.2 if s == 500 else .3, samples=630))
            for s in range(500, 26001, 500)]
        with self.assertRaises(ValueError): replay_adequacy(cfg, rows[:-4], 'v2')
        proof = replay_adequacy(cfg, rows, 'v2')
        self.assertEqual(proof['fresh_bad_checks_after_horizon'], 12)
        self.assertEqual(proof['minimum']['patience'], 12)
        # Altering only the declared minimum may not weaken the actual stopper.
        cfg['paired_protocol']['native_schedule_continuation']['minimum']['patience'] = 8
        with self.assertRaises(ValueError): replay_adequacy(cfg, rows, 'v2')

    def test_mcs_epoch_final_requires_exact_twelve_check_marker(self):
        self.cfg['model']['name'] = 'mcs_stain'; self.cfg['output_dir'] = '/remote/runs/mcs_stain'
        self.cfg['train']['epochs'] = 200
        self.cfg['validation']['early_stopping'].update(patience=12, warmup_epochs=200)
        minimum = dict(kind='epochs', horizon=200, guard_field='warmup_epochs', patience=12)
        self.cfg['paired_protocol']['native_schedule_continuation']['minimum'] = minimum
        self.task.update(model='mcs_stain', run_dir=self.cfg['output_dir'], scientific_config_sha256=recipe_digest(self.cfg))
        self.profile.update(kind='v2', model_names=dict(mcs_stain='mcs_stain'))
        self.gate['recipe'] = copy.deepcopy(self.cfg)
        self.write('training_source.json', dict(world_size=4, model='mcs_stain', dataset='HEMIT',
            source_sha256='e' * 64, scientific_config_sha256=self.task['scientific_config_sha256'], controller_sha256='f' * 64))
        self.report.update(protocol=copy.deepcopy(self.cfg['paired_protocol']), checkpoint='/remote/runs/mcs_stain/best.pt')
        self.write('final_evaluation.json', self.report)
        self.completion['scientific_config_sha256'] = self.task['scientific_config_sha256']
        for end in (208, 212):
            rows = [dict(epoch=e, global_step=e, validation=dict(lpips=.2 if e == 1 else .3, samples=630))
                for e in range(1, end + 1)]
            self.write('history.jsonl', '\n'.join(json.dumps(r) for r in rows) + '\n', raw=True)
            self.write('status.json', dict(complete=True, early_stop=True, budget_pause=False, epoch=end, step=end))
            self.completion['adequacy'].update(minimum=minimum, last_full_validation_position=end,
                full_validation_checks=end, fresh_bad_checks_after_horizon=end-200, original_patience=12)
            self.rebind()
            if end == 208:
                with self.assertRaises(ValueError): self.qualify()
            else:
                self.assertTrue(self.qualify()['run_update']['native_adequacy_verified'])
        self.completion['adequacy']['original_patience'] = 8; self.rebind()
        with self.assertRaises(ValueError): self.qualify()

    def test_two_stage_policy_uses_declared_fresh_twelve_only_after_stage_two(self):
        cfg = copy.deepcopy(self.cfg); cfg['train'].pop('epochs')
        cfg['train'].update(max_steps=30000, stage_steps=[20000, 10000], validate_every=2000)
        cfg['validation']['early_stopping']['patience'] = 12
        cfg['paired_protocol']['native_schedule_continuation']['minimum'] = dict(
            kind='stages', horizon=30000, patience=12, stage_updates=[20000, 10000])
        rows = [dict(step=s, stage=1, stage_step=s, validation=dict(lpips=.3, samples=630)) for s in range(2000, 20001, 2000)]
        rows += [dict(step=20000+s, stage=2, stage_step=s, validation=dict(lpips=.2 if s == 2000 else .3, samples=630))
            for s in range(2000, 34001, 2000)]
        with self.assertRaises(ValueError): replay_adequacy(cfg, rows[:-4], 'v2')
        self.assertEqual(replay_adequacy(cfg, rows, 'v2')['fresh_bad_checks_after_horizon'], 12)

    def test_histdist_check_units_and_catalogue_outer_iteration_horizons(self):
        cfg = copy.deepcopy(self.cfg); cfg['train'].pop('epochs')
        cfg['train'].update(max_steps=30000, validate_every=1000,
            early_stopping=dict(enabled=True, patience=8, min_delta=.0001, warmup_epochs=30, reset_during_warmup=True))
        cfg['paired_protocol']['native_schedule_continuation']['minimum'] = dict(
            kind='updates', horizon=30000, guard_field='warmup_epochs', early_stopping_parent='train', patience=8)
        rows = [dict(step=s, validation=dict(lpips=.2 if s == 1000 else .3, samples=630)) for s in range(1000, 38001, 1000)]
        with self.assertRaises(ValueError): replay_adequacy(cfg, rows[:-1], 'v2')
        self.assertEqual(replay_adequacy(cfg, rows, 'v2')['fresh_bad_checks_after_horizon'], 8)
        for model, horizon in (('munit', 1000000), ('u_gat_it', 1000000), ('stargan_v2', 100000)):
            c = copy.deepcopy(self.cfg); c['model']['name'] = model; c['train'].pop('epochs')
            c['train'].update(max_steps=horizon, validate_every=2000)
            c['native_translation'] = dict(native_horizon=horizon)
            c['validation']['early_stopping'].update(warmup_checks=horizon//2000)
            c['paired_protocol']['native_schedule_continuation'] = dict(horizon=horizon, fresh_full_validation_patience=8)
            history = [dict(step=s, validation=dict(lpips=.2 if s == 2000 else .3, samples=630))
                for s in range(2000, horizon+16001, 2000)]
            with self.assertRaises(ValueError): replay_adequacy(c, history[:-1], 'catalog')
            proof = replay_adequacy(c, history, 'catalog')
            self.assertEqual(proof['last_full_validation_position'], horizon+16000)
            self.assertEqual(proof['fresh_bad_checks_after_horizon'], 8)

    def test_ast_metadata_checker_refuses_training_import(self):
        path = self.root / 'checker.py'
        path.write_text('def verify():\n import torch\n return True\n')
        with self.assertRaises(ValueError): _extract(path, {}, {'verify'})

    def test_only_declared_failed_unscored_cyclegan_is_superseded(self):
        old = self.root / 'old.json'; new = self.root / 'new.json'; failure = self.root / 'failure.json'
        old.write_text(json.dumps(dict(source_sha256='f88be5f1c9b90493313f08bc7606c3b9cda65383710468bd0e0df67d3081c14e', tasks=[dict(model='cyclegan')])))
        replacement = '23740b16cbef1096daac77e156f3c68d10c27ffe022cfbb2ff84744c0732cb29'
        new.write_text(json.dumps(dict(source_sha256=replacement, tasks=[dict(model='cyclegan')])))
        failure.write_text(json.dumps(dict(file='train-1684012_0.out', log='TypeError BFloat16', accounting='FAILED')))
        entry = dict(remote_root='/old', campaign=str(old), campaign_sha256=sha(old), superseded_models={
            'cyclegan':dict(replacement_remote_root='/new', failure_receipt=dict(path=str(failure),sha256=sha(failure)))})
        registry = dict(campaigns=[entry,dict(remote_root='/new',campaign=str(new),campaign_sha256=sha(new))])
        self.assertEqual(declared_supersessions(self.root,registry,{})['/old'],{'cyclegan'})
        prior={'hemit_dataset__cyclegan_seed42':dict(evaluations=[dict(rankable=True,source_sha256=replacement)])}
        self.assertEqual(declared_supersessions(self.root,registry,prior)['/old'],{'cyclegan'})
        prior['hemit_dataset__cyclegan_seed42']['evaluations'][0]['source_sha256']='f88be5f1c9b90493313f08bc7606c3b9cda65383710468bd0e0df67d3081c14e'
        with self.assertRaises(ValueError):declared_supersessions(self.root,registry,prior)
        entry['superseded_models']['cyclegan']['replacement_remote_root']='/absent'
        with self.assertRaises(ValueError):declared_supersessions(self.root,registry,{})


if __name__ == '__main__':
    unittest.main()
