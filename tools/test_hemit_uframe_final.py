"""U-Frame native-epoch metadata fixtures; no model imports or scores saved."""
import copy
import json
from pathlib import Path
import sys
import unittest

from hemit_expansion_final import PROFILES, _extract, load_profile, recipe_digest, replay_uframe, sha
import test_hemit_expansion_final as base_tests


class UFrameFinalTests(unittest.TestCase):
    def test_only_the_actual_independently_reviewed_source_profile_is_enabled(self):
        self.assertEqual(PROFILES['818c76bb8f8edc26bd4eb13e70075b3c5412d44626ed7474d044d01fac9beb2f'],
            ('source_snapshot_uframe_v2/code','uframe_preparation/source_freeze_v2.json',
             'uframe_preparation/independent_model_campaign_review_v2.json','uframe'))

    def test_actual_profile_rehashes_all_source_and_extracts_metadata_without_torch(self):
        workspace=Path(__file__).resolve().parents[2]
        root=workspace/'artifacts/hemit_expansion_20261127'
        campaign=root/'prepared_uframe_v2/campaign.json'
        if not campaign.exists():self.skipTest('External model packet is not shipped with standalone site CI')
        plan=json.loads(campaign.read_text());profile=PROFILES[plan['source_sha256']]
        entry=dict(campaign_sha256=sha(campaign),
            source_manifest=dict(path=str(root/profile[1]),sha256=sha(root/profile[1])),
            independent_review=dict(path=str(root/profile[2]),sha256=sha(root/profile[2])))
        before=set(sys.modules);actual=load_profile(workspace,entry,plan)
        self.assertEqual(actual['kind'],'uframe')
        self.assertEqual(actual['model_names'],{'u_frame':'u_frame'})
        self.assertIn('native TRAIN region replacement',actual['metric_equivalence'])
        self.assertFalse(any(n=='torch'or n.startswith('torch.')or n.startswith('virtual_staining')for n in set(sys.modules)-before))

    def setUp(self):
        self.f = base_tests.ExpandedFinalTests()
        self.f.setUp()
        self.addCleanup(self.f.tmp.cleanup)
        f = self.f
        f.cfg['model'] = dict(name='u_frame', in_channels=3, out_channels=3)
        f.cfg['output_dir'] = '/remote/runs/u_frame'
        f.cfg['data'].update(unpaired=False, sampling='uframe_native_region_weighted')
        f.cfg['train'] = dict(until_plateau=True, min_lr_ratio=.05, epochs=80, max_steps=148640,
            validate_every=1858, reference_steps_per_epoch=1858, batch_size=2, amp='fp32',
            lr=.0002, betas=[.5,.999], weight_decay=.0001,
            schedule='native_uframe_40_constant40_decay_then_positive_stage')
        f.cfg['validation']['early_stopping'] = dict(enabled=True, patience=8, min_delta=.0001, warmup_checks=80)
        f.cfg['uframe'] = dict(input_dim=3, gamma=0., lr=.0002, n_epochs=40, n_epochs_decay=40,
            input_size=256, overlap_size=64, tolerance=512, context_border=128, region_count=3717,
            iterations_minimum=2000, original_batch_size=2, post_native_lr_ratio=.05)
        f.cfg['paired_protocol']['native_schedule_continuation'] = dict(horizon=148640, native_epochs=80,
            steps_per_native_epoch=1858, fresh_full_validation_patience=8, horizon_is_not_a_cap=True)
        f.task.update(model='u_frame',run_dir=f.cfg['output_dir'])
        f.profile.update(kind='uframe',model_names={'u_frame':'u_frame'})
        self.rows = [dict(epoch=i,completed_epoch=i,step=i*1858,
            validation=dict(lpips=.2 if i==1 else .3,samples=630),
            best_lpips=.2,best_step=1858,bad_checks=max(0,i-80),
            native_schedule_phase='post_native_positive_refinement' if i>=80 else 'native_40_constant_40_decay',
            position_units='completed_native_epochs_1based') for i in range(1,89)]
        self.bind()

    def bind(self):
        from hemit_expansion_final import recipe_digest, sha
        f = self.f
        f.task['scientific_config_sha256'] = recipe_digest(f.cfg)
        f.gate['recipe'] = copy.deepcopy(f.cfg)
        f.write('history.jsonl',''.join(json.dumps(r)+'\n'for r in self.rows),raw=True)
        self.proof = replay_uframe(f.cfg,self.rows)
        f.write('status.json',dict(complete=True,early_stop=True,budget_pause=False,world_size=4,
            step=88*1858,global_step=88*1858,completed_epochs=88,sampler_epoch=88,batch_offset=0,
            native_schedule_phase='post_native_positive_refinement',native_epochs=80,best_metric=.2,
            best_step=1858,best_epoch=1,bad_rounds=8,validation_checks=88))
        f.write('training_source.json',dict(world_size=4,model='u_frame',dataset='HEMIT',source_sha256='e'*64,
            scientific_config_sha256=recipe_digest(f.cfg),controller_sha256='f'*64))
        f.report.update(checkpoint='/remote/runs/u_frame/best.pt',position=dict(global_step=1858,epoch=1),
            protocol=copy.deepcopy(f.cfg['paired_protocol']))
        f.write('final_evaluation.json',f.report)
        native_marker = {k:self.proof[k]for k in ('adequate','native_epochs','completed_full_epochs',
            'steps_per_native_epoch','full_validation_checks','fresh_bad_checks_after_horizon','patience',
            'selected_best','selected_best_step','test_used_for_selection')}
        f.completion.update(scientific_config_sha256=recipe_digest(f.cfg),adequacy=native_marker)
        f.rebind()

    def test_all80_native_epochs_and_fresh8_full_checks_are_replayed(self):
        self.assertEqual(self.proof['minimum']['horizon'],80)
        self.assertEqual(self.rows[79]['step'],148640)
        self.assertEqual(self.proof['fresh_bad_checks_after_horizon'],8)
        for damage in ('short','gap','partial','axis','counter','phase','after_terminal'):
            rows=copy.deepcopy(self.rows)
            if damage=='short': rows.pop()
            if damage=='gap': rows.pop(15)
            if damage=='partial': rows[-1]['validation']['samples']=9
            if damage=='axis': rows[0]['epoch']=0
            if damage=='counter': rows[-1]['step']-=1
            if damage=='phase': rows[79]['native_schedule_phase']='native_40_constant_40_decay'
            if damage=='after_terminal': rows.append(copy.deepcopy(rows[-1]))
            with self.subTest(damage=damage),self.assertRaises(ValueError): replay_uframe(self.f.cfg,rows)

    def test_recent_improvement_does_not_complete_fresh_patience(self):
        rows=copy.deepcopy(self.rows)
        rows[-1].update(validation=dict(lpips=.1,samples=630),best_lpips=.1,best_step=88*1858,bad_checks=0)
        with self.assertRaises(ValueError): replay_uframe(self.f.cfg,rows)

    def test_raw_best_selection_is_independent_of_stopping_min_delta(self):
        rows=copy.deepcopy(self.rows)
        rows[-1].update(validation=dict(lpips=.19999,samples=630),best_lpips=.19999,best_step=88*1858)
        proof=replay_uframe(self.f.cfg,rows)
        self.assertEqual(proof['fresh_bad_checks_after_horizon'],8)
        self.assertEqual(proof['selected_best'],.19999)
        self.assertEqual(proof['selected_best_step'],88*1858)

    def test_full_final_uses_report_metrics_and_completed_epoch_without_plus_one(self):
        result=self.f.qualify()
        self.assertEqual(len(result['evaluations']),2)
        self.assertEqual(result['evaluations'][0]['metrics']['mif_lpips'],.2)
        self.assertEqual(result['run_update']['selected_completed_epoch'],1)
        self.assertEqual(result['run_update']['last_epoch'],88)
        self.assertEqual(result['run_update']['selected_position_units'],'completed native epochs (one-based)')
        self.f.report['position']['epoch']=2
        self.f.write('final_evaluation.json',self.f.report);self.f.rebind()
        with self.assertRaises(ValueError): self.f.qualify()

    def test_rehashed_marker_or_status_cannot_claim_partial_native_state(self):
        for damage in ('completed','best','marker','budget','gate'):
            status=json.loads(self.f.files['status.json'].read_text())
            if damage=='completed': status['completed_epochs']=87
            if damage=='best': status['best_step']=88*1858
            if damage=='budget': status['budget_pause']=True
            if damage=='gate': self.f.gate['actual_learned_optimizer_resume']=False
            if damage=='marker': self.f.completion['adequacy']['native_epochs']=79
            self.f.write('status.json',status);self.f.rebind()
            with self.subTest(damage=damage),self.assertRaises(ValueError): self.f.qualify()
            self.bind();self.f.gate['actual_learned_optimizer_resume']=True

    def test_topology_schedule_and_sampler_cannot_be_shrunk(self):
        for path,value in [('region_count',3716),('tolerance',768),('n_epochs_decay',20)]:
            cfg=copy.deepcopy(self.f.cfg);cfg['uframe'][path]=value
            with self.assertRaises(ValueError):replay_uframe(cfg,self.rows)
        cfg=copy.deepcopy(self.f.cfg);cfg['train']['epochs']=40
        with self.assertRaises(ValueError):replay_uframe(cfg,self.rows)

    def test_frozen_native_gate_extraction_requires_all_four_branches_without_model_imports(self):
        workspace=Path(__file__).resolve().parents[2]
        base=workspace/'artifacts/hemit_expansion_20261127'
        code=base/'source_snapshot_uframe_v2/code';manifest=base/'uframe_preparation/source_freeze_v2.json'
        if not manifest.exists():self.skipTest('External audited model source is not shipped with standalone site CI')
        frozen=json.loads(manifest.read_text());files={r['path']:r['sha256']for r in frozen['files']}
        for rel in ('scripts/uframe_gate.py','src/virtual_staining/train_uframe.py'):
            self.assertEqual(sha(code/rel),files[rel])
        checker=code/'scripts/uframe_gate.py';before=set(sys.modules)
        namespace=dict(Path=Path,sha256=sha,recipe_digest=recipe_digest,__file__=str(checker))
        _extract(code/'src/virtual_staining/train_uframe.py',namespace,{'NATIVE_EPOCHS','native_phase'})
        _extract(checker,namespace,{'CAPACITIES','hexsha','verify_gate'})
        task=dict(self.f.task,source_sha256=frozen['source_sha256'])
        receipt=dict(passed=True,source_sha256=task['source_sha256'],
            controller_sha256=sha(code/'scripts/run_hemit_uframe.py'),scientific_config_sha256=recipe_digest(self.f.cfg),
            world_size=4,validation_tiles_recomputed=9,positive_learning_rate=True,actual_learned_optimizer_resume=True,
            full_width=True,resume=True,actual_model_tensor_update=True,production_quality_result=False,
            first_leg_step=1,resumed_step=4,first_leg_checkpoint_sha256='1'*64,resumed_checkpoint_sha256='2'*64,
            native_learned_evidence={})
        for branch,(parameters,tensors)in namespace['CAPACITIES'].items():
            receipt['native_learned_evidence'][branch]=dict(parameters=parameters,parameter_states=tensors,
                min_optimizer_step=4,max_optimizer_step=4,learning_rates=[.0002],betas=[[.5,.999]],weight_decays=[.0001],
                native_completed_epochs=0,sampler_batch_offset=4,native_scheduler_position=0,native_reference_epochs=80,
                native_schedule_phase='native_40_constant_40_decay',learned_parameters_sha256='3'*64)
        receipt['native_learned_evidence']['rank_rng']=dict(scheme='stateless_epoch_rank_rng_v1',world_size=4,
            rank_states=4,loader_states=4,rank_rng_sha256='4'*64,loader_rng_sha256='5'*64)
        receipt['native_learned_evidence']['rank_buffers']=dict(ranks=4,registered_buffers=0,sha256='6'*64)
        namespace['verify_gate'](receipt,task,self.f.cfg)
        for damage in ('small_classifier','zero_adam','missing_rng','quality_score'):
            bad=copy.deepcopy(receipt)
            if damage=='small_classifier':bad['native_learned_evidence']['dis_b']['parameters']=1
            if damage=='zero_adam':bad['native_learned_evidence']['gen_b']['min_optimizer_step']=0
            if damage=='missing_rng':bad['native_learned_evidence']['rank_rng']['rank_states']=3
            if damage=='quality_score':bad['production_quality_result']=True
            with self.subTest(damage=damage),self.assertRaises(ValueError):namespace['verify_gate'](bad,task,self.f.cfg)
        self.assertFalse(any(n=='torch'or n.startswith('torch.')or n.startswith('virtual_staining')for n in set(sys.modules)-before))


if __name__=='__main__':unittest.main()
