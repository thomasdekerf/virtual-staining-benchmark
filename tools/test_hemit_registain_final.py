"""Temporary RegiStain metadata fixtures; no tensors, training imports or saved scores."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

from hemit_expansion_final import (CHANNELS, COUNTS, REGISTAIN_CAPACITY, REGISTAIN_COUNTS,
    load_profile, qualify_final, recipe_digest, registain_shapes, replay_registain, sha, verify_registain_gate)


def fixture_history():
    """Independent step/cycle simulation, rather than the site's analytic events."""
    g = d = r = fresh = bad = 0; rows = []
    def record(round_number, cycle):
        nonlocal fresh, bad
        eligible = round_number >= 150
        if eligible:
            fresh += 1; bad = max(0, fresh - 1)
        rows.append(dict(step=g+d+r, native_schedule=dict(round=round_number, phase='GD', cycle=cycle,
            generator_substep=0, g_steps=g, d_steps=d, r_steps=r),
            validation=dict(lpips=.2 if not rows else .3, samples=630),
            native_reference_complete=eligible, post_native_validation_checks=fresh, bad_checks=bad))
        return bad == 8
    for epoch in range(160):
        block = max(int(6000*.9**epoch),500)
        for cycle in range(block):
            g += max(3,12-d//4000); d += 1
            if d%100 == 0 and cycle != block-1:
                if record(epoch,cycle+1): return rows
        r += block
        if record(epoch+1,0): return rows
    raise AssertionError('Synthetic full-reference fixture did not reach fresh patience')


class RegiStainFinalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.ready=dict(ready=True,dataset='HEMIT',split_counts=COUNTS,
            manifest_paths={s:'manifests/'+s+'.csv'for s in COUNTS},
            manifest_sha256={s:c*64 for s,c in zip(COUNTS,'abc')},normalization_sha256='d'*64)
        self.cfg=dict(seed=42,model=dict(name='registain',in_channels=3,out_channels=3),output_dir='/remote/runs/registain',
            data=dict(task='he_to_mif',dataset='HEMIT',target_space='mif',target_channels=list(CHANNELS),unpaired=False,
                crop_size=256,geometry='native_pixels',target_mpp=None,normalization=dict(path='normalization.json',sha256='d'*64),
                **{s+'_manifest':self.ready['manifest_paths'][s]for s in COUNTS}),
            train=dict(until_plateau=True,min_lr_ratio=1.,max_steps=771010,native_rounds=150,batch_size=1,amp='fp32',
                schedule='constant',learning_rates=dict(G=1e-4,D=1e-5,R=1e-4)),
            validation=dict(lpips=True,fp32=True,unpadded=True,selection_metric='lpips',selection_mode='min',
                early_stopping=dict(enabled=True,patience=8,min_delta=.0001,warmup_checks=0)),
            loss=dict(name='native_registain',berhu_delta_std_ratio=.2,tv_weight=.02,gan_weight=50.,ncc_window=20,ncc_epsilon=.001,flow_grad_l2_weight=1.),
            registain_protocol=dict(source_normalization='full_field_scalar_zscore_eps1e-5_raw_uint8',white_target_filter=False,
                native_update_counts=REGISTAIN_COUNTS,fresh_round_start=0),
            paired_protocol=dict(task='he_to_mif',target_space='mif',target_channels=list(CHANNELS),world_size=4,split_counts=COUNTS,
                manifest_sha256=self.ready['manifest_sha256'],lpips_interpretation='image_feature_distance_on_normalized_mif_channels',
                metric_protocol='UNIT METADATA FIXTURE, no public scientific scores',native_schedule_continuation=dict(
                    minimum=dict(kind='alternating_rounds',horizon=150,patience=8,native_update_counts=REGISTAIN_COUNTS))))
        self.task=dict(model='registain',run_dir=self.cfg['output_dir'],source_sha256='e'*64,per_task_gpus=4,scientific_config_sha256=recipe_digest(self.cfg))
        self.profile=dict(kind='registain',source_sha256='e'*64,controller_sha256='f'*64,model_names=dict(registain='registain'),
            verify_gate=lambda gate,task,cfg:verify_registain_gate(gate,task,cfg,'e'*64,'f'*64))
        self.gate=dict(passed=True,source_sha256='e'*64,controller_sha256='f'*64,scientific_config_sha256=recipe_digest(self.cfg),
            world_size=4,validation_tiles_recomputed=9,production_quality_result=False,full_width=True,actual_model_tensor_update=True,
            actual_learned_optimizer_resume=True,capacity=REGISTAIN_CAPACITY,actual_adam_counters=dict(G=2,D=2,R=2),rank_rng_states=4,
            rank_G_buffer_states=4,technical_only=True,production_initialization_authorized=False,resume=True,positive_learning_rate=True,
            exact_optimizer_and_rng_restore=True,positive_learning_rates=dict(G=1e-4,D=1e-5,R=1e-4),recipe=copy.deepcopy(self.cfg),
            checkpoint_sha256='1'*64,first_leg_receipt_sha256='2'*64,second_leg_receipt_sha256='3'*64,
            native_learned_evidence={},parameter_proof_before={},parameter_proof_after={},optimizer_proof={},actual_changed_named_parameters={})
        for branch,params in registain_shapes().items():
            self.gate['native_learned_evidence'][branch]=dict(parameters=REGISTAIN_CAPACITY[branch],actual_optimizer_steps=2,
                learning_rate=self.gate['positive_learning_rates'][branch],states=[dict(name=n,shape=s,step=2,finite=True,moment_shapes=[s,s])for n,s in params.items()])
            self.gate['parameter_proof_before'][branch]={n:dict(shape=s,sha256='a'*64)for n,s in params.items()}
            self.gate['parameter_proof_after'][branch]={n:dict(shape=s,sha256='b'*64)for n,s in params.items()}
            self.gate['optimizer_proof'][branch]={n:dict(step=2,exp_avg_sha256='c'*64,exp_avg_sq_sha256='d'*64)for n in params}
            self.gate['actual_changed_named_parameters'][branch]=list(params)
        self.history=fixture_history();self.proof=replay_registain(self.cfg,self.history);self.files={}
        self.write('history.jsonl',''.join(json.dumps(r)+'\n'for r in self.history),raw=True)
        self.status=dict(complete=True,budget_pause=False,native_reference_complete=True,step=self.proof['last_full_validation_position'],
            native_schedule=self.proof['native_schedule'],post_native_validation_checks=9,bad_rounds=8,best_metric=.2,best_step=1300,world_size=4)
        self.write('status.json',self.status)
        self.write('training_source.json',dict(source_sha256='e'*64,scientific_config_sha256=recipe_digest(self.cfg),controller_sha256='f'*64,
            world_size=4,model='registain',dataset='HEMIT'))
        self.report=dict(checkpoint='/remote/runs/registain/best.pt',checkpoint_sha256='4'*64,position=dict(global_step=1300),source_sha256='e'*64,
            protocol=copy.deepcopy(self.cfg['paired_protocol']),clinical_score_evaluation=False,metric_protocol=self.cfg['paired_protocol']['metric_protocol'],
            evaluation_seconds=1.,full_split_counts=dict(val=630,test=945),full_splits={s:self.split(s)for s in ('val','test')})
        self.write('final_evaluation.json',self.report)
        self.marker=dict(passed=True,adequate=True,source_sha256='e'*64,scientific_config_sha256=recipe_digest(self.cfg),test_used_for_selection=False,
            native_rounds=self.proof['native_schedule']['round'],post_native_validation_checks=9,bad_checks=8,patience=8,
            global_step=self.proof['last_full_validation_position'],native_schedule=self.proof['native_schedule'],selected_best=.2,selected_best_step=1300,
            selected_checkpoint_sha256='4'*64)
        self.rebind()

    def write(self,name,value,raw=False):
        p=self.root/name;p.write_text(value if raw else json.dumps(value));self.files[name]=p

    def rebind(self):
        for field,name in [('final_report_sha256','final_evaluation.json'),('history_sha256','history.jsonl'),('final_status_sha256','status.json'),('training_source_sha256','training_source.json')]:
            self.marker[field]=sha(self.files[name])
        self.write('native_schedule_completion.json',self.marker)

    def split(self,split):
        n=COUNTS[split];metrics=dict(mae=.02,psnr=30.,ssim=.8,lpips=.21);channels={}
        for c in CHANNELS:
            metrics['pcc_valid_fraction_'+c]=1.;metrics['pcc_sum_per_tile_'+c]=.4
            channels[c]=dict(mae=.02,psnr=30.,ssim=.8,pcc_mean_defined_tiles=.4,pcc_defined_tiles=n,pcc_total_tiles=n)
        return dict(n=n,manifest_sha256=self.ready['manifest_sha256'][split],per_dataset={'HEMIT':dict(n=n,metrics=metrics,fluorescence_channels=channels)})

    def qualify(self):return qualify_final(self.task,self.cfg,self.files,self.gate,self.profile,self.ready,'UNIT ONLY',lambda p,label:dict(file=str(p),sha256=sha(p)))

    def test_independent_native_cycle_simulation_and_all_three_parameter_counts(self):
        self.assertEqual({b:sum(math.prod(s)for s in p.values())for b,p in registain_shapes().items()},REGISTAIN_CAPACITY)
        reference=next(r for r in self.history if r['native_schedule']['round']==150 and r['native_schedule']['cycle']==0)
        self.assertEqual(reference['step'],771010)
        self.assertEqual({b:reference['native_schedule'][b.lower()+'_steps']for b in REGISTAIN_COUNTS},REGISTAIN_COUNTS)
        self.assertEqual(self.proof['fresh_bad_checks_after_horizon'],8)
        self.assertGreater(len(self.history),1000)

    def test_full_native_history_gaps_phase_forgery_partial_validation_and_early_stop_rejected(self):
        for damage in ('gap','phase','Rcounter','partial','fresh','short'):
            rows=copy.deepcopy(self.history)
            if damage=='gap':rows.pop(3)
            if damage=='phase':rows[3]['native_schedule']['round']=150
            if damage=='Rcounter':rows[-1]['native_schedule']['r_steps']-=1
            if damage=='partial':rows[-1]['validation']['samples']=9
            if damage=='fresh':rows[-1]['bad_checks']=7
            if damage=='short':rows.pop()
            with self.subTest(damage=damage),self.assertRaises(ValueError):replay_registain(self.cfg,rows)

    def test_complete_pure_metadata_gate_rejects_missing_branch_state_and_false_roles(self):
        self.profile['verify_gate'](self.gate,self.task,self.cfg)
        for key,value in [('rank_rng_states',3),('production_initialization_authorized',True),('checkpoint_sha256','bad'),('exact_optimizer_and_rng_restore',False)]:
            gate=copy.deepcopy(self.gate);gate[key]=value
            with self.assertRaises(ValueError):self.profile['verify_gate'](gate,self.task,self.cfg)
        gate=copy.deepcopy(self.gate);gate['native_learned_evidence']['R']['states'].pop()
        with self.assertRaises(ValueError):self.profile['verify_gate'](gate,self.task,self.cfg)
        gate=copy.deepcopy(self.gate);next(iter(gate['optimizer_proof']['G'].values()))['step']=2.1
        with self.assertRaises(ValueError):self.profile['verify_gate'](gate,self.task,self.cfg)

    def test_final_report_only_scores_and_native_marker_raw_minimum_selection(self):
        result=self.qualify();self.assertEqual(len(result['evaluations']),2)
        self.assertEqual(result['evaluations'][0]['metrics']['mif_lpips'],.21)
        self.assertEqual(result['run_update']['native_minimum']['horizon'],150)
        self.assertEqual(result['run_update']['selected_position_units'],'optimizer updates')
        self.report['position']['global_step']=self.proof['last_full_validation_position'];self.write('final_evaluation.json',self.report);self.rebind()
        with self.assertRaises(ValueError):self.qualify()

    def test_status_and_source_hash_tampering_cannot_qualify(self):
        self.status['budget_pause']=True;self.write('status.json',self.status);self.rebind()
        with self.assertRaises(ValueError):self.qualify()
        self.status['budget_pause']=False;self.write('status.json',self.status);self.rebind();self.qualify()
        self.status['best_step']+=1;self.write('status.json',self.status);self.rebind()
        with self.assertRaises(ValueError):self.qualify()

    def test_actual_frozen_profile_is_loadable_without_torch_or_training_imports(self):
        workspace=Path(__file__).resolve().parents[2];base=workspace/'artifacts/hemit_expansion_20261127'
        if not(base/'registain_integration/source_freeze.json').exists():self.skipTest('External audited source package is not shipped with standalone site CI')
        plan_path=base/'prepared_registain/campaign.json';manifest=base/'registain_integration/source_freeze.json';review=base/'review/independent_source_review_registain.json'
        entry=dict(campaign_sha256=sha(plan_path),source_manifest=dict(path=str(manifest),sha256=sha(manifest)),independent_review=dict(path=str(review),sha256=sha(review)))
        before=set(sys.modules);profile=load_profile(workspace,entry,json.loads(plan_path.read_text()))
        self.assertEqual(profile['kind'],'registain');self.assertEqual(profile['model_names'],{'registain':'registain'})
        self.assertFalse(any(n=='torch'or n.startswith('torch.')or n.startswith('virtual_staining')for n in set(sys.modules)-before))


if __name__=='__main__':unittest.main()
