"""Pure status/recipe fixtures run in standalone CI; actual artifact check is optional."""
from pathlib import Path
import copy
import json
import tempfile
import unittest
from unittest.mock import patch
from architecture_catalog import create_run
import hemit_ugatit_recovery_status as m

W=Path(__file__).resolve().parents[2]
def configuration():
    numeric=dict(schema=m.PRECISION,parameter_dtype='float32',forward_dtype='float32',backward_dtype='float32',scalar_loss_dtype='float32',gradient_collective_dtype='float64',optimizer_effective_gradient_dtype='float64',optimizer_first_moment_dtype='float64',optimizer_second_moment_dtype='float64',optimizer_update_arithmetic_dtype='float64',persistent_master_weights=False,optimizer='native_coupled_Adam',lr=.0001,betas=[.5,.999],eps=1e-8,weight_decay=.0001,gradient_clipping_added=False,native_rho_clipping=[0,1],loss_weights_changed=False,moment_repair=False,native_terminal_zero_update_preserved=True,post_native_lr=5e-6)
    return dict(seed=42,output_dir=m.ROOT+'/runs/u_gat_it',model=dict(name='u_gat_it',in_channels=3,out_channels=3),
        native_translation=dict(lr=.0001,betas=[.5,.999],weight_decay=.0001,native_horizon=1000000,light=False,base_channels=64,residual_blocks=4,global_D_layers=7,local_D_layers=5,adv_weight=1.,cycle_weight=10.,identity_weight=10.,cam_weight=1000.),
        train=dict(max_steps=1000000,lr=.0001,betas=[.5,.999],weight_decay=.0001,amp='fp32',schedule='native',until_plateau=True,min_lr_ratio=.05,batch_size=1,validate_every=2000),
        validation=dict(early_stopping=dict(enabled=True,patience=8,min_delta=.0001,warmup_checks=500)),
        data=dict(task='he_to_mif',dataset='HEMIT',target_space='mif',target_channels=list(m.CHANNELS),crop_size=256,geometry='native_pixels',unpaired=True,normalization=dict(sha256='34954cceca9922e7bda2bcd37f5929697c5e1ebd4d523656dbfac782e943f201')),
        paired_protocol=dict(world_size=4,split_counts=m.COUNTS,target_channels=list(m.CHANNELS),native_schedule_continuation=dict(horizon_is_not_a_cap=True),numerical_implementation=numeric,recovery_lineage=dict(initialization='fresh_seed42',previous_source_sha256=m.OLD_SOURCE,old_checkpoint_initialization_forbidden=True)),ugatit_numerical_precision=m.PRECISION)
def protocol():return dict(all_four_actual_shared_model_save_and_resume_proof_required=True,old_or_private_weight_reuse=False,nonfinite_state_repair=False,full_four_GPU_gate_required=True,gate_moment_dtype='float64',native_learned_parameters=670761088)

class UGATRecoveryStatus(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.workspace=Path(self.tmp.name)
        self.cfg=configuration();self.minimum=m.verify_recipe(self.cfg,protocol());proof=self.workspace/'proof.json';proof.write_text('{}')
        self.snapshot=dict(captured_utc='2026-12-02T08:30:16+00:00',read_only=True,no_models_loaded=True,queue=dict(returncode=0,stdout=m.JOB+'|UGAT|PENDING|0:00|(ReqNodeNotAvail)|gres/gpu:4|\n'))
        self.path=self.workspace/'snapshot.json';self.path.write_text(json.dumps(self.snapshot));state=self.workspace/'artifacts/new_datasets_20261125/campaign_state.json';state.parent.mkdir(parents=True);state.write_text(json.dumps(dict(latest_progress_snapshot=str(self.path),latest_progress_sha256=m.sha(self.path))))
        cfg=self.workspace/m.PACKAGE/'prepared_final/configs/u_gat_it.yml';cfg.parent.mkdir(parents=True);cfg.write_text(json.dumps(self.cfg))
        self.binding=dict(cfg=self.cfg,minimum=self.minimum,release=dict(released_utc='2026-12-02T08:26:18+00:00'),task=dict(scientific_config_sha256=m.recipe_digest(self.cfg)),paths=[proof])
        self.profile=patch.object(m,'reviewed_recovery',return_value=self.binding);self.profile.start();self.addCleanup(self.profile.stop)
        self.policy=dict(models={'u_gat_it':{'title':'Published UGAT','url':'https://example.test/paper'}},eligible_run_ids=[m.OLD_RID],status_only_run_ids=[],excluded_runs={'research':'outside scope'})
    def fixture(self):
        rows=[dict(model='u_gat_it',run_id=m.OLD_RID,status='failed',training_complete=False,evaluated=False,step=10001)]
        rows += [dict(model='other'+str(i),run_id='other'+str(i),status='evaluated',training_complete=True,evaluated=True)for i in range(33)]
        data=dict(hemit_campaign=dict(model_families=34,catalog_families=46,rows=rows,runs=copy.deepcopy(rows)),gpu_activity=dict(jobs=[]))
        old=dict(id=m.OLD_RID,model='u_gat_it',source_sha256=m.OLD_SOURCE,normalization={'method':'uint8/255'},last_step=10001,curves={'val/lpips':[[10000,.4]]},evaluations=[{'id':'historical','rankable':True,'metrics':{'lpips':.4}}],failure_diagnosis={'both_saved_optimizer_states_unsafe_to_resume':True})
        runs={m.OLD_RID:old}
        def register(run):runs[run['id']]=run;return run
        def fresh(rid,model,dataset,**kw):return create_run(rid,model,dataset,{'u_gat_it':'U-GAT-IT'},**kw)
        def source(p,label):return dict(file=str(Path(p).relative_to(self.workspace)),sha256=m.sha(p),label=label)
        return data,runs,register,fresh,source
    def integrate(self,parts):return m.integrate(self.workspace,*parts,snapshot_path=self.path,policy=self.policy)
    def test_native_capacity_and_full_reference(self):
        self.assertEqual(sum(m.CAPACITY.values()),670761088);self.assertEqual(self.minimum['horizon'],1000000);self.assertEqual(self.minimum['patience'],8)
    def test_new_status_only_record_preserves_entire_old_object(self):
        parts=self.fixture();data,runs,*_=parts;original=copy.deepcopy(runs[m.OLD_RID]);run=self.integrate(parts)['run']
        self.assertEqual(runs[m.OLD_RID],original);self.assertEqual(run['id'],m.RID);self.assertEqual(run['source_sha256'],m.SOURCE);self.assertEqual(run['state'],'Queued');self.assertEqual(run['last_step'],0)
        self.assertEqual(run['evaluations'],[]);self.assertEqual(run['curves'],{});self.assertFalse(run['gate_passed']);self.assertFalse(run['native_adequacy_verified']);self.assertFalse(run['training_complete']);self.assertEqual(data['hemit_campaign']['model_families'],34)
        row=next(r for r in data['hemit_campaign']['rows']if r['model']=='u_gat_it');self.assertEqual(row['run_id'],m.RID);self.assertEqual(row['prior_failed_run_id'],m.OLD_RID);self.assertEqual(data['gpu_activity']['hemit_running_gpus'],0);self.assertTrue(all(not s['file'].startswith('/')for s in run['sources']))
    def test_repeated_overlay_does_not_duplicate_GPU_job_or_family(self):
        parts=self.fixture();self.integrate(parts);self.integrate(parts);self.assertEqual(len([j for j in parts[0]['gpu_activity']['jobs']if j['job']==m.JOB]),1);self.assertEqual(parts[0]['hemit_campaign']['model_families'],34)
    def test_only_exact_policy_admission_and_no_score_authority(self):
        before=copy.deepcopy(self.policy);p=m.admitted_policy(self.policy,self.workspace);self.assertEqual(self.policy,before);self.assertEqual(set(p['eligible_run_ids'])-set(before['eligible_run_ids']),{m.RID});self.assertEqual(p['excluded_runs'],before['excluded_runs']);self.assertIn(m.RID,p['status_only_run_ids']);self.assertFalse(p['hemit_ugatit_recovery_status_review']['final_metrics_authorized'])
    def test_wrong_source_release_job_or_storage_proof_rejected(self):
        plan=dict(source_sha256=m.SOURCE);review=dict(passed=True,source_sha256=m.SOURCE,campaign_sha256=m.CAMPAIGN,ugatit_optimizer_moment_dtype='float64',fresh_from_scratch=True,old_checkpoint_reuse_forbidden=True,four_GPU_native_gate_required=True,four_rank_shared_model_save_resume_proof_required=True)
        release=dict(source_sha256=m.SOURCE,campaign_sha256=m.CAMPAIGN,task_job_ids=[m.JOB],released_utc='2026-12-02T08:26:18+00:00',fresh_from_scratch=True,old_checkpoint_reuse_forbidden=True,all_old_outputs_preserved=True,logical_models_added=0,storage_admission=dict(passed=True,owner_groups=75))
        self.assertTrue(m.verify_receipt_chain(plan,review,release))
        for field in ['source','job','storage']:
            bad=copy.deepcopy(release)
            if field=='source':bad['source_sha256']=m.OLD_SOURCE
            if field=='job':bad['task_job_ids']=['1684097_1']
            if field=='storage':bad['storage_admission']['passed']=False
            with self.assertRaises(ValueError):m.verify_receipt_chain(plan,review,bad)
    def test_running_allocation_is_checking_without_gate_or_production_claim(self):
        self.snapshot['queue']['stdout']=self.snapshot['queue']['stdout'].replace('|PENDING|','|RUNNING|');self.path.write_text(json.dumps(self.snapshot))
        state=self.workspace/'artifacts/new_datasets_20261125/campaign_state.json';value=json.loads(state.read_text());value['latest_progress_sha256']=m.sha(self.path);state.write_text(json.dumps(value))
        parts=self.fixture();run=self.integrate(parts)['run'];self.assertEqual(run['state'],'Training readiness check');self.assertFalse(run['gate_passed']);self.assertFalse(run['training_updates_claimed']);self.assertEqual(parts[0]['gpu_activity']['hemit_running_gpus'],4)
    def test_pre_release_or_absent_queue_cannot_create_progress(self):
        s=copy.deepcopy(self.snapshot);s['captured_utc']='2026-12-02T08:20:00+00:00'
        with self.assertRaises(ValueError):m.observed_queue(s,self.binding)
        s=copy.deepcopy(self.snapshot);s['queue']['stdout']=''
        with self.assertRaises(ValueError):m.observed_queue(s,self.binding)
    def test_wrong_GPU_count_or_held_state_rejected(self):
        for before,after in [('gres/gpu:4','gres/gpu:2'),('ReqNodeNotAvail','JobHeldUser')]:
            s=copy.deepcopy(self.snapshot);s['queue']['stdout']=s['queue']['stdout'].replace(before,after)
            with self.assertRaises(ValueError):m.observed_queue(s,self.binding)
    def test_wrong_horizon_precision_rank_or_unpaired_recipe_rejected(self):
        for field in ['horizon','precision','rank','unpaired']:
            cfg=copy.deepcopy(self.cfg);policy=protocol()
            if field=='horizon':cfg['train']['max_steps']=4
            if field=='precision':cfg['paired_protocol']['numerical_implementation']['optimizer_second_moment_dtype']='float32'
            if field=='rank':policy['all_four_actual_shared_model_save_and_resume_proof_required']=False
            if field=='unpaired':cfg['data']['unpaired']=False
            with self.assertRaises(ValueError):m.verify_recipe(cfg,policy)
    def test_scores_old_curves_or_old_position_under_newID_rejected(self):
        for key,value in [('evaluations',[dict(id='forged',rankable=True)]),('curves',{'val/lpips':[[10000,.1]]}),('last_step',10001)]:
            parts=self.fixture();parts[1][m.RID]=dict(source_sha256=m.SOURCE,config_sha256=m.CONFIG,**{key:value})
            with self.assertRaises(ValueError):self.integrate(parts)
    def test_unbound_snapshot_rejected_before_mutation(self):
        parts=self.fixture();before=copy.deepcopy(parts[:2]);other=self.workspace/'other.json';other.write_text(self.path.read_text())
        with self.assertRaises(ValueError):m.integrate(self.workspace,*parts,snapshot_path=other,policy=self.policy)
        self.assertEqual(parts[:2],before)

class ActualPacket(unittest.TestCase):
    def test_all780_source_and_exact_actual_release_without_ML_imports(self):
        if not(W/m.PACKAGE/'prepared_final/campaign.json').exists():self.skipTest('External HPC packet is not shipped with standalone site CI')
        import sys
        before=set(sys.modules);b=m.reviewed_recovery(W);self.assertEqual(b['task']['model'],'u_gat_it');self.assertEqual(b['minimum']['horizon'],1000000)
        self.assertFalse(any(n=='torch'or n.startswith('torch.')or n.startswith('virtual_staining')for n in set(sys.modules)-before))
if __name__=='__main__':unittest.main()
