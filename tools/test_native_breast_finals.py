"""Temporary metadata fixtures only. These numbers never enter benchmark data."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import native_breast_finals as f


class NativeBCIFinalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.cfg=dict(seed=42,output_dir='/run/dgr',model=dict(name='dgr'),train=dict(max_steps=2),
            data=dict(dataset='BCI',datasets=['BCI'],marker='HER2',task='breast_he_to_ihc',crop_size=256,geometry='native_pixels'),
            validation=dict(fp32=True,aggregation='tile_mean',selection_metric='lpips'),
            paired_protocol=dict(split_counts=f.COUNTS,metric_protocol='FIXTURE: RGB',manifest_sha256=dict(train='a'*64,val='b'*64,test='c'*64)),
            breast_protocol=dict(split_counts=f.COUNTS,manifest_sha256=dict(train='a'*64,val='b'*64,test='c'*64)))
        self.task=dict(model='dgr',index=2,public_run_id='bci_native__dgr_HER2_20261130',source_sha256=f.SOURCE,run_dir='/run/dgr',code_dir='/native/code',scientific_config_sha256=f.native_digest(self.cfg))
        self.history=[dict(step=i,validation=dict(lpips=.2 if i==1 else .3,samples=585))for i in range(1,5)]
        self.adequacy=dict(adequate=True,minimum=dict(kind='updates',horizon=2,patience=2),last_full_validation_position=4,fresh_bad_checks_after_horizon=2,test_used_for_selection=False)
        self.profile=dict(tasks={self.task['public_run_id']:self.task},manifest=dict(files={'src/fixture.py':dict(sha256='d'*64,bytes=3)}),
            repair_review=dict(files={'evaluate_only.py':f.EVALUATOR}),replay=self.replay,verify_gate=self.gate,
            metric_review=dict(schema='fixture',comparison_protocol='FIXTURE native RGB',crop_size=256))
        self.raw=dict(run_id=self.task['public_run_id'],files={},source_check=dict(passed=True,actual_sha256=f.SOURCE,code_dir='/native/code',files=self.profile['manifest']['files']),
            selected_checkpoint=dict(exists=True,path='/run/dgr/best.pt',sha256='e'*64,identity_before=dict(bytes=123,nlink=1),identity_after=dict(bytes=123,nlink=1),read_only=True,no_deserialization=True),
            preflight=self.envelope(dict(passed=True,source_sha256=f.SOURCE,campaign_sha256=f.CAMPAIGN,split_counts=f.COUNTS,source_files_verified=760,native_asset_files_verified=21,paired_paths_verified=9746)),
            repair_runtime={'evaluate_only.py':dict(exists=True,sha256=f.EVALUATOR,text='fixture')},logs={})
        # A stubbed evaluator hash is confined to this temporary metadata fixture;
        # actual profile tests below independently bind the real source files.
        self.profile['repair_review']['files']={'policy.json':hashlib.sha256(b'fixture').hexdigest()}
        self.raw['repair_runtime']={'policy.json':dict(exists=True,sha256=hashlib.sha256(b'fixture').hexdigest(),text='fixture')}
        self.capture=dict(schema='native_breast_raw_capture_v1',captured_utc='fixture-only',read_only=True,no_model_imports=True,no_checkpoint_deserialization=True,records=[self.raw],queue=dict(returncode=0,stdout='1689671|eval|PENDING|0|(Priority)|gres/gpu:4|'))
        self.record=dict(captured_utc='fixture-only',files={})
        import yaml
        self.write('config.yml',yaml.safe_dump(self.cfg),raw=True)
        self.write('status.json',dict(complete=True,budget_pause=False,step=4))
        self.write('training_source.json',dict(source_sha256=f.SOURCE,controller_sha256=f.CONTROLLER,scientific_config_sha256=self.task['scientific_config_sha256'],world_size=4,model='dgr',dataset='BCI',code_dir='/native/code'))
        self.write('history.jsonl',''.join(json.dumps(r)+'\n'for r in self.history),raw=True)
        self.write('allocation_time.jsonl','{"seconds":1,"world_size":4}\n',raw=True)
        self.write('smoke_receipt.json',dict(passed=True,world_size=4,resume=True,source_sha256=f.SOURCE))
        self.report=dict(checkpoint='/run/dgr/best.pt',checkpoint_sha256='e'*64,position=dict(step=1),source_sha256=f.SOURCE,evaluation_source_sha256=f.EVALUATOR,training_controller_sha256=f.CONTROLLER,
            evaluation_repair='missing_optional_rgb_target_space_guard_v1',clinical_score_evaluation=False,evaluation_scope='in_domain_frozen_split',selection='minimum full-validation LPIPS; test never selects weights',
            protocol=self.cfg['paired_protocol'],metric_protocol='FIXTURE: RGB',full_split_counts=dict(val=585,test=977),full_splits={s:self.split(s,n)for s,n in [('val',585),('test',977)]})
        self.finish()

    @staticmethod
    def envelope(x):
        raw=json.dumps(x);return dict(exists=True,text=raw,sha256=hashlib.sha256(raw.encode()).hexdigest())
    def replay(self,cfg,rows):
        if len(rows)!=4 or rows[-1]['step']!=4 or any(r['validation']['samples']!=585 for r in rows):raise ValueError('Fixture full native history incomplete')
        return self.adequacy
    @staticmethod
    def gate(g,task,cfg):
        if not(g.get('passed')is True and g.get('world_size')==4 and g.get('resume')is True and g.get('source_sha256')==f.SOURCE):raise ValueError('Fixture gate rejected')
    def split(self,s,n):
        metrics=dict(psnr=20.,ssim=.7,lpips=.4,mae=.1,delta_e76=10.)
        return dict(n=n,manifest_sha256=self.cfg['breast_protocol']['manifest_sha256'][s],per_dataset={'BCI':dict(n=n,metrics=metrics)},dataset_macro=metrics)
    def write(self,name,value,raw=False):
        p=self.root/name;p.write_text(value if raw else json.dumps(value));self.record['files'][name]=dict(local_path=str(p),sha256=f.sha(p))
        generated={'source_check.json':'source_check','selected_checkpoint.json':'selected_checkpoint','preflight_capture.json':'preflight','repair_runtime_capture.json':'repair_runtime'}
        if name in generated:self.raw[generated[name]]=value
        else:self.raw['files'][name]=dict(exists=True,text=p.read_text(),sha256=f.sha(p))
    def sync(self):
        for name,key in [('source_check.json','source_check'),('selected_checkpoint.json','selected_checkpoint'),('preflight_capture.json','preflight'),('repair_runtime_capture.json','repair_runtime')]:self.write(name,self.raw[key])
        p=self.root/'capture.json';p.write_text(json.dumps(self.capture));self.record['capture']=dict(local_path=str(p),sha256=f.sha(p))
    def finish(self):
        self.write('final_evaluation.json',self.report)
        for s,row in self.report['full_splits'].items():
            inference=hashlib.sha256(json.dumps({k:self.cfg[k]for k in ('model','data','validation','paired_protocol')},sort_keys=True).encode()).hexdigest()
            self.write('heldout_'+s+'_cache.json',dict(identity=dict(checkpoint_sha256='e'*64,manifest_sha256=row['manifest_sha256'],inference_sha256=inference,source_sha256=f.SOURCE),result=row))
        self.write('training_complete.json',dict(schema='breast_native_training_completion_v1',complete=True,source_sha256=f.SOURCE,scientific_config_sha256=self.task['scientific_config_sha256'],
            final_report_sha256=f.sha(self.root/'final_evaluation.json'),selected_checkpoint_sha256='e'*64,history_sha256=f.sha(self.root/'history.jsonl'),adequacy=self.adequacy,test_used_for_selection=False))
        self.sync()
    def qualify(self):return f.qualify_final(self.task,self.record,self.profile,self.root)

    def test_complete_dual_source_fixture_qualifies_without_invented_dab(self):
        bound=self.qualify();self.assertEqual(bound['report']['full_split_counts'],dict(val=585,test=977));self.assertNotIn('dab',bound['report']['full_splits']['val']['per_dataset']['BCI'])
    def test_source_config_and_gate_reject_even_rehashed(self):
        for name,change in [('training_source.json',lambda x:x.update(source_sha256='0'*64)),('smoke_receipt.json',lambda x:x.update(resume=False)),('status.json',lambda x:x.update(complete=False))]:
            with self.subTest(name=name):
                old=json.loads((self.root/name).read_text());x=copy.deepcopy(old);change(x);self.write(name,x);self.sync()
                with self.assertRaises(ValueError):self.qualify()
                self.write(name,old);self.sync()
    def test_raw_projection_or_tampering_is_not_evidence(self):
        (self.root/'status.json').write_text('{"complete":true}')
        with self.assertRaises(ValueError):self.qualify()
    def test_partial_manifest_and_selected_position_reject(self):
        for damage in ('partial','manifest','position','evaluation_source','training_source','clinical','nan'):
            with self.subTest(damage=damage):
                old=copy.deepcopy(self.report)
                if damage=='partial':self.report['full_splits']['test']['n']=976
                if damage=='manifest':self.report['full_splits']['test']['manifest_sha256']='0'*64
                if damage=='position':self.report['position']['step']=2
                if damage=='evaluation_source':self.report['evaluation_source_sha256']=f.SOURCE
                if damage=='training_source':self.report['source_sha256']=f.EVALUATOR
                if damage=='clinical':self.report['clinical_score_evaluation']=True
                if damage=='nan':self.report['full_splits']['test']['per_dataset']['BCI']['metrics']['lpips']=float('nan')
                self.finish()
                with self.assertRaises(ValueError):self.qualify()
                self.report=old;self.finish()
    def test_selected_checkpoint_must_match_both_current_identity_and_report(self):
        old=copy.deepcopy(self.raw['selected_checkpoint'])
        for damage in ('sha','stat'):
            x=copy.deepcopy(old)
            if damage=='sha':x['sha256']='0'*64
            else:x['identity_after']['bytes']=124
            self.write('selected_checkpoint.json',x);self.sync()
            with self.assertRaises(ValueError):self.qualify()
        self.write('selected_checkpoint.json',old)
    def test_cache_and_completion_cannot_be_unbound(self):
        for name in ('heldout_test_cache.json','training_complete.json'):
            old=json.loads((self.root/name).read_text());x=copy.deepcopy(old)
            if name.startswith('heldout'):x['identity']['checkpoint_sha256']='0'*64
            else:x['history_sha256']='0'*64
            self.write(name,x);self.sync()
            with self.assertRaises(ValueError):self.qualify()
            self.write(name,old);self.sync()
    def test_no_final_never_imports_training_validation_scores(self):
        self.record['files'].pop('final_evaluation.json');self.sync()
        with self.assertRaises(ValueError):self.qualify()
    def test_exact_known_error_and_real_repair_queue_preserve_failure(self):
        self.raw['logs']={'original':dict(text="cfg['data']['target_space']\nKeyError: 'target_space'")};self.sync()
        p=self.root/'release.json';p.write_text(json.dumps(dict(source_sha256=f.SOURCE,evaluation_source_sha256=f.EVALUATOR,released_utc='fixture',jobs=[dict(model='dgr',parent='1689592_2',job='1689671',run_dir='/run/dgr')])))
        r=f.repair_activity(dict(id=self.task['public_run_id']),self.task,self.record,self.profile,self.root,p)
        self.assertEqual(r['state'],'Training complete / evaluation queued');self.assertEqual(r['evaluation_repair_job'],'1689671');self.assertIn('original_training_job_failure',r)
        self.raw['logs']['original']['text']='RuntimeError: arbitrary failure';self.sync()
        with self.assertRaises(ValueError):f.repair_activity(dict(id=self.task['public_run_id']),self.task,self.record,self.profile,self.root,p)
    def test_admission_removes_only_exact_qualified_identity(self):
        ids=['bci_native__dgr_HER2_20261130','old_native'];policy=dict(eligible_run_ids=ids,status_only_run_ids=ids)
        after=f.admit_qualified(policy,[ids[0]]);self.assertEqual(after['status_only_run_ids'],['old_native']);self.assertEqual(policy['status_only_run_ids'],ids)
        with self.assertRaises(ValueError):f.admit_qualified(policy,['old_native'])

    def completed_repair_fixture(self):
        campaign=self.root/f.ROOT/'prepared_bci/campaign.json';campaign.parent.mkdir(parents=True,exist_ok=True)
        campaign.write_text(json.dumps(dict(tasks=[self.task])))
        self.raw['logs']={'original':dict(text="cfg['data']['target_space']\nKeyError: 'target_space'")}
        self.capture['queue']['stdout']=''
        self.capture['accounting']=dict(returncode=0,stdout='1689671|COMPLETED|0:0|\n1689641|FAILED|1:0|')
        self.sync()
        return dict(id=self.task['public_run_id'],model='dgr',datasets=['BCI'],marker='HER2',training_job='1689592_2',
            source_sha256=f.SOURCE,scientific_config_sha256=self.task['scientific_config_sha256'],evaluations=[],
            scheduler_status='FAILED',execution_phase='evaluation_failed',execution_active=False,state='Failed / needs attention')

    def test_qualified_repair_replaces_current_failure_and_preserves_parent_and_scores(self):
        from execution_state import failed_run
        from refresh_breast_campaigns import update_gpu_activity
        run=self.completed_repair_fixture();original=copy.deepcopy(run)
        source=lambda p,label:dict(file='original-evidence.json',sha256=f.sha(p))
        first,_=f.import_final(run,self.record,self.profile,self.root,source)
        self.assertEqual(run,original);self.assertFalse(failed_run(first));self.assertEqual(first['scheduler_status'],'COMPLETED')
        self.assertEqual(first['execution_phase'],'complete');self.assertEqual(first['execution_job'],'1689671')
        self.assertEqual(first['parent_training_scheduler_status'],'FAILED');self.assertEqual(first['parent_training_execution_phase'],'evaluation_failed')
        self.assertIn('original_training_job_failure',first)
        prior=copy.deepcopy(first['evaluations']);self.capture['captured_utc']=self.record['captured_utc']='later-fixture';self.sync()
        polled=copy.deepcopy(first);polled.update(scheduler_status='FAILED',execution_phase='evaluation_failed')
        again,_=f.import_final(polled,self.record,self.profile,self.root,lambda p,label:dict(file='new-evidence-path.json',sha256=f.sha(p)))
        self.assertEqual(again['evaluations'],prior);self.assertFalse(failed_run(again))
        aux=[dict(job='1689671',run_id=run['id'],model='dgr',dataset='BCI',gpus=4,status='COMPLETED',kind='held-out evaluation')]
        activity=update_gpu_activity({}, {run['id']:again},dict(captured_utc='later-fixture'),{},aux)
        self.assertEqual({r['job']for r in activity['jobs']},{'1689592_2','1689671'})
        parent=next(r for r in activity['jobs']if r['job']=='1689592_2')
        self.assertEqual(parent['status'],'FAILED');self.assertEqual(parent['execution_phase'],'evaluation_failed');self.assertTrue(parent['execution_failed'])
        self.assertEqual(activity['own_training_gpus'],0);self.assertEqual(activity['own_evaluation_gpus'],0)

    def test_full_markers_do_not_invent_allocation_completion_or_hide_another_error(self):
        from execution_state import failed_run
        run=self.completed_repair_fixture();self.capture['accounting']['stdout']='';self.sync()
        result,_=f.import_final(run,self.record,self.profile,self.root,lambda p,label:dict(file='fixture.json',sha256=f.sha(p)))
        self.assertFalse(failed_run(result));self.assertEqual(result['scheduler_status'],'NOT_CAPTURED');self.assertFalse(result['repair_allocation_terminal_state_captured'])
        for phase,log in [('failed',"cfg['data']['target_space']\nKeyError: 'target_space'"),('evaluation_failed','RuntimeError: another failure')]:
            with self.subTest(phase=phase):
                bad=copy.deepcopy(run);bad['execution_phase']=phase;self.raw['logs']['original']['text']=log;self.sync()
                with self.assertRaises(ValueError):f.import_final(bad,self.record,self.profile,self.root,lambda p,label:dict(file='fixture.json',sha256=f.sha(p)))
                self.assertEqual(bad['evaluations'],[])


class FrozenSourceIntegration(unittest.TestCase):
    def test_frozen_actual_profile_uses_no_training_imports(self):
        workspace=Path(__file__).resolve().parents[2]
        if not(workspace/f.ROOT/'source_manifest.json').exists():self.skipTest('Optional immutable source artifacts absent in site-only checkout')
        profile=f.load_profile(workspace);self.assertEqual(len(profile['tasks']),5);self.assertTrue(profile['metric_review']['rgb_arithmetic_ast_identical'])
        self.assertNotIn('torch',f.__dict__)


class PublishedNativePreservation(unittest.TestCase):
    def test_status_reexport_requires_entire_published_payload(self):
        import native_breast_status as status
        from unittest.mock import patch
        import yaml
        rid='bci_native__dgr_HER2_20261130'
        cfg=dict(model=dict(name='dgr'),train={},paired_protocol={})
        recipe=status.native_digest(cfg);text=yaml.safe_dump(cfg)
        task=dict(model='dgr',run_dir='/native/dgr',public_run_id=rid)
        rows={rid:dict(task=task,job='1689592_2',config=Path('/unused'))}
        evidence=dict(id='already-published',rankable=True,metrics=dict(ssim=.71),evidence=dict(file='immutable.json',sha256='a'*64),as_of='original-date')
        run=dict(id=rid,source_sha256=f.SOURCE,scientific_config_sha256=recipe,evaluations=[evidence])
        target=dict(run_dir='/native/dgr',job_id='1689592_2',model='dgr',metadata={'config.yml':dict(exists=True,text=text,sha256=hashlib.sha256(text.encode()).hexdigest()),'status.json':dict(data=dict(complete=True,step=4))})
        snapshot=dict(targets=[target],captured_utc='unit-only',accounting=dict(returncode=0,stdout=''))
        policy=dict(eligible_run_ids=[rid],status_only_run_ids=[rid]);data=dict(models=[dict(id='dgr',name='DGR')])
        before={(rid,evidence['id']):copy.deepcopy(evidence)}
        with patch.object(status,'reviewed_native',return_value=rows):
            with self.assertRaises(ValueError):status.integrate(data,{rid:run},snapshot,{},None,None,None,policy)
            kept=status.integrate(data,{rid:run},snapshot,{},None,None,None,policy,published_evaluations=before)[0]
            self.assertEqual(kept['evaluations'],[evidence])
            damaged=copy.deepcopy(run);damaged['evaluations'][0]['evidence']['sha256']='b'*64
            with self.assertRaises(ValueError):status.integrate(data,{rid:damaged},snapshot,{},None,None,None,policy,published_evaluations=before)

    def test_repair_allocation_counts_as_evaluation_and_parent_stays_failed(self):
        from refresh_breast_campaigns import update_gpu_activity
        rid='bci_native__dgr_HER2_20261130'
        run=dict(id=rid,model='dgr',datasets=['BCI'],marker='HER2',training_job='1689592_2',scheduler_status='RUNNING',
            parent_training_scheduler_status='FAILED',parent_training_execution_phase='evaluation_failed',
            execution_phase='held_out_evaluation_repair',state='Training complete / full evaluation running',execution_active=True)
        queue={'1689671':dict(state='RUNNING',gpus=4,reason='None',nodes='node')}
        auxiliary=[dict(job='1689671',run_id=rid,model='dgr',dataset='BCI',marker='HER2',gpus=4,status='RUNNING',kind='held-out evaluation')]
        activity=update_gpu_activity({}, {rid:run},dict(captured_utc='unit-only'),queue,auxiliary)
        self.assertEqual(activity['own_training_gpus'],0);self.assertEqual(activity['own_evaluation_gpus'],4)
        parent=next(r for r in activity['jobs']if r['job']=='1689592_2')
        self.assertTrue(parent['execution_failed']);self.assertFalse(parent['useful_running']);self.assertEqual(parent['status'],'FAILED')

if __name__=='__main__':unittest.main()
