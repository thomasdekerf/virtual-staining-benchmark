"""Actual status provenance and preservation boundaries; no real site export."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import yaml

from breast_campaign_results import apply_status, queue_rows, digest, add_qualified_final
from execution_state import active_run, pending_scores
from refresh_breast_campaigns import verify_preserved, refresh

RID='bci_published__hat_HER2_20261125'

def fixture(complete=False,queue='PENDING',phase='production_training'):
    cfg={'model':{'name':'hat_l'},'data':{'datasets':['BCI']},'train':{'max_seconds':12},'breast_protocol':{'status':'production'}}
    text=yaml.safe_dump(cfg);source={'source_sha256':'a'*64,'scientific_config_sha256':digest(cfg),'model':'hat','world_size':4,'job_id':'123'}
    evaluation={'id':'old','dataset':'BCI','split':'test','marker':'HER2','rankable':True,'n':977,'metrics':{'ssim':.91},'checkpoint_sha256':'b'*64,'protocol':'fixed','evidence':{'file':'old.json','sha256':'c'*64}}
    run={'id':RID,'model':'hat','name':'HAT','datasets':['BCI'],'marker':'HER2','source_sha256':'a'*64,'scientific_config_sha256':digest(cfg),
        'evaluations':[evaluation],'sources':[],'curves':{'val/lpips':[[1,.4]]},'curve_counts':{'val/lpips':1},'gallery':[{'pred':'images/original.png'}],
        'distributions':{},'configuration':'reviewed original recipe','evaluation_complete':False,'training_job':'1662002_0'}
    target={'id':'legacy_hat_BCI','model':'hat','dataset':'BCI','job_id':'1662002_0','metadata':{
        'config.yml':{'exists':True,'sha256':hashlib.sha256(text.encode()).hexdigest(),'text':text},
        'training_source.json':{'data':source},'status.json':{'data':{'step':24000,'complete':complete,'budget_pause':not complete}},
        'launch_state.json':{'data':{'phase':phase,'job_id':'123'}},
        'final_evaluation.json':{'exists':True,'data':{'full_splits':{'test':{'metrics':{'fake':999}}}}}}}
    snapshot={'captured_utc':'2026-11-30T08:00:00+00:00','read_only':True,'no_models_or_checkpoint_payloads_loaded':True,'targets':[target],
        'queue':{'returncode':0,'stdout':f'1662002_0|native|{queue}|0:00|Resources|gres/gpu:4|\n'if queue else ''},
        'accounting':{'returncode':0,'stdout':'123|COMPLETED|0:0|'}}
    return run,target,snapshot


class BreastCampaignControls(unittest.TestCase):
    def test_completed_projected_final_never_creates_scientific_scores(self):
        run,target,snapshot=fixture(complete=True,queue=None,phase='complete');old=copy.deepcopy(run['evaluations'])
        apply_status(run,target,snapshot,queue_rows(snapshot))
        self.assertEqual(run['evaluations'],old);self.assertFalse(run['execution_active'])
        self.assertTrue(run['result_verification_pending']);self.assertIn('verification pending',run['state'])
        self.assertEqual(run['scheduler_status'],'COMPLETED')

    def test_queued_continuation_is_active_while_old_score_is_preserved(self):
        run,target,snapshot=fixture();old=copy.deepcopy(run['evaluations'])
        apply_status(run,target,snapshot,queue_rows(snapshot))
        self.assertTrue(active_run(run));self.assertEqual(run['evaluations'],old);self.assertFalse(pending_scores(run,'BCI'))
        self.assertEqual(run['state'],'Checkpointed / queued')

    def test_failed_pending_diagnosis_never_counts_as_live_work(self):
        self.assertFalse(active_run({'state':'Training','training_job':'123'}))
        self.assertFalse(active_run({'state':'Failed / diagnosis pending','training_job':'123','scheduler_status':'FAILED'}))
        run,target,snapshot=fixture(queue='RUNNING',phase='failed');apply_status(run,target,snapshot,queue_rows(snapshot))
        self.assertFalse(active_run(run));self.assertIn('Failed',run['state'])

    def test_queue_absence_does_not_invent_failure_or_queued_work(self):
        run,target,snapshot=fixture(queue=None,phase='paused_for_requeue');snapshot['accounting']['stdout']=''
        apply_status(run,target,snapshot,queue_rows(snapshot))
        self.assertFalse(run['execution_active']);self.assertEqual(run['scheduler_status'],'NOT_CAPTURED');self.assertEqual(run['state'],'Paused / no current allocation')

    def test_changed_source_recipe_or_actual_config_bytes_rejected(self):
        for field in ['source','recipe','bytes']:
            with self.subTest(field=field):
                run,target,snapshot=fixture()
                if field=='source':target['metadata']['training_source.json']['data']['source_sha256']='d'*64
                elif field=='recipe':run['scientific_config_sha256']='d'*64
                else:target['metadata']['config.yml']['text']+='changed'
                with self.assertRaises(ValueError):apply_status(run,target,snapshot,queue_rows(snapshot))

    def test_preservation_guards_entire_evaluation_payload_not_only_metrics(self):
        run,_,_=fixture();data={'runs':[run]};before={(RID,'old'):copy.deepcopy(run['evaluations'][0])}
        self.assertEqual(verify_preserved(before,data),1)
        run['evaluations'][0]['evidence']['sha256']='d'*64
        with self.assertRaises(ValueError):verify_preserved(before,data)

    def test_status_only_paper_review_never_authorizes_ranked_results(self):
        from publication_policy import apply_policy
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);(root/'data').mkdir();run,_,_=fixture();path=root/'data/index.json';path.write_text(json.dumps({'runs':[run]}));before=path.read_bytes()
            with self.assertRaisesRegex(ValueError,'Status-only'):apply_policy(root,{'status_only_run_ids':[RID]})
            self.assertEqual(path.read_bytes(),before)

    def test_history_append_preserves_dense_samples_and_raw_update_axis(self):
        from breast_campaign_results import merge_raw_history
        with tempfile.TemporaryDirectory()as tmp:
            path=Path(tmp)/'history.jsonl';path.write_text(json.dumps({'step':2,'train':{'loss':.2},'validation':{'lpips':.7,'samples':585}})+'\n')
            run={'curves':{'val/lpips':[[1,.8],[2,.71]]}}
            full=merge_raw_history(run,path)
            self.assertEqual(full['val/lpips'],[[1.,.8],[2.,.71]])
            self.assertEqual(full['train/loss'],[[2.,.2]])
            self.assertNotIn('val/samples',full)

    def test_projected_report_cannot_bypass_missing_raw_gate_evidence(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);run,_,_=fixture();campaign=root/'plan.json';campaign.write_text(json.dumps({'tasks':[{'public_run_id':RID,'source_sha256':'a'*64}]}))
            record={'campaign':'plan.json','campaign_sha256':hashlib.sha256(campaign.read_bytes()).hexdigest(),'files':{}}
            with self.assertRaisesRegex(ValueError,'Full raw'):add_qualified_final(run,record,root,root,lambda *x:None,{})

    def test_native_reference_then_fresh_patience_is_required(self):
        from breast_campaign_results import native_adequacy
        cfg={'data':{'datasets':['BCI']},'train':{'max_steps':8},'validation':{'early_stopping':{'patience':2,'min_delta':.001}}}
        rows=[{'step':x,'validation':{'lpips':y,'samples':585}}for x,y in [(2,.5),(4,.4),(6,.41),(8,.42)]]
        self.assertFalse(native_adequacy(cfg,{'step':8},rows)['adequate'])
        self.assertFalse(native_adequacy(cfg,{'step':4},rows[:2])['native_reference_reached'])
        rows += [{'step':x,'validation':{'lpips':.43,'samples':585}}for x in (10,12)]
        self.assertTrue(native_adequacy(cfg,{'step':12},rows)['adequate'])
        rows[-1]['validation']['samples']=9
        with self.assertRaises(ValueError):native_adequacy(cfg,{'step':12},rows)

    def test_raw_full_native_final_is_qualified_and_partial_split_rejected(self):
        import ast
        from protocol_compatibility import NATIVE_NEW
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);site=root/'site';(site/'dist/data').mkdir(parents=True)
            code=root/'code/src/virtual_staining';code.mkdir(parents=True)
            shared={'metrics.py':'fixed common metric bytes','breast_data.py':'fixed common data bytes','losses.py':'def ssim_loss(x,y): return x+y\n'}
            for name,text in shared.items():(code/name).write_text(text)
            hashes={k:hashlib.sha256(v.encode()).hexdigest()for k,v in shared.items()}
            reference={'source_hashes':{'shared_validation_metrics':hashes['metrics.py'],'her2match_dataset':hashes['breast_data.py'],
                'unchanged_ssim_method_ast':hashlib.sha256(ast.dump(ast.parse(shared['losses.py']).body[0],include_attributes=False).encode()).hexdigest()},
                'protocols':{'native_breast':{'comparison_protocol':'verified native cohort'}}}
            (site/'dist/data/protocol-compatibility.json').write_text(json.dumps(reference))
            cfg={'model':{'name':'hat_l'},'data':{'datasets':['BCI']},'train':{'max_seconds':0,'max_steps':4},'validation':{'early_stopping':{'patience':2,'min_delta':.0001}},
                'breast_protocol':{'status':'production','manifest_sha256':{'train':'1'*64,'val':'2'*64,'test':'3'*64}}}
            task={'public_run_id':RID,'model':'hat','source_sha256':'a'*64,'scientific_config_sha256':digest(cfg),'code_dir':'/immutable/native','run_dir':'/immutable/runs/hat'}
            plan=root/'plan.json';plan.write_text(json.dumps({'tasks':[task]}))
            gate={'passed':True,'source_sha256':'a'*64,'world_size':4,'resume':True,'full_width':True,'validation_tiles_recomputed':9,
                'resumed_step':4,'first_leg_step':1,'positive_learning_rate':True,'actual_model_tensor_update':True,
                'first_leg_model_tensor_sha256':'c'*64,'resumed_model_tensor_sha256':'d'*64,'recipe':cfg}
            report={'source_sha256':'a'*64,'checkpoint_sha256':'b'*64,'clinical_score_evaluation':False,'protocol':cfg['breast_protocol'],
                'checkpoint':'/immutable/runs/hat/best.pt','full_split_counts':{'val':585,'test':977},'metric_protocol':NATIVE_NEW,'full_splits':{}}
            for split,n in report['full_split_counts'].items():
                report['full_splits'][split]={'n':n,'manifest_sha256':cfg['breast_protocol']['manifest_sha256'][split],
                    'per_dataset':{'BCI':{'n':n,'metrics':{'psnr':25.,'ssim':.7,'lpips':.2,'mae':.1,'delta_e76':8.},
                    'dab':{'samples':n,'mean_absolute_error':.1,'mean_pred':.2,'mean_target':.3,'correlation':.4}}}}
            values={'config.yml':yaml.safe_dump(cfg),'status.json':json.dumps({'complete':True,'step':8}),
                'history.jsonl':'\n'.join(json.dumps({'step':step,'validation':{'lpips':score,'samples':585}})for step,score in [(2,.5),(4,.4),(6,.41),(8,.42)])+'\n',
                'training_source.json':json.dumps({'source_sha256':'a'*64,'scientific_config_sha256':digest(cfg),'world_size':4}),
                'smoke_receipt.json':json.dumps(gate),'resume_provenance.json':'{}','final_evaluation.json':json.dumps(report)}
            files={}
            for name,text in values.items():
                path=root/name;path.write_text(text);files[name]={'local_path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            source_check=root/'check.json';source_check.write_text(json.dumps({'passed':True,'actual_sha256':'a'*64,'code_dir':'/immutable/native'}))
            record={'campaign':'plan.json','campaign_sha256':hashlib.sha256(plan.read_bytes()).hexdigest(),'files':files,
                'source_check':{'local_path':str(source_check),'sha256':hashlib.sha256(source_check.read_bytes()).hexdigest()},'source_code_dir':'code','captured_utc':'2026-11-30T08:00:00+00:00'}
            run={'id':RID,'model':'hat','marker':'HER2','source_sha256':'a'*64,'scientific_config_sha256':digest(cfg),'evaluations':[]}
            source=lambda path,label:{'file':str(path.relative_to(root)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            self.assertEqual(add_qualified_final(run,record,root,site,source,{}),2)
            self.assertTrue(all(e['comparison_protocol']=='verified native cohort'for e in run['evaluations']))
            report['full_split_counts']['val']=9;(root/'final_evaluation.json').write_text(json.dumps(report))
            record['files']['final_evaluation.json']['sha256']=hashlib.sha256((root/'final_evaluation.json').read_bytes()).hexdigest()
            empty=dict(run,evaluations=[])
            with self.assertRaises(ValueError):add_qualified_final(empty,record,root,site,source,{})
            self.assertEqual(empty['evaluations'],[])

    def test_policy_supplement_does_not_rewrite_old_papers_or_exclusions(self):
        from reviewed_breast_cohort import supplemented_policy
        old={'models':{'old':{'title':'Original paper'}},'eligible_run_ids':['old_run'],'excluded_runs':{'private':{'reason':'experimental'}}}
        original=copy.deepcopy(old);new=supplemented_policy(old,{'reviewed_new':{}},{'new':{'title':'Reviewed new paper'}})
        self.assertEqual(old,original);self.assertEqual(new['models']['old'],old['models']['old']);self.assertEqual(new['excluded_runs'],old['excluded_runs'])
        self.assertEqual(new['eligible_run_ids'],['old_run','reviewed_new']);self.assertEqual(new['status_only_run_ids'],['reviewed_new'])

    def test_original46_audit_accepts_only_explicit_reviewed_supplements(self):
        from hemit_expansion_results import verify_catalog_scope
        items=[{'model':str(i)}for i in range(46)];names={str(i):str(i)for i in range(46)}
        verify_catalog_scope(items,names,{})
        expanded=dict(names,new='New reviewed method')
        with self.assertRaises(ValueError):verify_catalog_scope(items,expanded,{})
        verify_catalog_scope(items,expanded,{'supplemental_model_ids':['new'],'supplemental_recipe_review_sha256':'a'*64})
        with self.assertRaises(ValueError):verify_catalog_scope(items[:-1],expanded,{'supplemental_model_ids':['new'],'supplemental_recipe_review_sha256':'a'*64})

    def test_native5_admission_requires_exact_reviewed_configuration_and_release(self):
        import native_breast_status as native
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);(root/'configs').mkdir();tasks=[]
            for i,model in enumerate(sorted(native.MODELS)):
                cfg={'model':{'name':model},'data':{'datasets':['BCI']},'train':{'max_seconds':0},'paired_protocol':{'status':'untrained'},'breast_protocol':{'status':'untrained'}}
                path=root/'configs'/f'{model}.yml';path.write_text(yaml.safe_dump(cfg))
                tasks.append({'index':i,'model':model,'dataset':'BCI','marker':'HER2','source_sha256':native.SOURCE,'per_task_gpus':4,'fresh_from_scratch':True,
                    'config':'/remote/'+path.name,'config_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'scientific_config_sha256':native.native_digest(cfg),
                    'public_run_id':f'bci_native__{model}_HER2_20261130'})
            plan=root/'campaign.json';plan.write_text(json.dumps({'tasks':tasks,'source_sha256':native.SOURCE,'controller_sha256':'c'*64,'world_size':4,'clinical_grade_labels_used':False,'test_used_for_selection':False}))
            digest=hashlib.sha256(plan.read_bytes()).hexdigest();review=root/'review.json';review.write_text(json.dumps({'passed':True,'campaign_sha256':digest,'source_sha256':native.SOURCE,'controller_sha256':'c'*64,'world_size':4,'full_counts':{'train':3311,'val':585,'test':977}}))
            receipt=root/'release.json';value={'source_sha256':native.SOURCE,'campaign_sha256':digest,'released_utc':'2026-11-30T09:00:00Z','task_job_ids':[f'1234_{i}'for i in range(5)]};receipt.write_text(json.dumps(value))
            with patch.object(native,'CAMPAIGN',digest):
                self.assertEqual(len(native.reviewed_native(plan,review,receipt)),5)
                value.pop('released_utc');receipt.write_text(json.dumps(value))
                with self.assertRaises(ValueError):native.reviewed_native(plan,review,receipt)

    def test_scoped_refresh_preserves_other_runs_gallery_and_every_prior_score(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);site=root/'site';out=site/'dist';(out/'data/runs').mkdir(parents=True)
            run,target,snapshot=fixture();other=copy.deepcopy(run);other.update(id='other_immutable',model='unet',datasets=['hemit_dataset'])
            data={'runs':[run,other],'models':[{'id':'hat'},{'id':'unet'}],'metrics':{},'snapshot':'2026-11-29T00:00:00+00:00'}
            (out/'data/index.json').write_text(json.dumps(data));(out/'data/runs'/f'{RID}.json').write_text(json.dumps(run))
            other_path=out/'data/runs/other_immutable.json';other_path.write_text(json.dumps(other));other_bytes=other_path.read_bytes()
            path=root/'snapshot.json';path.write_text(json.dumps(snapshot))
            with patch('refresh_breast_campaigns.subprocess.check_output',return_value=json.dumps(data).encode()):result=refresh(site,root,path)
            exported=json.loads((out/'data/index.json').read_text());detail=json.loads((out/'data/runs'/f'{RID}.json').read_text())
            self.assertEqual(result['previous_rankable_payloads_preserved'],2);self.assertEqual(result['new_scores'],0)
            self.assertEqual(detail['gallery'],run['gallery']);self.assertEqual(detail['evaluations'],run['evaluations']);self.assertEqual(other_path.read_bytes(),other_bytes)
            self.assertEqual(exported['runs'][1],other)


if __name__=='__main__':unittest.main()
