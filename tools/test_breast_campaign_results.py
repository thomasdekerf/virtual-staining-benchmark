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


class SealedObservationTests(unittest.TestCase):
    def test_next_poll_cannot_change_a_published_observation(self):
        from refresh_breast_campaigns import sealed_snapshot
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);pointer=root/'live_status.json';pointer.write_text('{"queue":"first"}\n')
            first=sealed_snapshot(pointer,root);pointer.write_text('{"queue":"second"}\n');second=sealed_snapshot(pointer,root)
            self.assertNotEqual(first,second);self.assertEqual(first.read_text(),'{"queue":"first"}\n')
            first.write_text('changed')
            pointer.write_text('{"queue":"first"}\n')
            with self.assertRaises(ValueError):sealed_snapshot(pointer,root)


def architecture_fixture(root):
    import breast_architecture_status as native
    (root/'configs').mkdir();tasks=[]
    for i,(model,dataset,marker)in enumerate(sorted(native.TUPLES)):
        counts={'train':100,'val':20,'test':30}
        cfg={'model':{'name':{'i2imamba':'i2i_mamba'}.get(model,model)},'data':{'datasets':[dataset],'marker':marker},
            'train':{'max_seconds':0},'paired_protocol':{'split_counts':counts},'breast_protocol':{'status':'untrained'}}
        path=root/'configs'/f'{model}_{dataset}_{marker}.yml';path.write_text(yaml.safe_dump(cfg))
        tasks.append(dict(index=i,model=model,dataset=dataset,marker=marker,source_sha256=native.SOURCE,per_task_gpus=4,fresh_from_scratch=True,
            config='/remote/'+path.name,config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scientific_config_sha256=native.native_digest(cfg),
            public_run_id=f'breast_native__{model}_{dataset}_{marker}_20261130',full_split_counts=counts,native_minimum={'horizon':80000,'patience':8},run_dir='/remote/runs/'+path.stem))
    plan=root/'campaign.json';plan.write_text(json.dumps(dict(tasks=tasks,source_sha256=native.SOURCE,controller_sha256='c'*64,world_size=4,clinical_grade_labels_used=False,test_used_for_selection=False,marker_pooling=False)))
    campaign_sha=hashlib.sha256(plan.read_bytes()).hexdigest()
    review=root/'review.json';review.write_text(json.dumps(dict(passed=True,campaign_sha256=campaign_sha,source_sha256=native.SOURCE,controller_sha256='c'*64)))
    release=root/'release.json';release.write_text(json.dumps(dict(source_sha256=native.SOURCE,campaign_sha256=campaign_sha,released_utc='2026-11-30T10:00:00Z',task_job_ids=[f'5000_{i}'for i in range(24)])))
    return native,plan,review,release,campaign_sha


class ArchitectureStatusTests(unittest.TestCase):
    def test_exact24_requires_released_distinct_jobs_and_all_tuples(self):
        with tempfile.TemporaryDirectory()as tmp:
            native,plan,review,release,sha=architecture_fixture(Path(tmp))
            with patch.object(native,'CAMPAIGN',sha):
                rows=native.reviewed(plan,review,release);self.assertEqual(len(rows),24)
                original=json.loads(release.read_text())
                for change in ['unreleased','duplicate','wrong_index']:
                    value=copy.deepcopy(original)
                    if change=='unreleased':value.pop('released_utc')
                    elif change=='duplicate':value['task_job_ids'][1]=value['task_job_ids'][0]
                    else:value['task_job_ids'][1]='5000_99'
                    release.write_text(json.dumps(value))
                    with self.subTest(change=change),self.assertRaises(ValueError):native.reviewed(plan,review,release)
                release.write_text(json.dumps(original))
                value=json.loads(plan.read_text());value['tasks'][1].update({k:value['tasks'][0][k]for k in ['model','dataset','marker']});plan.write_text(json.dumps(value))
                newsha=hashlib.sha256(plan.read_bytes()).hexdigest()
                for path in [review,release]:
                    value=json.loads(path.read_text());value['campaign_sha256']=newsha;path.write_text(json.dumps(value))
                with patch.object(native,'CAMPAIGN',newsha),self.assertRaisesRegex(ValueError,'tuples'):native.reviewed(plan,review,release)

    def test_queued_architectures_never_copy_or_create_ranked_results(self):
        with tempfile.TemporaryDirectory()as tmp:
            native,plan,review,release,sha=architecture_fixture(Path(tmp))
            with patch.object(native,'CAMPAIGN',sha):rows=native.reviewed(plan,review,release)
            data={'models':[{'id':m,'name':m}for m in ['uformer','swinir','i2imamba']]}
            snapshot={'captured_utc':'2026-11-30T10:00:00Z','targets':[dict(run_dir=b['task']['run_dir'],job_id=b['job'],model=b['task']['model'],dataset=b['task']['dataset'],marker=b['task']['marker'],metadata={})for b in rows.values()],
                'accounting':{'returncode':0,'stdout':''}}
            queue={b['job']:dict(state='PENDING',reason='Resources')for b in rows.values()}
            results=native.integrate(data,{},snapshot,queue,rows)
            self.assertEqual(len(results),24);self.assertTrue(all(not r['evaluations']and not r['native_adequacy_verified']for r in results))
            first=results[0];first['evaluations']=[{'rankable':True,'metrics':{'fake':999}}]
            with self.assertRaisesRegex(ValueError,'authorize final scores'):native.integrate(data,{first['id']:first},snapshot,queue,rows)

    def test_native_mamba_model_alias_matches_actual_source_configuration(self):
        run,target,snapshot=fixture(queue='RUNNING');target['model']='i2imamba';run['model']='i2imamba'
        cfg={'model':{'name':'i2i_mamba'},'data':{'datasets':['BCI']},'train':{'max_seconds':12},'breast_protocol':{'status':'production'}}
        text=yaml.safe_dump(cfg);target['metadata']['config.yml'].update(text=text,sha256=hashlib.sha256(text.encode()).hexdigest())
        target['metadata']['training_source.json']['data'].update(model='i2imamba',scientific_config_sha256=digest(cfg));run['scientific_config_sha256']=digest(cfg)
        apply_status(run,target,snapshot,queue_rows(snapshot));self.assertTrue(run['execution_active'])
        cfg['model']['name']='i2imamba';text=yaml.safe_dump(cfg);target['metadata']['config.yml'].update(text=text,sha256=hashlib.sha256(text.encode()).hexdigest())
        with self.assertRaises(ValueError):apply_status(run,target,snapshot,queue_rows(snapshot))


class GPUActivityTests(unittest.TestCase):
    def test_appends_missing_jobs_deduplicates_and_preserves_capacity_timestamp(self):
        from refresh_breast_campaigns import update_gpu_activity
        previous={'job':'1','run_id':'old','model':'unet','dataset':'HEMIT','status':'RUNNING','gpus':4,'kind':'training'}
        data={'gpu_activity':{'snapshot':'old','partition':{'snapshot':'capacity-old','allocated_gpus':100},'jobs':[previous,copy.deepcopy(previous)]}}
        before=copy.deepcopy(data['gpu_activity']['partition']);snapshot={'captured_utc':'new'}
        updates={'new':{'id':'new','model':'sheafstain','datasets':['MIST'],'marker':'ER','scheduler_status':'RUNNING','training_job':'2','execution_active':True,'execution_phase':'production_training'}}
        queue={'1':{'state':'RUNNING','reason':'node1','gpus':4},'2':{'state':'RUNNING','reason':'node2','gpus':4}}
        result=update_gpu_activity(data,updates,snapshot,queue)
        self.assertEqual(len(result['jobs']),2);self.assertEqual(result['own_training_gpus'],8)
        self.assertEqual(result['partition'],before);self.assertEqual(result['partition_snapshot'],'capacity-old');self.assertEqual(result['snapshot'],'new')

    def test_stale_failed_and_completing_jobs_never_count_as_useful_training(self):
        from refresh_breast_campaigns import update_gpu_activity
        data={'gpu_activity':{'jobs':[dict(job='old',run_id='old',status='RUNNING',gpus=4),dict(job='bad',run_id='bad',status='FAILED',gpus=4)]}}
        updates={rid:dict(id=rid,model='hat',datasets=['BCI'],training_job=rid,scheduler_status=state,execution_active=active,execution_phase=phase)for rid,state,active,phase in [('cg','COMPLETING',False,'failed'),('failed','RUNNING',False,'failed'),('pending','PENDING',True,'production_training')]}
        queue={rid:dict(state=state,reason='observed',gpus=4)for rid,state in [('cg','COMPLETING'),('failed','RUNNING'),('pending','PENDING'),('bad','RUNNING')]}
        result=update_gpu_activity(data,updates,{'captured_utc':'new'},queue)
        self.assertEqual(result['own_training_gpus'],0);self.assertEqual(result['own_running_training_jobs'],0)
        self.assertEqual(next(j for j in result['jobs']if j['job']=='old')['status'],'NOT_CAPTURED')
        failed=next(j for j in result['jobs']if j['job']=='failed')
        self.assertEqual(failed['status'],'FAILED');self.assertEqual(failed['scheduler_status'],'RUNNING')

    def test_auxiliary_evaluation_counts_separately_without_adding_a_model(self):
        from refresh_breast_campaigns import update_gpu_activity
        data={'runs':[{'id':'model'}]};before=copy.deepcopy(data['runs'])
        result=update_gpu_activity(data,{}, {'captured_utc':'new'},{'eval':dict(state='RUNNING',reason='node',gpus=4)},
            [dict(job='eval',run_id='model',model='palette',dataset='BCI',gpus=4,status='RUNNING',kind='held-out evaluation',auxiliary_evaluation=True,logical_models_added=0)])
        self.assertEqual(result['own_training_gpus'],0);self.assertEqual(result['own_evaluation_gpus'],4);self.assertEqual(data['runs'],before)

    def test_current_queue_duplicates_and_wrong_native_gpu_count_reject(self):
        run,target,snapshot=fixture();snapshot['queue']['stdout']*=2
        with self.assertRaisesRegex(ValueError,'Duplicate'):queue_rows(snapshot)
        from refresh_breast_campaigns import update_gpu_activity
        update={'r':dict(id='r',model='hat',datasets=['BCI'],training_job='job',scheduler_status='RUNNING',execution_active=True)}
        with self.assertRaisesRegex(ValueError,'four-GPU'):update_gpu_activity({},update,{'captured_utc':'new'},{'job':dict(state='RUNNING',reason='node',gpus=2)})


class HistoricalObservationAliasTests(unittest.TestCase):
    def test_original_mutable_source_alias_resolves_only_to_matching_archive(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);site=root/'site';out=site/'dist';(out/'data/runs').mkdir(parents=True)
            run,target,snapshot=fixture();archive=root/'artifacts/breast_gaps_20261130/live_status_earlier.json';archive.parent.mkdir(parents=True);archive.write_text('old immutable observation')
            oldsha=hashlib.sha256(archive.read_bytes()).hexdigest();run['sources']=[dict(file='artifacts/breast_gaps_20261130/live_status.json',sha256=oldsha)]
            data={'runs':[run],'models':[{'id':'hat'}],'metrics':{},'snapshot':'old'}
            (out/'data/index.json').write_text(json.dumps(data));(out/'data/runs'/f'{RID}.json').write_text(json.dumps(run));path=root/'snapshot.json';path.write_text(json.dumps(snapshot))
            with patch('refresh_breast_campaigns.subprocess.check_output',return_value=json.dumps(data).encode()):refresh(site,root,path)
            actual=json.loads((out/'data/runs'/f'{RID}.json').read_text())
            self.assertIn(dict(file=str(archive.relative_to(root)),sha256=oldsha),actual['sources'])
            self.assertEqual(actual['evaluations'],run['evaluations'])


def continuation_fixture(root):
    import legacy_breast_status as native
    from native_breast_status import native_digest
    (root/'configs').mkdir();tasks=[];resources=[]
    for i,(model,dataset,marker)in enumerate([('hat','BCI','HER2'),('i2sb','HER2Match','HER2'),('palette','HER2Match','HER2')]):
        ident=f'{model}_{dataset}_{marker}';parent={'path':'/old/'+ident+'/last.pt','sha256':'a'*64};selected={'path':'/old/'+ident+'/best.pt','sha256':'b'*64}
        minimum={'kind':'updates','horizon':80000,'patience':8,'guard_field':'warmup_checks'if model=='i2sb'else'warmup_steps'}
        cfg={'model':{'name':'hat_l'if model=='hat'else model},'data':{'datasets':[dataset],'marker':marker,'crop_size':256,'unpaired':False},
            'train':{'max_steps':80000,'max_seconds':0,'until_plateau':True,'min_lr_ratio':.05},
            'validation':{'weights':'ema'if model=='i2sb'else'online','early_stopping':{'enabled':True,'patience':8,'warmup_steps':80001,'warmup_checks':40}},
            'paired_protocol':{'split_counts':native.COUNTS[dataset],'native_schedule_continuation':{'minimum':minimum}},'breast_protocol':{'split_counts':native.COUNTS[dataset]},
            'native_continuation':{'parent_checkpoint':parent,'parent_selected_checkpoint':selected,'parent_run_dir':'/old/'+ident,'parent_step':24000,
                'old_parent_files_readonly':True,'legacy_rng_boundary_disclosed':model!='i2sb','historical_rng_trajectory_reconstructed':model=='i2sb'}}
        path=root/'configs'/(ident+'.yml');path.write_text(yaml.safe_dump(cfg));job=f'{8000+i}_{i}'
        tasks.append(dict(index=i,id=ident,model=model,dataset=dataset,marker=marker,source_sha256=native.SOURCE,per_task_gpus=4,
            config=native.ROOT+'/configs/'+path.name,config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scientific_config_sha256=native_digest(cfg),
            code_dir=native.ROOT+'/code',run_dir=native.ROOT+'/runs/'+ident,smoke_run=native.ROOT+'/technical_gates/'+model,
            public_run_id=f'breast_native_continuation__{model}_{dataset}_HER2_20261130',full_split_counts=native.COUNTS[dataset],
            parent_checkpoint=parent,parent_selected_checkpoint=selected,parent_run_dir='/old/'+ident,parent_step=24000,
            fresh_from_scratch=False,legacy_rng_boundary_disclosed=model!='i2sb'))
        resources.append(dict(job=job,task=ident,fields={'NumCPUs':'96','CPUs/Task':'96','MinMemoryCPU':'7712M','Command':native.ROOT+'/train.slurm',
            'Requeue':'1','NumNodes':'1','NumTasks':'1','ReqTRES':'cpu=96,node=1,gres/gpu=4'}))
    plan=root/'campaign.json';plan.write_text(json.dumps(dict(tasks=tasks,source_sha256=native.SOURCE,remote_root=native.ROOT,world_size=4,test_used_for_selection=False,original_parent_files_preserved=True)))
    digest=hashlib.sha256(plan.read_bytes()).hexdigest();review=root/'review.json';review.write_text(json.dumps(dict(native.BINDINGS,passed=True,source_sha256=native.SOURCE,campaign_sha256=digest)))
    release=root/'release.json';release.write_text(json.dumps(dict(source_sha256=native.SOURCE,campaign_sha256=digest,released_utc='2026-11-30T10:00:00Z',
        storage_admission={'passed':True},parent_quiescence={'passed':True},task_job_ids=[r['job']for r in resources],actual_held_resource_review=resources,arrays=[{}, {}, {}])))
    return native,plan,review,release,digest


class ContinuationStatusTests(unittest.TestCase):
    def test_three_released_native_lineages_require_storage_and_quiescent_parents(self):
        with tempfile.TemporaryDirectory()as tmp:
            native,plan,review,release,digest=continuation_fixture(Path(tmp))
            with patch.object(native,'CAMPAIGN',digest):
                rows=native.reviewed(plan,review,release);self.assertEqual(len(rows),3)
                original=json.loads(release.read_text())
                for field in ['storage_admission','parent_quiescence']:
                    value=copy.deepcopy(original);value[field]['passed']=False;release.write_text(json.dumps(value))
                    with self.subTest(field=field),self.assertRaises(ValueError):native.reviewed(plan,review,release)
                release.write_text(json.dumps(original))
                value=json.loads(plan.read_text());value['tasks'][0]['parent_checkpoint']['sha256']='c'*64;plan.write_text(json.dumps(value));changed=hashlib.sha256(plan.read_bytes()).hexdigest()
                for file in [review,release]:
                    value=json.loads(file.read_text());value['campaign_sha256']=changed;file.write_text(json.dumps(value))
                with patch.object(native,'CAMPAIGN',changed),self.assertRaises(ValueError):native.reviewed(plan,review,release)

    def test_continuation_status_does_not_copy_parent_or_technical_scores(self):
        with tempfile.TemporaryDirectory()as tmp:
            native,plan,review,release,digest=continuation_fixture(Path(tmp))
            with patch.object(native,'CAMPAIGN',digest):rows=native.reviewed(plan,review,release)
            data={'models':[{'id':m,'name':m}for m in ['hat','i2sb','palette']]}
            parent={'id':'original_parent','evaluations':[{'rankable':True,'metrics':{'ssim':.8}}]};before=copy.deepcopy(parent)
            snapshot={'captured_utc':'now','accounting':{'returncode':0,'stdout':''},'targets':[dict(run_dir=b['task']['run_dir'],job_id=b['job'],model=b['task']['model'],dataset=b['task']['dataset'],marker='HER2',metadata={})for b in rows.values()]}
            queue={b['job']:dict(state='PENDING',reason='Resources')for b in rows.values()}
            result=native.integrate(data,{'original_parent':parent},snapshot,queue,rows)
            self.assertEqual(parent,before);self.assertEqual(len(result),3)
            self.assertTrue(all(not r['evaluations']and r['parent_checkpoint_sha256']=='a'*64 for r in result))
            self.assertTrue(next(r for r in result if r['model']=='hat')['legacy_rng_boundary_disclosed'])
            self.assertFalse(next(r for r in result if r['model']=='i2sb')['legacy_rng_boundary_disclosed'])


class AuxiliaryEvaluationBindingTests(unittest.TestCase):
    def test_exact_dual_source_evaluation_receipt_adds_only_auxiliary_jobs(self):
        from refresh_breast_campaigns import auxiliary_evaluation_jobs
        source='55204e10477d7d6ba0c96f522196afb4a5f0b648c9057636026173f20710480b';evaluation='21e0c2c8a7acd382efffa9cd5b4341bb0a64c3308f03c3ad69ef377db5435bbe'
        root='/sofia/projects/2026_059/virtual_staining/breast_missing_native_20261130_v1';repair='/sofia/projects/2026_059/virtual_staining/breast_missing_native_20261130_evaluation_repair_v1'
        jobs=[];resources=[];runs={}
        for i,model in enumerate(['diffvs','palette','dgr','stainexpert','unistainnet']):
            job=str(9000+i);parent=f'5000_{i}';rid=f'bci_native__{model}_HER2_20261130';runs[rid]={'source_sha256':source,'training_job':parent,'evaluations':[]}
            jobs.append(dict(job=job,model=model,parent=parent,run_dir=root+'/runs/'+model+'_BCI_HER2',command=['sbatch','--dependency=afterany:'+parent]))
            resources.append(dict(job=job,actual_fields={'Command':repair+'/evaluate.slurm','Requeue':'0','NumCPUs':'96','CPUs/Task':'96','MinMemoryCPU':'7712M','ReqTRES':'cpu=96,node=1,gres/gpu=4'}))
        value=dict(released_utc='now',logical_models_added=0,additional_checkpoint_bytes=0,purpose='full held-out evaluation only',source_sha256=source,evaluation_source_sha256=evaluation,jobs=jobs,actual_held_resources=resources)
        with tempfile.TemporaryDirectory()as tmp:
            path=Path(tmp)/'release.json';path.write_text(json.dumps(value));before=copy.deepcopy(runs)
            rows=auxiliary_evaluation_jobs(path,runs,{'captured_utc':'now'},{});self.assertEqual(len(rows),5);self.assertEqual(runs,before)
            self.assertTrue(all(r['kind']=='held-out evaluation'and r['logical_models_added']==0 for r in rows))
            for field in ['source_sha256','evaluation_source_sha256']:
                bad=copy.deepcopy(value);bad[field]='0'*64;path.write_text(json.dumps(bad))
                with self.subTest(field=field),self.assertRaises(ValueError):auxiliary_evaluation_jobs(path,runs,{'captured_utc':'now'},{})


if __name__=='__main__':unittest.main()
