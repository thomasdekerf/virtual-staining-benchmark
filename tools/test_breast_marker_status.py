"""Portable scope, provenance and no-score controls for actual production14."""
import copy
import unittest

import breast_marker_status as m
from refresh_breast_marker_expansion import merge_gpu_activity,merge_pending_reasons,partition_capacity,previous_campaign_summary
from execution_state import active_run


def fixture():
    tasks=[];gates=[];resources={};rows=[]
    for index in range(136):
        model='mcs_stain'if 80<=index<88 else'palette'if 88<=index<104 else'other'
        dataset='MIST';marker='HER2'
        if index in m.INDICES:
            model='dclgan'if index<80 else'implicitstainer'
            dataset='MIST'if index<76 or 130<=index<133 else'IHC4BC'
            marker=['HER2','ER','PR','Ki67'][(index-72)%4]if index<80 else['ER','PR','Ki67'][(index-130)%3]
        ident=f'{model}_{dataset}_{marker}'if index in m.INDICES else f'{model}_{index}'
        task=dict(index=index,id=ident,public_run_id='breast_marker_native__'+ident+'_20261203',model=model,dataset=dataset,marker=marker,
            run_dir=m.ROOT+'/runs/'+ident,smoke_run=m.ROOT+'/technical_gates/'+ident,source_sha256=m.SOURCE,code_dir=m.ROOT+'/code',
            config_sha256='a'*64,scientific_config_sha256='b'*64,production_release_authorized=index in m.INDICES,actual_native_gate_passed=index in m.INDICES,
            fresh_from_scratch=True,full_split_counts={'train':100,'val':10,'test':10},native_minimum={'kind':'updates','horizon':80000,'patience':8},
            excluded_by_user=88<=index<104,preparation_state='QUALITY_REVIEW_HOLD'if 80<=index<88 else'PREPARED')
        tasks.append(task)
        if index not in m.INDICES:continue
        gate=dict(source_sha256=m.SOURCE,world_size=4,validation_tiles_recomputed=9,first_leg_step=1,resumed_step=4,
            passed=True,full_width=True,resume=True,positive_learning_rate=True,actual_learned_optimizer_resume=True,actual_model_tensor_update=True,
            production_quality_result=False,metrics={'lpips':.9})
        gates.append(dict(index=index,id=ident,config_sha256='a'*64,scientific_config_sha256='b'*64,smoke_receipt=gate,smoke_receipt_sha256='c'*64))
        job=m.ARRAY+'_'+str(index)
        resources[job]=dict(ArrayJobId=m.ARRAY,ArrayTaskId=str(index),Command=m.ROOT+'/production.slurm',WorkDir=m.ROOT,JobId=str(2000000+index))
        rows.append(dict(index=index,id=ident,model=model,dataset=dataset,marker=marker,job_id=job,gate_job_id='1701288_'+str(index),
            technical_metadata={'smoke_receipt.json':dict(exists=True,data=copy.deepcopy(gate),sha256='c'*64),'status.json':dict(exists=True,data={'step':4,'complete':True,'metrics':{'lpips':.9}})},
            production_metadata={name:{'exists':False}for name in ['status.json','launch_state.json','training_source.json','failure.json','final_evaluation.json']}))
    jobs=[m.ARRAY+'_'+str(i)for i in m.INDICES]
    contract=dict(campaign=dict(source_sha256=m.SOURCE,remote_root=m.ROOT,production_selected_indices=m.INDICES,tasks=tasks,
        active_scope_targets=120,remaining_active_preparable_targets=98,remaining_MCS_quality_hold_targets=8,remaining_user_excluded_targets=16,controller_sha256='d'*64),
        review=dict(passed=True,source_sha256=m.SOURCE,production_campaign_sha256=m.CAMPAIGN,selected_indices=m.INDICES,
            all14_actual_native_learned_resume_exact9_image_gate_proofs_replayed=True,all28_native_technical_checkpoints_full_SHA_and_stat_evidence_verified=True,
            source_manifest_761_and_all136_configurations_verified=True,technical_weights_never_initialize_production=True),
        gates=dict(passed=True,source_sha256=m.SOURCE,records=gates),
        release=dict(passed=True,gate_only=False,production_release_authorized=True,source_sha256=m.SOURCE,production_campaign_sha256=m.CAMPAIGN,
            actual_task_job_ids=jobs,released_ids=jobs,released_utc='2026-12-03T16:46:59+00:00',actual_final_resources=resources,expected={}),
        release_review=dict(passed=True,actual_task_job_ids=jobs,actual_array_job_id=m.ARRAY,source_sha256=m.SOURCE,production_campaign_sha256=m.CAMPAIGN))
    snapshot=dict(schema='first14_breast_full_training_metadata_capture_v1',read_only=True,no_checkpoint_payload_reads=True,no_HPC_mutations=True,
        collector_sha256=m.COLLECTOR,base_collector_sha256=m.BASE_COLLECTOR,exact_remote_source_sha256=m.REMOTE_COLLECTOR,
        production_array_job_id=m.ARRAY,production_campaign_sha256=m.CAMPAIGN,captured_utc='2026-12-03T16:56:49+00:00',rows=rows,
        queue=dict(returncode=0,stdout='\n'.join(j+'|PENDING|gres/gpu:4|'+m.ROOT+'/production.slurm|'+m.ROOT for j in jobs)),
        accounting=dict(returncode=0,stdout='\n'.join(j+'|'+resources[j]['JobId']+'|PENDING|0:0|00:00:00'for j in jobs)))
    configurations={t['public_run_id']:'native full-training configuration'for t in tasks if t['index']in m.INDICES}
    return contract,snapshot,configurations


def production_status(contract,snapshot,step=200,complete=False,phase='production_training'):
    row=snapshot['rows'][0];task=contract['campaign']['tasks'][row['index']];job=row['job_id'];raw=contract['release']['actual_final_resources'][job]['JobId']
    def value(name,data):return dict(exists=True,path=task['run_dir']+'/'+name,data=data)
    row['production_metadata']['status.json']=value('status.json',dict(step=step,complete=complete,metrics={'lpips':.001}))
    row['production_metadata']['launch_state.json']=value('launch_state.json',dict(phase=phase))
    row['production_metadata']['training_source.json']=value('training_source.json',dict(source_sha256=m.SOURCE,code_dir=task['code_dir'],controller_sha256='d'*64,
        scientific_config_sha256=task['scientific_config_sha256'],model=task['model'],dataset=task['dataset'],world_size=4,job_id=raw))
    snapshot['queue']['stdout']=snapshot['queue']['stdout'].replace(job+'|PENDING|',job+'|RUNNING|')


class MarkerStatus(unittest.TestCase):
    def test_account_minute_reason_uses_actual_pending_queue_and_expires_on_next_observation(self):
        command=['squeue','-r','-h','-u','vsc20775','-o','%i|%j|%T|%M|%R|%b|%N|%a|%P']
        capture=dict(captured_utc='2026-12-04T08:32:35+00:00',commands=[dict(command=command,returncode=0,stdout='1|training|PENDING|0:00|(AssocGrpGRESMinutes)|gres/gpu:4||account|zen4_h200')])
        activity=dict(jobs=[dict(job='1',status='PENDING',gpus=4),dict(job='2',status='RUNNING',gpus=4)])
        result,reasons=merge_pending_reasons(activity,capture)
        self.assertEqual(reasons,{'1':'AssocGrpGRESMinutes'});self.assertEqual(result['account_gpu_minute_limited_jobs'],1)
        self.assertNotIn('scheduler_pending_reason',activity['jobs'][0]);self.assertNotIn('scheduler_pending_reason',result['jobs'][1])
        capture['commands'][0]['stdout']=''
        result,reasons=merge_pending_reasons(result,capture)
        self.assertEqual(reasons,{});self.assertNotIn('scheduler_pending_reason',result['jobs'][0])

    def test_pending_reason_rejects_bad_columns_duplicates_and_gpu_mismatch(self):
        command=['squeue','-r','-h','-u','vsc20775','-o','%i|%j|%T|%M|%R|%b|%N|%a|%P'];valid='1|training|PENDING|0:00|(AssocGrpGRESMinutes)|gres/gpu:4||account|zen4_h200'
        activity=dict(jobs=[dict(job='1',status='PENDING',gpus=4)])
        for text in [valid+'|extra',valid+'\n'+valid,valid.replace('gres/gpu:4','gres/gpu:8')]:
            capture=dict(captured_utc='2026-12-04T08:32:35+00:00',commands=[dict(command=command,returncode=0,stdout=text)])
            with self.assertRaises(ValueError):merge_pending_reasons(activity,capture)

    def previous_fixture(self):
        policy={};runs=[];qualified=[]
        groups=[('native_breast_status_review',5),('breast_architecture_status_review',24),
            ('legacy_breast_continuation_status_review',3),('recent_native_breast_status_review',5),
            ('reference_native_breast_status_review',14),('pixrestore_selected_position_recovery_review',10)]
        for key,count in groups:
            ids=[('recent_native_continuation__m2plgan_'if key=='recent_native_breast_status_review'else key+'_')+str(i)for i in range(count)]
            policy[key]={'status_only_run_ids':ids}
            for rid in ids:
                verified=len(qualified)<53
                if verified:qualified.append(rid)
                runs.append(dict(id=rid,native_adequacy_verified=verified,training_complete=verified,evaluation_complete=verified,evaluations=[dict(rankable=True)]if verified else[]))
        policy['native_breast_qualified_run_ids']=qualified[:5];policy['completed_breast_qualified_run_ids']=qualified[5:]
        return {'runs':runs},policy

    def test_previous61_count_follows_qualified_records_and_excludes_other_campaigns(self):
        data,policy=self.previous_fixture();data['runs'].append(dict(id='original_MIST_PR',native_adequacy_verified=True,evaluation_complete=True,training_complete=True,evaluations=[dict(rankable=True)]))
        policy['completed_breast_qualified_run_ids'].append('other_new_campaign_result')
        self.assertEqual(previous_campaign_summary(data,policy),dict(targets=61,qualified=53,unfinished=8,scope='Separate existing native breast campaign'))
        data['runs'][53].update(native_adequacy_verified=True,evaluation_complete=True,training_complete=True,evaluations=[dict(rankable=True)])
        policy['completed_breast_qualified_run_ids'].append(data['runs'][53]['id'])
        self.assertEqual(previous_campaign_summary(data,policy)['qualified'],54)

    def test_previous61_rejects_duplicate_partial_scope_or_unverified_policy_admission(self):
        for mutation in [lambda d,p:p['native_breast_status_review']['status_only_run_ids'].pop(),
                lambda d,p:p['breast_architecture_status_review']['status_only_run_ids'].__setitem__(0,p['native_breast_status_review']['status_only_run_ids'][0]),
                lambda d,p:d['runs'][0].update(native_adequacy_verified=False),
                lambda d,p:p['native_breast_qualified_run_ids'].pop()]:
            data,policy=self.previous_fixture();mutation(data,policy)
            with self.assertRaises(ValueError):previous_campaign_summary(data,policy)

    def test_all14_queued_native_gates_do_not_become_trained_steps_metrics_or_scores(self):
        contract,snapshot,configs=fixture();runs=m.import_runs(snapshot,contract,{},configs,[])
        self.assertEqual(len(runs),14)
        for run in runs:
            self.assertTrue(active_run(run));self.assertIsNone(run['last_step']);self.assertFalse(run['training_complete']);self.assertFalse(run['native_adequacy_verified'])
            self.assertEqual(run['evaluations'],[]);self.assertEqual(run['curves'],{});self.assertTrue(run['native_gate_evidence']['technical_only'])
            self.assertEqual(run['task'],'ihc');self.assertIn(run['marker'],['HER2','ER','PR','Ki67'])
        summary=m.campaign_summary(snapshot,contract,runs)
        self.assertEqual((summary['selected_targets'],summary['released_training_targets'],summary['prepared_targets'],summary['quality_held_targets'],summary['user_excluded_targets']),(120,14,98,8,16))
        self.assertEqual(summary['counts']['queued'],14);self.assertEqual(summary['allocated_new_training_gpus'],0);self.assertEqual(summary['requested_new_training_gpus'],56)
        self.assertEqual(summary['previous_campaign'],dict(targets=61,qualified=52,unfinished=9,scope='Separate existing native breast campaign'))

    def test_running_progress_requires_actual_production_source_and_never_uses_technical4(self):
        contract,snapshot,configs=fixture();production_status(contract,snapshot,200)
        runs=m.import_runs(snapshot,contract,{},configs,[]);self.assertEqual(runs[0]['last_step'],200);self.assertEqual(runs[0]['evaluations'],[])
        self.assertEqual(m.campaign_summary(snapshot,contract,runs)['allocated_new_training_gpus'],4)

    def test_actual_complete_status_and_even_full_raw_report_remain_unqualified_unscored(self):
        contract,snapshot,configs=fixture();production_status(contract,snapshot,100000,True)
        row=snapshot['rows'][0];row['production_metadata']['final_evaluation.json']=dict(exists=True,path=contract['campaign']['tasks'][72]['run_dir']+'/final_evaluation.json',data={'full_splits':{'test':{'metrics':{'lpips':.001}}}})
        run=m.import_runs(snapshot,contract,{},configs,[])[0]
        self.assertTrue(run['training_complete']);self.assertFalse(run['evaluation_complete']);self.assertFalse(run['native_adequacy_verified']);self.assertEqual(run['evaluations'],[]);self.assertEqual(run['curves'],{})

    def test_missing_foreign_or_technical_source_cannot_authorize_production_updates(self):
        for key,value in [('source_sha256','foreign'),('job_id','1701288_72'),('world_size',1),('scientific_config_sha256','foreign'),('model','foreign')]:
            with self.subTest(key=key):
                contract,snapshot,configs=fixture();production_status(contract,snapshot);snapshot['rows'][0]['production_metadata']['training_source.json']['data'][key]=value
                with self.assertRaises(ValueError):m.import_runs(snapshot,contract,{},configs,[])
        contract,snapshot,configs=fixture();production_status(contract,snapshot);snapshot['rows'][0]['production_metadata']['training_source.json']={'exists':False}
        with self.assertRaises(ValueError):m.import_runs(snapshot,contract,{},configs,[])

    def test_foreign_source_campaign_collector_task_or_queue_identity_is_rejected(self):
        mutations=[lambda c,s:s.update(production_campaign_sha256='foreign'),lambda c,s:s.update(collector_sha256='foreign'),
            lambda c,s:s['rows'][0].update(job_id='1701288_72'),lambda c,s:s['rows'][0].update(marker='PR'),
            lambda c,s:s['rows'].pop(),lambda c,s:s['queue'].update(stdout=s['queue']['stdout'].replace('gres/gpu:4','gres/gpu:8',1)),
            lambda c,s:s['queue'].update(stdout=s['queue']['stdout']+'\n1701458_80|PENDING|gres/gpu:4|'+m.ROOT+'/production.slurm|'+m.ROOT),
            lambda c,s:c['release'].update(gate_only=True),lambda c,s:c['release'].update(production_release_authorized=False),
            lambda c,s:c['gates']['records'][0]['smoke_receipt'].update(world_size=1),lambda c,s:c['gates']['records'][0]['smoke_receipt'].update(actual_model_tensor_update=False)]
        for index,mutate in enumerate(mutations):
            with self.subTest(index=index):
                contract,snapshot,configs=fixture();mutate(contract,snapshot)
                with self.assertRaises(ValueError):m.import_runs(snapshot,contract,{},configs,[])

    def test_repeat_status_is_idempotent_and_cannot_overwrite_any_existing_scientific_evaluation(self):
        contract,snapshot,configs=fixture();runs=m.import_runs(snapshot,contract,{},configs,[{'file':'same'}]);known={r['id']:r for r in runs}
        self.assertEqual(m.import_runs(snapshot,contract,known,configs,[{'file':'same'}]),runs)
        known[runs[0]['id']]['evaluations']=[{'id':'future-qualified','rankable':True}]
        with self.assertRaises(ValueError):m.import_runs(snapshot,contract,known,configs,[])

    def test_failure_phase_does_not_count_as_useful_training_or_an_orange_active_run(self):
        contract,snapshot,configs=fixture();production_status(contract,snapshot,phase='failed');runs=m.import_runs(snapshot,contract,{},configs,[])
        self.assertFalse(active_run(runs[0]));self.assertTrue(runs[0]['execution_failed']);self.assertEqual(m.campaign_summary(snapshot,contract,runs)['allocated_new_training_gpus'],0)

    def test_exact14_policy_additions_preserve_exclusions_and_are_status_only(self):
        contract,snapshot,configs=fixture();tasks=m.verify_contract(contract);policy={'models':{'dclgan':{},'implicitstainer':{}},'eligible_run_ids':['old'],'status_only_run_ids':['old-status'],'excluded_runs':{'excluded':'unchanged'}};before=copy.deepcopy(policy)
        result=m.admit_policy(policy,tasks);self.assertEqual(policy,before);self.assertEqual(set(result['eligible_run_ids'])-{'old'},set(tasks));self.assertTrue(set(tasks)<=set(result['status_only_run_ids']));self.assertEqual(result['excluded_runs'],before['excluded_runs'])

    def test_gpu_scheduler_merge_deduplicates_and_counts_no_queued_or_failed_gates(self):
        contract,snapshot,configs=fixture();production_status(contract,snapshot,phase='failed');runs=m.import_runs(snapshot,contract,{},configs,[])
        previous=dict(snapshot='2026-12-03T15:00:00+00:00',jobs=[],partition={'kept':'unchanged'})
        merged=merge_gpu_activity(previous,snapshot,runs);twice=merge_gpu_activity(merged,snapshot,runs)
        self.assertEqual(len(merged['jobs']),14);self.assertEqual(merged['own_training_gpus'],0);self.assertEqual(merged,twice);self.assertEqual(merged['partition'],previous['partition']);self.assertEqual(merged['partition_snapshot'],previous['snapshot'])

    def test_down_drained_reserved_hardware_is_not_reported_as_free_capacity(self):
        capture=dict(read_only=True,no_checkpoint_reads=True,no_HPC_mutations=True,captured_utc='2026-12-03T16:59:00+00:00',commands=[
            dict(command=['scontrol','show','partition','zen4_h200'],returncode=0,stdout='PartitionName=zen4_h200 TRES=cpu=384,gres/gpu=16'),
            dict(command=['scontrol','show','node','acc[001-002]','-o'],returncode=0,stdout='NodeName=acc001 State=ALLOCATED CfgTRES=cpu=192,gres/gpu=8 AllocTRES=cpu=192,gres/gpu=8\nNodeName=acc002 State=DOWN+DRAIN+INVALID_REG+RESERVED CfgTRES=cpu=192,gres/gpu=8 AllocTRES=(null)')])
        result=partition_capacity(capture,{})
        self.assertEqual((result['physical_gpus'],result['allocated_gpus'],result['schedulable_gpus'],result['free_schedulable_gpus']),(16,8,8,0));self.assertEqual(result['largest_free_gpus_per_node'],0)
        capture['commands'][1]['stdout']=capture['commands'][1]['stdout'].replace('AllocTRES=(null)','CPUAlloc=0 AllocMem=0 AllocTRES=')
        self.assertEqual(partition_capacity(capture,{})['free_schedulable_gpus'],0)
        capture['commands'][1]['stdout']=capture['commands'][1]['stdout'].replace('CPUAlloc=0','CPUAlloc=96')
        with self.assertRaises(ValueError):partition_capacity(capture,{})
        capture['commands'][1]['stdout']=capture['commands'][1]['stdout'].replace('CPUAlloc=96','CPUAlloc=0')
        capture['commands'][0]['stdout']='PartitionName=zen4_h200 TRES=gres/gpu=24'
        with self.assertRaises(ValueError):partition_capacity(capture,{})


if __name__=='__main__':unittest.main()
