"""Scoped breast refresh. Root invokes export; imports have no side effects."""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import subprocess

from breast_campaign_results import LEGACY, DATASETS, read, sha, require, queue_rows, apply_status, add_qualified_final, validate_raw_record, merge_raw_history
from execution_state import scheduler_code, failed_run


def ranked(data):return {(r['id'],e['id']):copy.deepcopy(e)for r in data['runs']for e in r['evaluations']if e.get('rankable')}


def verify_preserved(before,after):
    current=ranked(after)
    for key,value in before.items():require(current.get(key)==value,'Changed or removed a published scientific payload: '+str(key))
    return len(before)


def partition_qualified_pixrestore_status(rows,known,published_evaluations):
    """Keep published full finals out of the execution-only replacement adapter.

    This preserves existing objects, never qualifies a result. The strict raw
    all-ten final importer still replays later in this refresh.
    """
    from pixrestore_position_recovery_status import SOURCE
    pending={};preserved={}
    for rid,bound in rows.items():
        task=bound['task'];run=known.get(rid);evaluations=run.get('evaluations',[])if run else []
        complete=bool(run and run.get('id')==rid==task['public_run_id']
            and run.get('model')==task['model']=='pixrestore'
            and run.get('datasets')==[DATASETS[task['dataset']]]and run.get('marker')==task['marker']
            and run.get('source_sha256')==task['source_sha256']==SOURCE
            and run.get('config_sha256')==task['config_sha256']
            and run.get('scientific_config_sha256')==task['scientific_config_sha256']
            and run.get('training_job')==bound['job']and run.get('full_evaluation_source_sha256')==SOURCE
            and all(run.get(k)is True for k in ['native_adequacy_verified','evaluation_complete','training_complete','gate_passed'])
            and len(evaluations)==2 and {e.get('split')for e in evaluations}=={'val','test'})
        if complete:
            complete=all(e.get('rankable')is True and e.get('partial')is False
                and e.get('dataset')==DATASETS[task['dataset']]and e.get('marker')==task['marker']
                and type(e.get('n'))is int and e['n']==task['full_split_counts'][e['split']]
                and e.get('manifest_sha256')==task['manifest_sha256'][e['split']]
                and e.get('training_source_sha256')==e.get('evaluation_source_sha256')==SOURCE
                and e.get('checkpoint_sha256')==run.get('checkpoint_sha256')and bool(run.get('checkpoint_sha256'))
                and bool(e.get('metrics'))and set(e.get('coverage',{}))==set(e['metrics'])
                and all(type(n)is int and n==e['n']for n in e['coverage'].values())
                and published_evaluations.get((rid,e.get('id')))==e for e in evaluations)
        (preserved if complete else pending)[rid]=run if complete else bound
    return pending,preserved


def sealed_snapshot(path,workspace):
    """A public source binding must survive the next status collection."""
    require(path.is_file()and not path.is_symlink(),'Actual regular observation file required')
    raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    destination=workspace/'artifacts/breast_gaps_20261130/snapshot_evidence'/f'{digest}.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    require(not destination.is_symlink(),'Sealed observation cannot be a symlink')
    if destination.exists():require(destination.read_bytes()==raw,'Sealed observation bytes changed')
    else:
        with destination.open('xb')as stream:stream.write(raw)
    return destination


def auxiliary_evaluation_jobs(path,runs,snapshot,queue):
    """Bind five evaluation allocations to existing BCI runs, adding no run."""
    value=read(path);source_sha='55204e10477d7d6ba0c96f522196afb4a5f0b648c9057636026173f20710480b'
    evaluation_sha='21e0c2c8a7acd382efffa9cd5b4341bb0a64c3308f03c3ad69ef377db5435bbe'
    root='/sofia/projects/2026_059/virtual_staining/breast_missing_native_20261130_v1'
    repair='/sofia/projects/2026_059/virtual_staining/breast_missing_native_20261130_evaluation_repair_v1'
    models={'diffvs','palette','dgr','stainexpert','unistainnet'};jobs=value.get('jobs',[])
    require(value.get('released_utc')and value.get('logical_models_added')==0 and value.get('additional_checkpoint_bytes')==0
        and value.get('purpose')=='full held-out evaluation only'and value.get('source_sha256')==source_sha
        and value.get('evaluation_source_sha256')==evaluation_sha and len(jobs)==5
        and {j['model']for j in jobs}==models and len({j['job']for j in jobs})==5,'Exact released evaluation-only five-job receipt required')
    resources={r['job']:r['actual_fields']for r in value.get('actual_held_resources',[])};rows=[]
    for item in jobs:
        rid=f"bci_native__{item['model']}_HER2_20261130";run=runs.get(rid);job=item['job'];fields=resources.get(job,{})
        require(isinstance(job,str)and job.isdigit()and run and run.get('source_sha256')==source_sha
            and item['run_dir']==root+'/runs/'+item['model']+'_BCI_HER2'and item['parent']==run['training_job']
            and fields.get('Command')==repair+'/evaluate.slurm'and fields.get('Requeue')=='0'
            and fields.get('NumCPUs')==fields.get('CPUs/Task')=='96'and fields.get('MinMemoryCPU')=='7712M'
            and dict(x.split('=',1)for x in fields.get('ReqTRES','').split(',')if '='in x).get('gres/gpu')=='4'
            and '--dependency=afterany:'+item['parent']in item['command'],'Actual evaluation parent/resource/dependency binding differs')
        actual=queue.get(job,{})
        rows.append(dict(job=job,run_id=rid,model=item['model'],dataset='BCI',marker='HER2',gpus=4,
            status=actual.get('state','NOT_CAPTURED'),reason=actual.get('reason'),status_as_of=snapshot['captured_utc'],
            kind='held-out evaluation',auxiliary_evaluation=True,logical_models_added=0,parent_training_job=item['parent'],
            source_sha256=source_sha,evaluation_source_sha256=evaluation_sha))
    return rows


def update_gpu_activity(data,updates,snapshot,queue,auxiliary_jobs=()):
    """Append verified mapped jobs and count only fresh useful allocations.

    Shared node capacity is a separate observation and keeps its own timestamp.
    This inventory covers public mapped models, not unreviewed/private jobs.
    """
    activity=data.setdefault('gpu_activity',{'jobs':[],'download':'data/gpu-activity.json'})
    previous_snapshot=activity.get('snapshot')
    activity['partition_snapshot']=activity.get('partition',{}).get('snapshot',activity.get('partition_snapshot',previous_snapshot))
    jobs={}
    for previous in activity.get('jobs',[]):
        job=previous.get('job')
        require(isinstance(job,str)and job,'Mapped GPU activity needs an actual scheduler identity')
        if job in jobs:
            require(jobs[job].get('run_id')==previous.get('run_id'),'One scheduler job cannot belong to different public runs')
            continue
        jobs[job]=copy.deepcopy(previous)
    mapped={}
    for rid,run in updates.items():
        job=run['training_job']
        require(job not in mapped or mapped[job]==rid,'One actual breast job cannot map to multiple public runs')
        mapped[job]=rid
        row=jobs.setdefault(job,{})
        parent_status=run.get('parent_training_scheduler_status',run['scheduler_status'])
        parent_phase=run.get('parent_training_execution_phase',run.get('execution_phase'))
        row.update(job=job,run_id=rid,model=run['model'],dataset=run['datasets'][0],marker=run.get('marker'),
            status=parent_status,gpus=4,step=run.get('last_step'),reason=run.get('parent_training_scheduler_reason',run.get('scheduler_reason')),
            status_as_of=snapshot['captured_utc'],execution_phase=parent_phase,
            execution_failed=failed_run(dict(run,scheduler_status=parent_status,execution_phase=parent_phase)),kind='held-out evaluation'if parent_phase=='held_out_evaluation'else'training')
    for row in auxiliary_jobs:
        require(row['job']not in mapped,'Auxiliary evaluation must have a separate scheduler allocation')
        previous=jobs.get(row['job'])
        require(previous is None or previous.get('run_id')==row['run_id'],'Auxiliary scheduler allocation belongs to another run')
        jobs[row['job']]=copy.deepcopy(row)
    for job,row in jobs.items():
        if job not in mapped and scheduler_code(row.get('status'))in {'FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE'}:
            row['execution_failed']=True
        actual=queue.get(job)
        if actual:
            if job in mapped and actual.get('gpus')is not None:require(actual['gpus']==4,'Reviewed breast jobs require actual four-GPU resources')
            row.update(status=actual['state'],reason=actual['reason'],nodes=actual.get('nodes'),
                status_as_of=snapshot['captured_utc'],current_queue_confirmed=True)
            if actual.get('gpus')is not None:row['gpus']=actual['gpus']
            row['scheduler_status']=actual['state']
            if row.get('execution_failed'):row['status']='FAILED'
        else:
            row['current_queue_confirmed']=False
            # Queue absence cannot preserve a stale RUNNING allocation count.
            if scheduler_code(row.get('status'))in {'RUNNING','PENDING','CONFIGURING','COMPLETING','SUSPENDED','REQUEUED','REQUEUE_FED'}:
                row.update(status='NOT_CAPTURED',reason='No allocation in this current queue observation',status_as_of=snapshot['captured_utc'])
        row['useful_running']=bool(actual and actual['state']=='RUNNING'and not row.get('execution_failed')
            and (job not in mapped or updates[mapped[job]].get('execution_active')is True))
        row['running_gpus']=row.get('gpus',0)if actual and actual['state']=='RUNNING'else 0
    activity['jobs']=list(jobs.values());activity['snapshot']=snapshot['captured_utc']
    running=[j for j in jobs.values()if j['useful_running']]
    training=[j for j in running if j.get('kind')not in {'evaluation','held-out evaluation'}];evaluation=[j for j in running if j.get('kind')in {'evaluation','held-out evaluation'}]
    activity.update(own_training_gpus=sum(j.get('gpus',0)for j in training),own_running_training_jobs=len(training),
        own_evaluation_gpus=sum(j.get('gpus',0)for j in evaluation),own_running_evaluation_jobs=len(evaluation),
        hemit_running_gpus=sum(j.get('gpus',0)for j in training if j.get('dataset')in {'HEMIT','hemit_dataset'}),
        completing_jobs_excluded_from_useful_training=True,mapped_model_activity_snapshot=snapshot['captured_utc'])
    return activity


def raw_request(workspace,snapshot):
    rows=[]
    for target in snapshot['targets']:
        if target['id']not in LEGACY:continue
        rid,campaign,task_id=LEGACY[target['id']];plan=read(workspace/campaign);task=next(t for t in plan['tasks']if t['id']==task_id)
        paths=[target['run_dir']+'/'+n for n in ['config.yml','status.json','training_source.json','history.jsonl','launch_state.json']]
        if target.get('metadata',{}).get('final_evaluation.json',{}).get('exists'):
            paths += [target['run_dir']+'/final_evaluation.json',task['smoke_run']+'/smoke_receipt.json',task['smoke_run']+'/resume_provenance.json']
        rows.append(dict(run_id=rid,campaign=campaign,campaign_sha256=sha(workspace/campaign),task_id=task_id,
            source_sha256=task['source_sha256'],code_dir=task['code_dir'],metadata_paths=paths,
            source_fingerprint_required=True,raw_full_final_required=True,projected_final_never_rankable=True))
    return dict(schema='breast_raw_scoring_evidence_request_v1',captured_utc=snapshot['captured_utc'],records=rows,
        checkpoint_payload_reads=False,model_imports=False,metadata_size_limit_bytes=8*1024*1024,
        output_manifest_schema={'captured_utc':'Actual read-only capture UTC','records':{'PUBLIC_RUN_ID':{'campaign':'Bound local frozen campaign','campaign_sha256':'SHA256','files':{'NAME':{'local_path':'Exact raw staged bytes','sha256':'SHA256'}},'source_check':{'local_path':'Actual source-fingerprint receipt JSON {passed,actual_sha256,code_dir}','sha256':'SHA256'},'source_code_dir':'Approved local immutable source copy for common-code equivalence','captured_utc':'Actual capture UTC'}}})


def refresh(site,workspace,snapshot_path,raw_manifest=None,publication_review=None,native_campaign=None,native_review=None,native_submission=None,architecture_campaign=None,architecture_review=None,architecture_submission=None,continuation_campaign=None,continuation_review=None,continuation_submission=None,auxiliary_evaluation_release=None,recent_continuation_campaign=None,recent_continuation_review=None,recent_continuation_submission=None,native_finals_manifest=None,reference_continuation_campaign=None,reference_continuation_review=None,reference_continuation_submission=None,completed_finals_manifest=None,production_curves_manifest=None,pixrestore_recovery_campaign=None,pixrestore_recovery_review=None,pixrestore_recovery_submission=None,swinir_finals_manifest=None,pixrestore_position_recovery_campaign=None,pixrestore_position_recovery_review=None,pixrestore_position_recovery_submission=None,sheaf_finals_manifest=None,pixrestore_position_finals_manifest=None,original_mist_pr_review=None):
    snapshot=read(snapshot_path);require(snapshot.get('read_only')is True and snapshot.get('no_models_or_checkpoint_payloads_loaded')is True,'Read-only actual collector required')
    queue=queue_rows(snapshot);out=site/'dist';published=json.loads(subprocess.check_output(['git','-C',str(site),'show','HEAD:dist/data/index.json']))
    data=read(out/'data/index.json');before=ranked(published);updates={};sources=[];new_scores=0;curve_updates={}
    def source(path,label):
        path=Path(path);row=dict(file=str(path.resolve().relative_to(workspace.resolve())),sha256=sha(path),label=label)
        sources.append(row);return row
    observation=source(sealed_snapshot(snapshot_path,workspace),'Source-bound current breast execution observations; final JSON projection is not scored evidence')
    records=read(raw_manifest)['records']if raw_manifest else {}
    summaries={r['id']:r for r in data['runs']}
    for target in snapshot['targets']:
        if target['id']not in LEGACY:continue
        rid,_,_=LEGACY[target['id']];require(rid in summaries,'Existing reviewed breast run missing')
        run=read(out/'data/runs'/f'{rid}.json');require(run['model']==target['model'] and DATASETS[target['dataset']]in run['datasets'],'Actual target and public run differ')
        require(run.get('training_job')==target['job_id'],'Legacy scheduler identity changed without a reviewed replacement')
        apply_status(run,target,snapshot,queue)
        if observation not in run['sources']:run['sources'].append(observation)
        if rid in records:
            record=records[rid];_,_,raw=validate_raw_record(run,record,workspace)
            if 'final_evaluation.json'in raw:new_scores+=add_qualified_final(run,record,workspace,site,source,before)
            if 'history.jsonl'in raw:
                curve_updates[rid]=merge_raw_history(run,raw['history.jsonl'],out/'downloads'/f'{rid}_curves.csv')
                run['curve_snapshot_utc']=record['captured_utc']
                history_binding=source(raw['history.jsonl'],'Exact complete native scalar history')
                if history_binding not in run['sources']:run['sources'].append(history_binding)
        updates[rid]=run
    if publication_review:
        from reviewed_breast_cohort import integrate
        policy=read(site/'tools/published-models.json')
        known={r['id']:r for r in data['runs']}
        for rid,row in list(known.items()):
            if row['model']in {'m2plgan','pixrestore','sheafstain'}:known[rid]=read(out/'data/runs'/f'{rid}.json')
        if original_mist_pr_review:
            from original_mist_pr_final import status_view
            known=status_view(known,workspace,original_mist_pr_review)
        binding=source(publication_review,'Independent paper and exact recipe eligibility; status-only, no score qualification')
        for run in integrate(data,known,snapshot,queue,workspace,publication_review,policy):
            for item in [observation,binding]:
                if item not in run['sources']:run['sources'].append(item)
            updates[run['id']]=run
    if any(p is not None for p in [native_campaign,native_review,native_submission]):
        require(all(p is not None for p in [native_campaign,native_review,native_submission]),'All native campaign/review/release bindings required')
        from native_breast_status import integrate, reviewed_native, admitted_policy
        native_rows=reviewed_native(native_campaign,native_review,native_submission)
        policy_path=site/'tools/published-models.json';policy=admitted_policy(read(policy_path),native_rows,native_review,native_submission)
        policy_path.write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n')
        known={r['id']:r for r in data['runs']}
        for rid in list(known):
            if rid.startswith('bci_native__'):known[rid]=read(out/'data/runs'/f'{rid}.json')
        bindings=[source(p,label)for p,label in [(native_campaign,'Exact native BCI five-family campaign'),(native_review,'Independent native source/configuration review'),(native_submission,'Actual durable native release receipt')]]
        preserved_native=[]
        for run in integrate(data,known,snapshot,queue,native_campaign,native_review,native_submission,read(site/'tools/published-models.json'),published_evaluations=before):
            for item in [observation,*bindings]:
                if item not in run['sources']:run['sources'].append(item)
            updates[run['id']]=run
            if any(e.get('rankable')for e in run['evaluations']):preserved_native.append(run['id'])
        if preserved_native:
            from native_breast_finals import admit_qualified
            policy_path.write_text(json.dumps(admit_qualified(read(policy_path),preserved_native),indent=2,ensure_ascii=False)+'\n')
    if native_finals_manifest:
        require(all(p is not None for p in [native_campaign,native_review,native_submission,auxiliary_evaluation_release]),'Native finals require the exact training and auxiliary evaluation releases')
        from native_breast_finals import load_profile,verify_training,import_final,repair_activity,admit_qualified,FINAL_REQUIRED,REQUIRED,canonical
        profile=load_profile(workspace);raw_native=read(native_finals_manifest)
        require(raw_native.get('schema')=='native_breast_raw_evidence_v1'and raw_native.get('read_only')is True,'Actual native raw evidence manifest required')
        require(set(raw_native['records'])==set(native_rows),'Raw capture must cover the exact five native tasks')
        qualified=[]
        for rid,row in native_rows.items():
            run=updates[rid];record=raw_native['records'][rid];task=row['task']
            already=[e for e in run['evaluations']if e.get('rankable')]
            if already:
                require(all(before.get((rid,e['id']))==e for e in already),'Native re-export may preserve only complete previously published evaluation payloads')
                qualified.append(rid)
            if REQUIRED<=set(record['files']):
                bound=verify_training(task,record,profile,workspace,require_complete=False)
                curve_updates[rid]=merge_raw_history(run,bound['paths']['history.jsonl'],out/'downloads'/f'{rid}_curves.csv')
                run['curve_snapshot_utc']=record['captured_utc']
                binding=source(bound['paths']['history.jsonl'],'Exact production scalar history; technical gate history excluded')
                if binding not in run['sources']:run['sources'].append(binding)
                # Only the exact observed optional-field traceback can replace
                # the failed parent's presentation with a real repair job.
                if bound['status'].get('complete')is True:
                    observed=next(r for r in bound['capture']['records']if r['run_id']==rid)
                    logs='\n'.join(r['text']for r in observed.get('logs',{}).values())
                    if "KeyError: 'target_space'"in logs and "cfg['data']['target_space']"in logs:
                        run=repair_activity(run,task,record,profile,workspace,auxiliary_evaluation_release)
            if FINAL_REQUIRED<=set(record['files']):
                previous=len(run['evaluations']);run,protocol_review=import_final(run,record,profile,workspace,source)
                new_scores+=len(run['evaluations'])-previous;qualified.append(rid)
                path=out/'data/protocol-reviews'/(profile['metric_review']['source_sha256']+'_bci_native_rgb.json');raw=canonical(protocol_review)
                path.parent.mkdir(exist_ok=True)
                if path.exists():require(path.read_bytes()==raw,'Immutable native BCI metric review changed')
                else:path.write_bytes(raw)
            updates[rid]=run
        policy_path=site/'tools/published-models.json';policy=admit_qualified(read(policy_path),qualified)
        policy_path.write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n')
    if any(p is not None for p in [architecture_campaign,architecture_review,architecture_submission]):
        require(all(p is not None for p in [architecture_campaign,architecture_review,architecture_submission]),'All architecture campaign/review/release bindings required')
        from breast_architecture_status import reviewed,admit,integrate
        rows=reviewed(architecture_campaign,architecture_review,architecture_submission)
        policy_path=site/'tools/published-models.json';policy=admit(read(policy_path),rows,architecture_review,architecture_submission)
        policy_path.write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n')
        known={r['id']:r for r in data['runs']}
        for rid in rows:
            if rid in known:known[rid]=read(out/'data/runs'/f'{rid}.json')
        bindings=[source(p,label)for p,label in [(architecture_campaign,'Exact native MIST/IHC4BC architecture wave'),(architecture_review,'Independent architecture source/configuration review'),(architecture_submission,'Actual durable architecture release receipt')]]
        for run in integrate(data,known,snapshot,queue,rows,published_evaluations=before):
            for item in [observation,*bindings]:
                if item not in run['sources']:run['sources'].append(item)
            updates[run['id']]=run
    if any(p is not None for p in [continuation_campaign,continuation_review,continuation_submission]):
        require(all(p is not None for p in [continuation_campaign,continuation_review,continuation_submission]),'All continuation campaign/review/release bindings required')
        from legacy_breast_status import reviewed,admit,integrate
        rows=reviewed(continuation_campaign,continuation_review,continuation_submission)
        policy_path=site/'tools/published-models.json';policy=admit(read(policy_path),rows,continuation_review,continuation_submission)
        policy_path.write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n')
        known={r['id']:r for r in data['runs']}
        for rid in rows:
            if rid in known:known[rid]=read(out/'data/runs'/f'{rid}.json')
        bindings=[source(p,label)for p,label in [(continuation_campaign,'Exact native full-state breast continuation campaign'),(continuation_review,'Independent native-state migration/source review'),(continuation_submission,'Actual durable continuation release receipt')]]
        for run in integrate(data,known,snapshot,queue,rows):
            for item in [observation,*bindings]:
                if item not in run['sources']:run['sources'].append(item)
            updates[run['id']]=run
    if any(p is not None for p in [recent_continuation_campaign,recent_continuation_review,recent_continuation_submission]):
        require(all(p is not None for p in [recent_continuation_campaign,recent_continuation_review,recent_continuation_submission]),'All recent native continuation campaign/review/release bindings required')
        from recent_breast_status import reviewed,admit,integrate
        rows=reviewed(recent_continuation_campaign,recent_continuation_review,recent_continuation_submission)
        policy_path=site/'tools/published-models.json';policy=admit(read(policy_path),rows,recent_continuation_review,recent_continuation_submission)
        policy_path.write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n')
        known={r['id']:r for r in data['runs']}
        for rid in rows:
            if rid in known:known[rid]=read(out/'data/runs'/f'{rid}.json')
        bindings=[source(p,label)for p,label in [(recent_continuation_campaign,'Exact full native breast continuation campaign'),(recent_continuation_review,'Independent full-state migration, native reference and stopping review'),(recent_continuation_submission,'Actual durable full native continuation release receipt')]]
        for run in integrate(data,known,snapshot,queue,rows,published_evaluations=before):
            for item in [observation,*bindings]:
                if item not in run['sources']:run['sources'].append(item)
            updates[run['id']]=run
    if any(p is not None for p in [reference_continuation_campaign,reference_continuation_review,reference_continuation_submission]):
        require(all(p is not None for p in [reference_continuation_campaign,reference_continuation_review,reference_continuation_submission]),'All native reference-migration campaign/review/release bindings required')
        from reference_breast_status import reviewed,admit,integrate
        rows=reviewed(reference_continuation_campaign,reference_continuation_review,reference_continuation_submission)
        policy_path=site/'tools/published-models.json';policy=admit(read(policy_path),rows,reference_continuation_review,reference_continuation_submission)
        policy_path.write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n')
        known={r['id']:r for r in data['runs']}
        for rid in rows:
            if rid in known:known[rid]=read(out/'data/runs'/f'{rid}.json')
        bindings=[source(p,label)for p,label in [(reference_continuation_campaign,'Exact full-data native epoch-reference migration campaign'),(reference_continuation_review,'Independent full-state historical-prefix and private late-feature source review'),(reference_continuation_submission,'Actual durable reference-migration release receipt')]]
        for run in integrate(data,known,snapshot,queue,rows,published_evaluations=before):
            for item in [observation,*bindings]:
                if item not in run['sources']:run['sources'].append(item)
            updates[run['id']]=run
    if any(p is not None for p in [pixrestore_recovery_campaign,pixrestore_recovery_review,pixrestore_recovery_submission]):
        require(all(p is not None for p in [pixrestore_recovery_campaign,pixrestore_recovery_review,pixrestore_recovery_submission]),'All actual PixRestore replacement bindings required')
        from pixrestore_recovery_status import reviewed,admit,integrate
        rows=reviewed(pixrestore_recovery_campaign,pixrestore_recovery_review,pixrestore_recovery_submission,workspace)
        policy_path=site/'tools/published-models.json'
        policy_path.write_text(json.dumps(admit(read(policy_path),rows,pixrestore_recovery_review,pixrestore_recovery_submission),indent=2,ensure_ascii=False)+'\n')
        known={r['id']:r for r in data['runs']}
        for rid in rows:
            if rid in known:known[rid]=read(out/'data/runs'/f'{rid}.json')
        bindings=[source(p,label)for p,label in [(pixrestore_recovery_campaign,'Exact native PixRestore operational replacements'),(pixrestore_recovery_review,'Independent source and unchanged native recipe review'),(pixrestore_recovery_submission,'Actual replacement release with global quota and parent quiescence proof')]]
        for run in integrate(data,known,snapshot,queue,rows):
            for item in [observation,*bindings]:
                if item not in run['sources']:run['sources'].append(item)
            updates[run['id']]=run
            previous=updates.get(run['operational_replacement_for'])
            if previous is not None:previous['operational_replaced_by']=run['id']
    if any(p is not None for p in [pixrestore_position_recovery_campaign,pixrestore_position_recovery_review,pixrestore_position_recovery_submission]):
        require(all(p is not None for p in [pixrestore_position_recovery_campaign,pixrestore_position_recovery_review,pixrestore_position_recovery_submission]),'All actual PixRestore replacement bindings required')
        from pixrestore_position_recovery_status import reviewed,admit,integrate
        rows=reviewed(pixrestore_position_recovery_campaign,pixrestore_position_recovery_review,pixrestore_position_recovery_submission,workspace)
        policy_path=site/'tools/published-models.json'
        policy_path.write_text(json.dumps(admit(read(policy_path),rows,pixrestore_position_recovery_review,pixrestore_position_recovery_submission),indent=2,ensure_ascii=False)+'\n')
        known={r['id']:r for r in data['runs']}
        for rid in rows:
            if rid in known:known[rid]=read(out/'data/runs'/f'{rid}.json')
        bindings=[source(p,label)for p,label in [(pixrestore_position_recovery_campaign,'Exact native PixRestore operational replacements'),(pixrestore_position_recovery_review,'Independent source and unchanged native recipe review'),(pixrestore_position_recovery_submission,'Actual replacement release with global quota and parent quiescence proof')]]
        status_rows,preserved=partition_qualified_pixrestore_status(rows,known,before)
        require(not preserved or pixrestore_position_finals_manifest is not None,'Previously qualified PixRestore records require strict all-ten raw final replay')
        updates.update(preserved)
        for run in integrate(data,known,snapshot,queue,status_rows):
            for item in [observation,*bindings]:
                if item not in run['sources']:run['sources'].append(item)
            updates[run['id']]=run
            previous=updates.get(run['operational_replacement_for'])
            if previous is not None:previous['operational_replaced_by']=run['id']
    if production_curves_manifest:
        from breast_production_curves import load_profiles,import_curves
        from breast_campaign_results import bound_file
        profiles=load_profiles(workspace);raw_curves=read(production_curves_manifest)
        required_ids=set().union(*(set(p['rows'])for p in profiles.values()))
        require(raw_curves.get('schema')=='breast_production33_curves_v1'and raw_curves.get('read_only')is True
                and set(raw_curves.get('records',{}))==required_ids,'Exact reviewed production-curve observation required')
        binding=source(production_curves_manifest,'Source-bound actual production scalar histories and native GPU checks')
        for profile in profiles.values():
            for rid in profile['rows']:
                require(rid in updates,'Production curves require a reviewed current execution record')
                record=raw_curves['records'][rid]
                run,proof=import_curves(updates[rid],record,profile,workspace)
                if proof['eligible']:
                    history=bound_file(record['files']['history.jsonl'],workspace)
                    curve_updates[rid]=merge_raw_history(run,history,out/'downloads'/f'{rid}_curves.csv')
                    for item in [binding,source(history,'Exact production scalar history; private technical checks excluded')]:
                        if item not in run['sources']:run['sources'].append(item)
                updates[rid]=run
    if completed_finals_manifest:
        from completed_breast_finals_v2 import load_profiles, expected_ids, import_final, admit_qualified
        from native_breast_finals import canonical
        profiles=load_profiles(workspace);raw_completed=read(completed_finals_manifest)
        require(raw_completed.get('schema')=='completed_breast25_raw_evidence_v2'
                and raw_completed.get('read_only')is True
                and set(raw_completed.get('records',{}))==expected_ids(),
                'Exact raw source-bound evidence for the twenty-five completed native breast runs required')
        binding=source(completed_finals_manifest,'Full source-bound production histories, actual gates and selected-checkpoint final reports')
        qualified=[]
        for profile in profiles.values():
            for rid in profile['rows']:
                require(rid in updates,'Qualified final requires its reviewed current execution record')
                run=updates[rid];previous=len(run['evaluations'])
                run,review=import_final(run,raw_completed['records'][rid],profile,workspace,source)
                new_scores+=len(run['evaluations'])-previous;qualified.append(rid)
                if binding not in run['sources']:run['sources'].append(binding)
                from breast_campaign_results import bound_file
                history=bound_file(raw_completed['records'][rid]['files']['history.jsonl'],workspace)
                curve_updates[rid]=merge_raw_history(run,history,out/'downloads'/f'{rid}_curves.csv')
                history_binding=source(history,'Exact production scalar history; private technical checks excluded')
                if history_binding not in run['sources']:run['sources'].append(history_binding)
                path=out/'data/protocol-reviews'/(profile['source']+'_breast_native_rgb.json');raw=canonical(review)
                path.parent.mkdir(exist_ok=True)
                if path.exists():require(path.read_bytes()==raw,'Immutable native breast metric review changed')
                else:path.write_bytes(raw)
                updates[rid]=run
        policy_path=site/'tools/published-models.json'
        policy_path.write_text(json.dumps(admit_qualified(read(policy_path),qualified),indent=2,ensure_ascii=False)+'\n')
    if swinir_finals_manifest:
        from swinir_breast_finals import load_profiles, expected_ids, import_final, admit_qualified
        from native_breast_finals import canonical
        profiles=load_profiles(workspace);raw_completed=read(swinir_finals_manifest)
        require(raw_completed.get('schema')=='swinir_breast8_raw_evidence_v1'
                and raw_completed.get('read_only')is True
                and set(raw_completed.get('records',{}))==expected_ids(),
                'Exact raw source-bound evidence for the eight completed native SwinIR breast runs required')
        binding=source(swinir_finals_manifest,'Full source-bound production histories, actual gates and selected-checkpoint final reports')
        qualified=[]
        for profile in profiles.values():
            for rid in profile['rows']:
                require(rid in updates,'Qualified final requires its reviewed current execution record')
                run=updates[rid];previous=len(run['evaluations'])
                run,review=import_final(run,raw_completed['records'][rid],profile,workspace,source)
                new_scores+=len(run['evaluations'])-previous;qualified.append(rid)
                if binding not in run['sources']:run['sources'].append(binding)
                from breast_campaign_results import bound_file
                history=bound_file(raw_completed['records'][rid]['files']['history.jsonl'],workspace)
                curve_updates[rid]=merge_raw_history(run,history,out/'downloads'/f'{rid}_curves.csv')
                history_binding=source(history,'Exact production scalar history; private technical checks excluded')
                if history_binding not in run['sources']:run['sources'].append(history_binding)
                path=out/'data/protocol-reviews'/(profile['source']+'_breast_native_rgb.json');raw=canonical(review)
                path.parent.mkdir(exist_ok=True)
                if path.exists():require(path.read_bytes()==raw,'Immutable native breast metric review changed')
                else:path.write_bytes(raw)
                updates[rid]=run
        policy_path=site/'tools/published-models.json'
        policy_path.write_text(json.dumps(admit_qualified(read(policy_path),qualified),indent=2,ensure_ascii=False)+'\n')
    if sheaf_finals_manifest:
        from sheaf_breast_finals import load_profiles, expected_ids, import_final, admit_qualified, REQUIRED
        from native_breast_finals import canonical
        profiles=load_profiles(workspace);raw_completed=read(sheaf_finals_manifest)
        require(raw_completed.get('schema')=='sheaf_breast10_raw_evidence_v1'
                and raw_completed.get('read_only')is True
                and set(raw_completed.get('records',{}))==expected_ids(),
                'Exact raw source-bound evidence for the ten exact SHEAF native reference-migration tasks required')
        binding=source(sheaf_finals_manifest,'Full source-bound production histories, actual gates and selected-checkpoint final reports')
        qualified=[]
        for profile in profiles.values():
            for rid in profile['rows']:
                from breast_campaign_results import bound_file
                candidate=raw_completed['records'][rid]
                if not REQUIRED<=set(candidate.get('files',{})):continue
                status=read(bound_file(candidate['files']['status.json'],workspace))
                if status.get('complete')is not True:continue
                require(rid in updates,'Qualified final requires its reviewed current execution record')
                run=updates[rid];previous=len(run['evaluations'])
                run,review=import_final(run,raw_completed['records'][rid],profile,workspace,source)
                new_scores+=len(run['evaluations'])-previous;qualified.append(rid)
                if binding not in run['sources']:run['sources'].append(binding)
                from breast_campaign_results import bound_file
                history=bound_file(raw_completed['records'][rid]['files']['history.jsonl'],workspace)
                curve_updates[rid]=merge_raw_history(run,history,out/'downloads'/f'{rid}_curves.csv')
                history_binding=source(history,'Exact production scalar history; private technical checks excluded')
                if history_binding not in run['sources']:run['sources'].append(history_binding)
                path=out/'data/protocol-reviews'/(profile['source']+'_breast_native_rgb.json');raw=canonical(review)
                path.parent.mkdir(exist_ok=True)
                if path.exists():require(path.read_bytes()==raw,'Immutable native breast metric review changed')
                else:path.write_bytes(raw)
                updates[rid]=run
        policy_path=site/'tools/published-models.json'
        policy_path.write_text(json.dumps(admit_qualified(read(policy_path),qualified),indent=2,ensure_ascii=False)+'\n')
        if qualified:data['snapshot']=max(data['snapshot'],raw_completed['captured_utc'])
    if pixrestore_position_finals_manifest:
        from pixrestore_breast_finals import load_profiles, expected_ids, import_final, admit_qualified, REQUIRED
        from native_breast_finals import canonical
        profiles=load_profiles(workspace);raw_completed=read(pixrestore_position_finals_manifest)
        require(raw_completed.get('schema')=='pixrestore_breast10_raw_evidence_v1'
                and raw_completed.get('read_only')is True
                and set(raw_completed.get('records',{}))==expected_ids(),
                'Exact raw evidence for all ten selected-position PixRestore native finals required')
        binding=source(pixrestore_position_finals_manifest,'Full native PixRestore histories, actual learned/resume/parent-position proofs and selected final reports')
        qualified=[]
        for profile in profiles.values():
            for rid in profile['rows']:
                from breast_campaign_results import bound_file
                candidate=raw_completed['records'][rid]
                require(REQUIRED<=set(candidate.get('files',{})), 'Every selected-position PixRestore final needs complete raw evidence')
                require(read(bound_file(candidate['files']['status.json'],workspace)).get('complete')is True,
                        'Every selected-position PixRestore native run must actually be complete')
                require(rid in updates,'Qualified final requires its reviewed current execution record')
                run=updates[rid];previous=len(run['evaluations'])
                run,review=import_final(run,candidate,profile,workspace,source)
                new_scores+=len(run['evaluations'])-previous;qualified.append(rid)
                if binding not in run['sources']:run['sources'].append(binding)
                history=bound_file(candidate['files']['history.jsonl'],workspace)
                curve_updates[rid]=merge_raw_history(run,history,out/'downloads'/f'{rid}_curves.csv')
                history_binding=source(history,'Exact production scalar history; private technical checks excluded')
                if history_binding not in run['sources']:run['sources'].append(history_binding)
                path=out/'data/protocol-reviews'/(profile['source']+'_breast_native_rgb.json');raw=canonical(review)
                path.parent.mkdir(exist_ok=True)
                if path.exists():require(path.read_bytes()==raw,'Immutable native breast metric review changed')
                else:path.write_bytes(raw)
                updates[rid]=run
        policy_path=site/'tools/published-models.json'
        policy_path.write_text(json.dumps(admit_qualified(read(policy_path),qualified),indent=2,ensure_ascii=False)+'\n')
        data['snapshot']=max(data['snapshot'],raw_completed['captured_utc'])
    if original_mist_pr_review:
        from original_mist_pr_final import integrate, RID
        run=updates.get(RID) or read(out/'data/runs'/f'{RID}.json')
        previous=len(read(out/'data/runs'/f'{RID}.json')['evaluations']);policy_path=site/'tools/published-models.json'
        run,policy=integrate(run,read(policy_path),workspace,original_mist_pr_review)
        policy_path.write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n')
        new_scores+=len(run['evaluations'])-previous
        binding=source(original_mist_pr_review,'Independent original M2PL MIST/PR native finite-state/fullVALTEST qualification; no new training')
        if binding not in run['sources']:run['sources'].append(binding)
        run['native_stopping_review_required']=False
        updates[RID]=run
        data['snapshot']=max(data['snapshot'],max(e['as_of']for e in run['evaluations']))
    require(updates,'No reviewed breast records found in collector')
    # The first published capture used the mutable convenience pointer. Retain
    # its exact SHA while resolving it to an existing immutable archived capture.
    archived={sha(p):p for p in (workspace/'artifacts/breast_gaps_20261130').glob('live_status_*.json')}
    for run in updates.values():
        for binding in run.get('sources',[]):
            if binding.get('file')=='artifacts/breast_gaps_20261130/live_status.json':
                require(binding['sha256']in archived,'Historical breast observation archive is missing')
                binding['file']=str(archived[binding['sha256']].relative_to(workspace))
    full=[]
    for previous in data['runs']:
        run=updates.get(previous['id'])
        if run is None:full.append(previous);continue
        row={k:v for k,v in run.items()if k not in {'curves','gallery','distributions','configuration','live_status','research_validation_report'}}
        row.update(has_curves=bool(run.get('curves')),image_count=len(run.get('gallery',[])),distribution_splits=list(run.get('distributions',{})))
        full.append(row)
    original_ids={r['id']for r in full}
    for rid,run in updates.items():
        if rid in original_ids:continue
        row={k:v for k,v in run.items()if k not in {'curves','gallery','distributions','configuration','live_status','research_validation_report'}}
        row.update(has_curves=bool(run.get('curves')),image_count=len(run.get('gallery',[])),distribution_splits=list(run.get('distributions',{})))
        full.append(row)
    data['runs']=full;preserved=verify_preserved(before,data)
    for item in data.get('followup_campaigns',[]):
        if item.get('run_id')in updates:
            run=updates[item['run_id']];item.update(state=run['state'],observed_utc=run['status_as_of'])
    for item in data.get('runnable_campaign',{}).get('runs',[]):
        if item.get('run_id')in updates:item.update(state=updates[item['run_id']]['state'],observed_utc=updates[item['run_id']]['status_as_of'])
    for item in data.get('her2match_campaign',{}).get('rows',[]):
        if item.get('run_id')in updates:
            run=updates[item['run_id']];status='evaluated'if run.get('evaluation_complete')else 'queued'if run['scheduler_status']=='PENDING'else 'training'if run['execution_active']else 'checking'if run['training_complete']else 'prepared'
            item.update(status=status,scientific_status=run['state'],step=run.get('last_step'),training_complete=run['training_complete'],reason=run.get('new_scores_withheld_reason',item.get('reason')),test_score_available=any(e.get('rankable')and e['dataset']=='her2match'and e['split']=='test'for e in run['evaluations']))
    if data.get('her2match_campaign'):
        data['her2match_campaign'].update(snapshot=snapshot['captured_utc'],counts=dict(Counter(r['status']for r in data['her2match_campaign']['rows'])))
    auxiliary=[]
    if auxiliary_evaluation_release:
        auxiliary=auxiliary_evaluation_jobs(auxiliary_evaluation_release,{r['id']:r for r in full},snapshot,queue)
    activity=update_gpu_activity(data,updates,snapshot,queue,auxiliary)
    if auxiliary_evaluation_release:
        binding=source(auxiliary_evaluation_release,'Actual auxiliary held-out evaluation allocations; zero new logical models or scores')
        if binding not in activity.setdefault('sources',[]):activity['sources'].append(binding)
    data['snapshot']=max(data['snapshot'],snapshot['captured_utc'])
    data.setdefault('audit',{})['breast_status_observed_utc']=snapshot['captured_utc']
    data['breast_campaign']=dict(snapshot=snapshot['captured_utc'],runs=[dict(run_id=r['id'],model=r['model'],datasets=r['datasets'],state=r['state'],execution_active=r['execution_active'],job=r['training_job'],step=r.get('last_step'),result_verification_pending=r['result_verification_pending'])for r in updates.values()],download='data/breast-campaign.json')
    for model in data['models']:
        mine=[r for r in full if r['model']==model['id']];model.update(runs=len(mine),evaluated_runs=sum(any(e.get('rankable')and e['split']=='test'for e in r['evaluations'])for r in mine),datasets=sorted({e['dataset']for r in mine for e in r['evaluations']if e.get('rankable')}))
    # All checks above precede public run/index writes. No stale global rebuild.
    from refresh_live_results import write,write_csv
    for rid,run in updates.items():write(out/'data/runs'/f'{rid}.json',run)
    for rid,curves in curve_updates.items():
        write_csv(out/'downloads'/f'{rid}_curves.csv',['tag','step_or_epoch','value'],([tag,x,y]for tag,points in curves.items()for x,y in points))
    write(out/'data/index.json',data);write(out/'data/breast-campaign.json',data['breast_campaign'])
    if data.get('her2match_campaign'):write(out/'data/her2match-campaign.json',data['her2match_campaign'])
    if data.get('runnable_campaign'):write(out/'data/runnable-campaign.json',data['runnable_campaign'])
    if data.get('gpu_activity'):write(out/'data/gpu-activity.json',data['gpu_activity'])
    if new_scores:
        keys=sorted(data['metrics']);write_csv(out/'downloads/results.csv',['run_id','model','dataset','marker','split','protocol','tiles','rankable','training_hours']+keys,
            ([r['id'],r['name'],e['dataset'],e['marker'],e['split'],e['protocol'],e['n'],e['rankable'],r.get('training_hours')]+[e['metrics'].get(k)for k in keys]for r in full for e in r['evaluations']))
    if (site/'tools/published-models.json').exists():
        from publication_policy import apply_policy
        apply_policy(out,read(site/'tools/published-models.json'))
        preserved=verify_preserved(before,read(out/'data/index.json'))
    report=dict(snapshot=snapshot['captured_utc'],previous_rankable_payloads_preserved=preserved,new_scores=new_scores,updated_run_ids=sorted(updates),sources=sources)
    write(out/'data/breast-refresh-reconciliation.json',report)
    return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[2]);parser.add_argument('--snapshot',type=Path,required=True);parser.add_argument('--raw-evidence',type=Path);parser.add_argument('--publication-review',type=Path);parser.add_argument('--native-campaign',type=Path);parser.add_argument('--native-review',type=Path);parser.add_argument('--native-submission',type=Path);parser.add_argument('--architecture-campaign',type=Path);parser.add_argument('--architecture-review',type=Path);parser.add_argument('--architecture-submission',type=Path);parser.add_argument('--continuation-campaign',type=Path);parser.add_argument('--continuation-review',type=Path);parser.add_argument('--continuation-submission',type=Path);parser.add_argument('--auxiliary-evaluation-release',type=Path);parser.add_argument('--request-raw',action='store_true')
    for field in ['campaign','review','submission']:
        parser.add_argument('--recent-continuation-'+field,type=Path)
        parser.add_argument('--reference-continuation-'+field,type=Path)
        parser.add_argument('--pixrestore-recovery-'+field,type=Path)
        parser.add_argument('--pixrestore-position-recovery-'+field,type=Path)
    parser.add_argument('--native-finals-manifest',type=Path)
    parser.add_argument('--completed-finals-manifest',type=Path)
    parser.add_argument('--production-curves-manifest',type=Path)
    parser.add_argument('--swinir-finals-manifest',type=Path)
    parser.add_argument('--sheaf-finals-manifest',type=Path)
    parser.add_argument('--pixrestore-position-finals-manifest',type=Path)
    parser.add_argument('--original-mist-pr-review',type=Path)
    args=parser.parse_args()
    if args.request_raw:print(json.dumps(raw_request(args.workspace,read(args.snapshot)),indent=2));return
    print(json.dumps(refresh(Path(__file__).resolve().parents[1],args.workspace,args.snapshot,args.raw_evidence,args.publication_review,args.native_campaign,args.native_review,args.native_submission,args.architecture_campaign,args.architecture_review,args.architecture_submission,args.continuation_campaign,args.continuation_review,args.continuation_submission,args.auxiliary_evaluation_release,args.recent_continuation_campaign,args.recent_continuation_review,args.recent_continuation_submission,args.native_finals_manifest,args.reference_continuation_campaign,args.reference_continuation_review,args.reference_continuation_submission,args.completed_finals_manifest,args.production_curves_manifest,args.pixrestore_recovery_campaign,args.pixrestore_recovery_review,args.pixrestore_recovery_submission,args.swinir_finals_manifest,args.pixrestore_position_recovery_campaign,args.pixrestore_position_recovery_review,args.pixrestore_position_recovery_submission,args.sheaf_finals_manifest,args.pixrestore_position_finals_manifest,args.original_mist_pr_review),indent=2))


if __name__=='__main__':main()
