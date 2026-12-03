"""Execution-only first14 breast marker expansion; never imports score rows."""
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path

SOURCE='7787aa239153d5234363f0af1537ea6bfb8646222f799e57b2ed34025526cb58'
CAMPAIGN='81783f17c755bd955102997b3b88f3d6c9dde761947dff9a56a992b1908aa102'
ROOT='/sofia/projects/2026_059/virtual_staining/breast_marker_expansion_20261203_v1'
INDICES=list(range(72,80))+list(range(130,136))
ARRAY='1701458'
PREFIX='artifacts/breast_expansion_20261203/'
PINS={
 'campaign':('preparation/production/prepared/production_release_campaign.json',CAMPAIGN),
 'review':('preparation/production/independent_production_review.json','32308ddcdc08e90f87b4d22850e70f0c2d09e9a0a6bd4bc0fade70ce25d26b95'),
 'gates':('preparation/production/actual_gate_capture.json','1e21f59ce43d8f9eadf36fb2f39d34f752b25fd3526a0230d9fdd17ae56993aa'),
 'release_review':('preparation/production_release/independent_release_review.json','828f09f5b283523f3fc008b8ab4a425886759b0e569dc7e33cd8e8d5d35d10e7'),
 'release':('preparation/production_release/actual_release_receipt.json','d0c9dd53d68fb24b5d52e2c2022af2dc7f122aa84d40821f59d9fecb49b748a8'),
}
COLLECTOR='6f4aa2acab0485a95b9b380870fff58e1c17c1bc4c45f76db7d24f890c6616bc'
BASE_COLLECTOR='9580b437f5f9499a0bf15f50f90a81f747522462202c03d5272d267e815dbddf'
REMOTE_COLLECTOR='c09cebe1efc9923530f45e12c2a6ad1a3186749932711ff1c803f7a1634a6d7e'
ACTIVE={'PENDING','RUNNING','CONFIGURING','SUSPENDED','REQUEUED','REQUEUE_FED'}
FAILED={'FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE'}
NAMES={'dclgan':'DCLGAN','implicitstainer':'ImplicitStainer'}


def require(value,message):
    if not value:raise ValueError(message)


def load_contract(workspace):
    workspace=Path(workspace);contract={}
    for key,(relative,digest)in PINS.items():
        path=workspace/(PREFIX+relative)
        require(not path.is_symlink()and path.is_file()and hashlib.sha256(path.read_bytes()).hexdigest()==digest,'Exact reviewed '+key+' bytes required')
        contract[key]=json.loads(path.read_text())
    verify_contract(contract)
    return contract


def verify_contract(contract):
    plan,review,gates,release,release_review=(contract[k]for k in ['campaign','review','gates','release','release_review'])
    require(plan['source_sha256']==SOURCE and plan['remote_root']==ROOT and plan['production_selected_indices']==INDICES and len(plan['tasks'])==136,'Exact first14 immutable source/campaign required')
    require(plan['active_scope_targets']==120 and plan['remaining_active_preparable_targets']==98 and plan['remaining_MCS_quality_hold_targets']==8 and plan['remaining_user_excluded_targets']==16,'Selected/prepared/quality-held/excluded scopes must remain separate')
    require(review.get('passed')is True and review['production_campaign_sha256']==CAMPAIGN and review['source_sha256']==SOURCE and review['selected_indices']==INDICES,'Independent scientific recipe and production review required')
    for key in ['all14_actual_native_learned_resume_exact9_image_gate_proofs_replayed','all28_native_technical_checkpoints_full_SHA_and_stat_evidence_verified','source_manifest_761_and_all136_configurations_verified','technical_weights_never_initialize_production']:
        require(review.get(key)is True,'Actual native gate/source/fresh-production proof required')
    jobs=[ARRAY+'_'+str(i)for i in INDICES]
    require(release.get('passed')is True and release.get('gate_only')is False and release.get('production_release_authorized')is True and release['source_sha256']==SOURCE and release['production_campaign_sha256']==CAMPAIGN and release['actual_task_job_ids']==jobs and release['released_ids']==jobs and release.get('released_utc'),'Actual full-training release required; held gates are not production')
    require(release_review.get('passed')is True and release_review['actual_task_job_ids']==jobs and release_review['actual_array_job_id']==ARRAY and release_review['source_sha256']==SOURCE and release_review['production_campaign_sha256']==CAMPAIGN,'Actual exact logical production IDs and release review required')
    require(all(release['expected'].get(k)==v for k,v in release_review.items()if k in release['expected']),'Actual release and independent release review bindings differ')
    records={r['index']:r for r in gates['records']}
    require(gates.get('passed')is True and gates['source_sha256']==SOURCE and set(records)==set(INDICES),'All fourteen actual native readiness gates required')
    for index in INDICES:
        task=plan['tasks'][index];gate=records[index];actual=release['actual_final_resources'][ARRAY+'_'+str(index)]
        require(task['index']==index and task['production_release_authorized']is True and task['actual_native_gate_passed']is True and task['fresh_from_scratch']is True and task['model']in NAMES,'Only reviewed full-training targets may be displayed')
        require(task['run_dir']==ROOT+'/runs/'+task['id']and task['smoke_run']==ROOT+'/technical_gates/'+task['id']and task['source_sha256']==SOURCE,'Exact production and technical paths required')
        require(gate['id']==task['id']and gate['config_sha256']==task['config_sha256']and gate['scientific_config_sha256']==task['scientific_config_sha256']and gate['smoke_receipt']['production_quality_result']is False,'Native gate identity must not become a quality result')
        proof=gate['smoke_receipt']
        require(proof['source_sha256']==SOURCE and proof['world_size']==4 and proof['validation_tiles_recomputed']==9 and proof['first_leg_step']==1 and proof['resumed_step']==4
                and all(proof.get(k)is True for k in ['passed','full_width','resume','positive_learning_rate','actual_learned_optimizer_resume','actual_model_tensor_update']),
                'Actual full-capacity four-rank positive-LR learned resume gate required')
        require(actual['ArrayJobId']==ARRAY and actual['ArrayTaskId']==str(index)and actual['Command']==ROOT+'/production.slurm'and actual['WorkDir']==ROOT and actual['JobId'].isdigit(),'Actual released array identity/source command required')
    require({i for i,t in enumerate(plan['tasks'])if t['production_release_authorized']}==set(INDICES),'No other target is authorized as a released production run')
    return {plan['tasks'][i]['public_run_id']:plan['tasks'][i]for i in INDICES}


def queue_rows(snapshot):
    require(snapshot['queue'].get('returncode')==0,'Actual expanded production queue required')
    result={}
    for line in snapshot['queue']['stdout'].splitlines():
        fields=line.split('|',4)
        require(len(fields)==5 and fields[0]not in result,'Unique exact expanded queue fields required')
        job,state,gpus,command,workdir=fields
        if job.startswith(ARRAY+'_'):
            require(job in {ARRAY+'_'+str(i)for i in INDICES}and gpus=='gres/gpu:4'and command==ROOT+'/production.slurm'and workdir==ROOT,'Foreign production task or changed four-GPU source command')
        result[job]=dict(status=state,gpus=gpus,command=command,workdir=workdir)
    return result


def verify_snapshot(snapshot,contract):
    require(snapshot.get('schema')=='first14_breast_full_training_metadata_capture_v1'and snapshot.get('read_only')is True and snapshot.get('no_checkpoint_payload_reads')is True and snapshot.get('no_HPC_mutations')is True,'Read-only full-training capture required')
    require(snapshot.get('collector_sha256')==COLLECTOR and snapshot.get('base_collector_sha256')==BASE_COLLECTOR and snapshot.get('exact_remote_source_sha256')==REMOTE_COLLECTOR,'Exact reviewed metadata collector required')
    require(snapshot['production_array_job_id']==ARRAY and snapshot['production_campaign_sha256']==CAMPAIGN,'Only actual released production1701458 may supply progress')
    require(datetime.fromisoformat(snapshot['captured_utc'])>=datetime.fromisoformat(contract['release']['released_utc']),'Production observations must follow actual release')
    require(len(snapshot['rows'])==14 and {r['index']for r in snapshot['rows']}==set(INDICES),'Exactly fourteen distinct production records required')
    tasks=verify_contract(contract);by_index={t['index']:t for t in tasks.values()};gates={r['index']:r for r in contract['gates']['records']}
    for row in snapshot['rows']:
        task=by_index[row['index']]
        require(all(row[k]==task[k]for k in ['id','model','dataset','marker'])and row['job_id']==ARRAY+'_'+str(row['index'])and row['gate_job_id']=='1701288_'+str(row['index']),'Production and technical job identities must remain separate')
        technical=row['technical_metadata']['smoke_receipt.json']
        require(technical.get('exists')is True and technical['data']==gates[row['index']]['smoke_receipt']and technical['sha256']==gates[row['index']]['smoke_receipt_sha256'],'Actual previously verified readiness gate changed')
        for name,value in row['production_metadata'].items():
            if value.get('exists'):require(value['path']==task['run_dir']+'/'+name,'Only actual production metadata may supply progress')
        status=row['production_metadata']['status.json']
        provenance=row['production_metadata']['training_source.json']
        if status.get('exists'):
            require(provenance.get('exists')is True,'Saved production updates require production source provenance')
            source=provenance['data'];actual=contract['release']['actual_final_resources'][row['job_id']]
            expected=dict(source_sha256=SOURCE,code_dir=task['code_dir'],controller_sha256=contract['campaign']['controller_sha256'],scientific_config_sha256=task['scientific_config_sha256'],model=task['model'],dataset=task['dataset'],world_size=4)
            require(all(source.get(k)==v for k,v in expected.items())and source.get('job_id')in {row['job_id'],actual['JobId']},'Actual production source/recipe/four-rank/job provenance differs')
            step=status['data'].get('step');require(type(step)is int and step>=0,'Saved production step must be an actual nonnegative integer')
    return tasks,queue_rows(snapshot)


def import_runs(snapshot,contract,known,configurations,binding):
    from architecture_catalog import create_run
    tasks,queue=verify_snapshot(snapshot,contract);rows={r['index']:r for r in snapshot['rows']};out=[]
    accounting={}
    require(snapshot['accounting'].get('returncode')==0,'Actual production accounting required')
    for line in snapshot['accounting']['stdout'].splitlines():
        fields=line.split('|')
        if fields[-1]=='':fields.pop()
        require(len(fields)==5 and fields[0]not in accounting,'Unique exact five-field production accounting required')
        accounting[fields[0]]=fields[2]
    for rid,task in tasks.items():
        previous=known.get(rid)
        if previous:
            require(previous['source_sha256']==SOURCE and previous['scientific_config_sha256']==task['scientific_config_sha256']and previous['evaluations']==[],'Execution-only importer cannot alter a scientific evaluation or foreign record')
            require(previous['status_as_of']<=snapshot['captured_utc'],'Do not regress a newer production observation')
        row=rows[task['index']];job=row['job_id'];production=row['production_metadata'];status=production['status.json'].get('data',{});step=status.get('step')
        code=queue[job]['status']if job in queue else accounting.get(job,'UNKNOWN')
        require(code in ACTIVE|FAILED|{'COMPLETED','COMPLETING','UNKNOWN'},'Explicit actual production scheduler state required')
        phase=production['launch_state.json'].get('data',{}).get('phase')
        failure=production['failure.json'].get('exists')is True or code in FAILED or phase in {'failed','evaluation_failed'}
        complete=status.get('complete')is True
        state=('Failed / needs attention'if failure else'Queued for native training'if code=='PENDING'else'Training'if code in ACTIVE else'Training stopped / final qualification pending'if complete else'Allocation ended / progress review pending')
        run=copy.deepcopy(previous)if previous else create_run(rid,task['model'],task['dataset'],NAMES,marker=task['marker'],configuration=configurations[rid],variant='Native schedule + fresh validation patience · from scratch')
        run.update(state=state,source_sha256=SOURCE,scientific_config_sha256=task['scientific_config_sha256'],config_sha256=task['config_sha256'],crop_size=256,train_tiles=task['full_split_counts']['train'],
            gate_passed=True,native_gate_evidence=dict(world_size=4,actual_tensor_update=True,positive_learning_rate=True,sha256=row['technical_metadata']['smoke_receipt.json']['sha256'],technical_only=True,production_quality_result=False),
            native_gate_job=row['gate_job_id'],training_job=job,scheduler_status=code,execution_active=code in ACTIVE and not failure,execution_failed=failure,
            execution_phase='failed'if failure else'queued_production'if code=='PENDING'else(phase or'production_training')if code in ACTIVE else'production_allocation_ended',
            status_as_of=snapshot['captured_utc'],last_step=step,max_steps=task['native_minimum']['horizon'],native_minimum=copy.deepcopy(task['native_minimum']),
            training_complete=complete,evaluation_complete=False,native_adequacy_verified=False,result_verification_pending=complete,independent_final_qualification_pending=True,
            status_evidence_projection_only=True,clinical_score_evaluation=False,fresh_from_scratch=True,marker_pooling=False,dataset_pooling=False,strict_author_reproduction=False,published_method_adaptation=True,
            training_hours=None,gpu_hours=None,position=None,selection=None,registered_only=step is None,full_report_observed_but_not_qualified=production['final_evaluation.json'].get('exists')is True,
            new_scores_withheld_reason='Full native training adequacy and independent selected validation/test evaluation remain required.',
            notes='Single-marker staining adaptation of a published method. The four-GPU readiness gate is separate from full training and supplies no benchmark scores.')
        require(run['evaluations']==[]and not run.get('curves')and not run.get('gallery'),'No technical metrics, curves or images may be promoted by this status-only importer')
        for source in binding:
            if source not in run['sources']:run['sources'].append(source)
        out.append(run)
    return out


def admit_policy(policy,tasks):
    require(len(tasks)==14 and set(t['index']for t in tasks.values())==set(INDICES),'Only actual first14 recipes may be registered')
    result=copy.deepcopy(policy)
    require(all(t['model']in policy['models']and rid not in policy['excluded_runs']for rid,t in tasks.items()),'Existing published methods and individually reviewed recipes required')
    result['eligible_run_ids']+=sorted(set(tasks)-set(result['eligible_run_ids']))
    result['status_only_run_ids']=sorted(set(result.get('status_only_run_ids',[]))|set(tasks))
    result['breast_marker_expansion_status_run_ids']=sorted(tasks)
    result['breast_marker_expansion_status_source_sha256']=SOURCE
    return result


def campaign_summary(snapshot,contract,runs):
    by_id={r['id']:r for r in runs};rows=[];excluded=[]
    for task in contract['campaign']['tasks']:
        item=dict(id=task['id'],model=task['model'],dataset=task['dataset'],marker=task['marker'],run_id=None,job=None,step=None)
        if task['excluded_by_user']:
            item.update(status='user_excluded',reason='New Palette and I²SB targets deferred by user; existing runs continue.');excluded.append(item);continue
        run=by_id.get(task['public_run_id'])
        if run:
            status='failed'if run['execution_failed']else'queued'if run['scheduler_status']=='PENDING'else'training'if run['execution_active']else'awaiting_review'
            item.update(status=status,run_id=run['id'],job=run['training_job'],step=run['last_step'],reason=run['state'])
        elif task['preparation_state']=='QUALITY_REVIEW_HOLD':item.update(status='quality_hold',reason='MCS-Stain output quality must be reviewed before this expansion.')
        else:item.update(status='prepared',reason='Recipe prepared; native readiness checks and storage admission are still required before release.')
        rows.append(item)
    require(len(rows)==120 and len(excluded)==16,'Selected target counts must exclude user-deferred jobs')
    counts={state:sum(r['status']==state for r in rows)for state in ['queued','training','failed','awaiting_review','prepared','quality_hold']}
    return dict(schema='breast-marker-expansion-status-v1',snapshot=snapshot['captured_utc'],selected_targets=120,released_training_targets=14,prepared_targets=98,quality_held_targets=8,user_excluded_targets=16,
        full_evaluated_targets=0,counts=counts,rows=rows,excluded=excluded,requested_new_training_gpus=56,allocated_new_training_gpus=4*sum(r['scheduler_status']=='RUNNING'and not r['execution_failed']for r in runs),
        previous_campaign=dict(targets=61,qualified=52,unfinished=9,scope='Separate existing native breast campaign'),original_MIST_PR_separate_from_previous61=True,
        source_sha256=SOURCE,production_campaign_sha256=CAMPAIGN,download='data/breast-marker-expansion.json',note='Selected marker-specific targets. Queued and training entries have no benchmark scores; all four-GPU technical gates passed before release.')
