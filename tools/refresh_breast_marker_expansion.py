"""Scoped first14 progress export; existing scientific payloads are immutable."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re

from breast_marker_status import admit_policy,campaign_summary,import_runs,load_contract,verify_contract,PINS,PREFIX,SOURCE,ARRAY,ROOT


def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def previous_campaign_summary(data,policy):
    """Count the separate, exact61 native objectives from qualified records."""
    scopes=[('native_breast_status_review',5),('breast_architecture_status_review',24),
        ('legacy_breast_continuation_status_review',3),('recent_native_breast_status_review',5),
        ('reference_native_breast_status_review',14),('pixrestore_selected_position_recovery_review',10)]
    owners=[]
    for key,count in scopes:
        ids=policy[key]['status_only_run_ids']
        if key=='recent_native_breast_status_review':ids=[rid for rid in ids if rid.startswith('recent_native_continuation__m2plgan_')]
        if len(ids)!=count or len(set(ids))!=count:raise ValueError('Exact previous61 native campaign scope required')
        owners+=ids
    if len(owners)!=61 or len(set(owners))!=61:raise ValueError('Previous native objectives must be61 distinct owners')
    by_id={r['id']:r for r in data['runs']}
    admitted=set(policy.get('native_breast_qualified_run_ids',[]))|set(policy.get('completed_breast_qualified_run_ids',[]))
    qualified=[]
    for rid in owners:
        run=by_id[rid]
        verified=all(run.get(k)is True for k in ['native_adequacy_verified','training_complete','evaluation_complete'])and any(e.get('rankable')is True for e in run['evaluations'])
        if verified!=(rid in admitted):raise ValueError('Previous native qualification flags and reviewed policy differ')
        if verified:qualified.append(rid)
    return dict(targets=61,qualified=len(qualified),unfinished=61-len(qualified),scope='Separate existing native breast campaign')


def partition_capacity(capture,previous):
    """Derive capacity from actual node TRES; unavailable nodes are never free."""
    if not(capture.get('read_only')is True and capture.get('no_checkpoint_reads')is True and capture.get('no_HPC_mutations')is True):raise ValueError('Actual read-only capacity capture required')
    commands=capture['commands'];partition=[r for r in commands if r['command']==['scontrol','show','partition','zen4_h200']]
    nodes=[r for r in commands if r['command'][:3]==['scontrol','show','node']]
    if len(partition)!=1 or len(nodes)!=1 or partition[0]['returncode']or nodes[0]['returncode']:raise ValueError('Successful exact partition/node queries required')
    fields=lambda text:dict(re.findall(r'(?:^|\s)([A-Za-z0-9_/:.]+)=([^\s]+)',text))
    tres=lambda value:dict(item.split('=',1)for item in value.split(',')if'='in item)
    physical=allocated=schedulable=largest=draining=0;rows=[]
    for line in nodes[0]['stdout'].splitlines():
        value=fields(line);configured=int(tres(value['CfgTRES'])['gres/gpu']);state=value['State']
        unavailable=any(flag in state.split('+')for flag in ['DOWN','DRAIN','FAIL','FAILING','INVALID_REG','RESERVED'])
        if 'AllocTRES'not in value and not(unavailable and value.get('CPUAlloc')=='0'and value.get('AllocMem')=='0'):raise ValueError('Missing actual allocated TRES for an available or allocated node')
        used=int(tres(value.get('AllocTRES','')).get('gres/gpu',0))
        if not 0<=used<=configured:raise ValueError('Node allocation exceeds actual configured GPUs')
        free=0 if unavailable else configured-used
        physical+=configured;allocated+=used;schedulable+=used+free;largest=max(largest,free)
        if'DRAIN'in state.split('+'):draining+=used
        rows.append(dict(name=value['NodeName'],state=state,configured_gpus=configured,allocated_gpus=used,free_schedulable_gpus=free))
    configured_partition=int(tres(fields(partition[0]['stdout'])['TRES'])['gres/gpu'])
    if not rows or len({r['name']for r in rows})!=len(rows)or physical!=configured_partition:raise ValueError('Complete distinct node inventory must match partition TRES')
    result=copy.deepcopy(previous);result.update(physical_gpus=physical,allocated_gpus=allocated,schedulable_gpus=schedulable,free_schedulable_gpus=schedulable-allocated,
        largest_free_gpus_per_node=largest,allocated_on_draining_nodes=draining,nodes=rows,capacity_observed_utc=capture['captured_utc'])
    return result


def merge_gpu_activity(previous,snapshot,runs):
    """Refresh scheduler presence while preserving prior model/phase evidence."""
    from breast_marker_status import queue_rows
    result=copy.deepcopy(previous);queue=queue_rows(snapshot);new_jobs={r['training_job']:r for r in runs}
    jobs=[j for j in result['jobs']if j['job']not in new_jobs]
    for job in jobs:
        if job['job']in queue:
            observed=queue[job['job']];job.update(status=observed['status'],scheduler_observed_utc=snapshot['captured_utc'],current_queue_confirmed=True)
            job['useful_running']=observed['status']=='RUNNING'and job.get('kind')!='held-out evaluation'
            job['running_gpus']=job['gpus']if job['useful_running']else 0
        elif job.get('status')=='RUNNING':
            job.update(previous_scheduler_status='RUNNING',status='NOT_IN_CURRENT_QUEUE',current_queue_confirmed=False,useful_running=False,running_gpus=0,
                       reason='No longer listed in the latest queue; final outcome requires separate accounting.',scheduler_observed_utc=snapshot['captured_utc'])
    for job,run in new_jobs.items():
        useful=run['scheduler_status']=='RUNNING'and not run['execution_failed']
        jobs.append(dict(job=job,run_id=run['id'],model=run['model'],dataset=run['datasets'][0],marker=run['marker'],status='FAILED'if run['execution_failed']else run['scheduler_status'],actual_scheduler_status=run['scheduler_status'],gpus=4,
            step=run['last_step'],new_optimizer_updates=run['last_step'],kind='training',execution_phase=run['execution_phase'],
            current_queue_confirmed=job in queue,useful_running=useful,running_gpus=4 if useful else 0,
            reason=run['state'],status_as_of=snapshot['captured_utc'],scheduler_observed_utc=snapshot['captured_utc'],source_sha256=SOURCE))
    running=[j for j in jobs if j['status']=='RUNNING'and j.get('kind')!='held-out evaluation'];evaluating=[j for j in jobs if j['status']=='RUNNING'and j.get('kind')=='held-out evaluation']
    result.update(jobs=jobs,snapshot=snapshot['captured_utc'],partition_snapshot=previous.get('partition_snapshot',previous['snapshot']),
        own_training_gpus=sum(j['gpus']for j in running),own_running_training_jobs=len(running),own_evaluation_gpus=sum(j['gpus']for j in evaluating),own_running_evaluation_jobs=len(evaluating))
    return result


def merge_pending_reasons(activity,capacity):
    """Use the separately dated full queue for actual pending reasons only."""
    command=['squeue','-r','-h','-u','vsc20775','-o','%i|%j|%T|%M|%R|%b|%N|%a|%P']
    matches=[row for row in capacity['commands']if row['command']==command]
    if not matches:return activity,{}
    if len(matches)!=1 or matches[0]['returncode']!=0:raise ValueError('Successful unique actual pending-reason queue required')
    observed={}
    for line in matches[0]['stdout'].splitlines():
        fields=line.split('|')
        if len(fields)!=9 or fields[0]in observed:raise ValueError('Exact distinct nine-field pending-reason queue required')
        observed[fields[0]]=fields
    result=copy.deepcopy(activity);reasons={}
    for job in result['jobs']:
        # A previous reason must never survive a newer observation silently.
        job.pop('scheduler_pending_reason',None);job.pop('pending_reason_observed_utc',None)
        row=observed.get(job['job'])
        if row and row[2]=='PENDING'and job['status']=='PENDING':
            if row[5]!='gres/gpu:'+str(job['gpus']):raise ValueError('Pending reason does not match the recorded GPU allocation')
            job['scheduler_pending_reason']=row[4].strip('()');job['pending_reason_observed_utc']=capacity['captured_utc'];reasons[job['job']]=job['scheduler_pending_reason']
    result['pending_reasons_observed_utc']=capacity['captured_utc']
    result['account_gpu_minute_limited_jobs']=sum(reason=='AssocGrpGRESMinutes'for reason in reasons.values())
    return result,reasons


def refresh(site,workspace,snapshot_path,capacity_path,qualified_finals_review=None):
    from refresh_live_results import clean
    from publication_policy import apply_policy
    from followup_results import verify_gpu_snapshot
    site=Path(site);workspace=Path(workspace);snapshot_path=Path(snapshot_path);dist=site/'dist';contract=load_contract(workspace);tasks=verify_contract(contract);snapshot=read(snapshot_path)
    before=read(dist/'data/index.json');data=copy.deepcopy(before);policy=read(site/'tools/published-models.json');old_policy=copy.deepcopy(policy)
    known={r['id']:read(dist/'data/runs'/f'{r["id"]}.json')for r in before['runs']if r['id']in tasks}
    import breast_completed_curves as completed_curves
    completed_curves_enabled=completed_curves.INPUT.exists()
    if completed_curves_enabled:known=completed_curves.status_view(known,workspace)
    final_module=final_review=None;qualified_ids=set()
    if qualified_finals_review is not None:
        from breast_marker_finals import load_reviewed
        final_module,final_review,qualified=load_reviewed(workspace,qualified_finals_review)
        qualified_ids=set(qualified)
        known=final_module.status_view(known,final_review,workspace)
    # This reviewed public input ships with the collector. No additional CLI
    # switch or private checkpoint/source cache is needed on later refreshes.
    import breast_marker_dcl_final as dcl_final
    dcl_enabled=dcl_final.INPUT.exists()
    if dcl_enabled:
        if qualified_ids&dcl_final.RUN_IDS:raise ValueError('Independent final scopes must be disjoint')
        known=dcl_final.status_view(known,workspace)
        qualified_ids|=dcl_final.RUN_IDS
    configs={}
    for rid,task in tasks.items():
        path=workspace/(PREFIX+'preparation/prepared/configs/'+Path(task['config']).name)
        if sha(path)!=task['config_sha256']:raise ValueError('Exact full-training recipe configuration required')
        configs[rid]=clean(path.read_text())
    bindings=[dict(file=str(snapshot_path.resolve().relative_to(workspace.resolve())),sha256=sha(snapshot_path),label='Actual full-training metadata only; no scores or technical-step promotion')]
    bindings += [dict(file=PREFIX+path,sha256=digest,label='Source-bound '+key+' for actual native production')for key,(path,digest)in PINS.items()]
    runs=import_runs(snapshot,contract,known,configs,bindings)
    if final_module is not None:
        runs=[final_module.import_run(run,final_review,workspace)if run['id']in qualified else run for run in runs]
        binding=dict(file=str(Path(qualified_finals_review).resolve().relative_to(workspace.resolve())),sha256=sha(qualified_finals_review),label='Independent exact six-marker native adequacy and full selected validation/test qualification')
        bindings.append(binding)
        for run in runs:
            if run['id']in qualified:run['full_report_observed_but_not_qualified']=False
            if run['id']in qualified and binding not in run['sources']:run['sources'].append(binding)
    if dcl_enabled:
        runs=[dcl_final.integrate_run(run,workspace)for run in runs]
        bindings.append(dict(file='tools/immutable_publication_inputs/dcl_mist_er_final.json',sha256=dcl_final.INPUT_SHA,label='Independent exact DCL MIST/ER native adequacy, actual PC checkpoint inspection and full selected validation/test qualification'))
    if completed_curves_enabled:
        runs=[completed_curves.integrate_run(run,workspace)for run in runs]
        completed_curves.write_downloads(site)
    by_id={r['id']:r for r in runs}
    summaries=[r for r in data['runs']if r['id']not in by_id]
    for run in runs:
        summaries.append({k:v for k,v in run.items()if k not in {'curves','gallery','distributions','configuration'}}|dict(has_curves=bool(run.get('curves')),image_count=len(run.get('gallery',[])),distribution_splits=sorted(run.get('distributions',{}))))
    data['runs']=summaries;data['snapshot']=max(data['snapshot'],snapshot['captured_utc'])
    data['breast_marker_expansion']=campaign_summary(snapshot,contract,runs)
    data['breast_marker_expansion']['previous_campaign']=previous_campaign_summary(data,policy)
    from breast_marker_finals import final_campaign_summary
    data['breast_marker_expansion']=final_campaign_summary(data['breast_marker_expansion'],runs,qualified_ids)
    data['breast_marker_expansion']['sources']=bindings
    data['gpu_activity']=merge_gpu_activity(data['gpu_activity'],snapshot,runs)
    capacity=read(capacity_path);data['gpu_activity']['partition']=partition_capacity(capacity,data['gpu_activity']['partition'])
    data['gpu_activity'],pending_reasons=merge_pending_reasons(data['gpu_activity'],capacity)
    for row in data['breast_marker_expansion']['rows']:
        if row.get('job')in pending_reasons:row['scheduler_pending_reason']=pending_reasons[row['job']]
    data['gpu_activity']['partition_snapshot']=capacity['captured_utc'];data['snapshot']=max(data['snapshot'],capacity['captured_utc'])
    capacity_binding=dict(file=str(Path(capacity_path).resolve().relative_to(workspace.resolve())),sha256=sha(capacity_path),label='Actual shared H200 partition and node capacity; unavailable nodes excluded from free GPUs')
    if capacity_binding not in data['gpu_activity'].setdefault('sources',[]):data['gpu_activity']['sources'].append(capacity_binding)
    verify_gpu_snapshot(data['gpu_activity'])
    policy=admit_policy(policy,tasks)
    if final_module is not None:policy=final_module.admit_policy(policy,final_review,workspace)
    if dcl_enabled:policy=dcl_final.admit_policy(policy,workspace)
    if policy['excluded_runs']!=old_policy['excluded_runs']:raise ValueError('Unrelated publication exclusions changed')
    for old in before['runs']:
        if old['id']in by_id:continue
        if next(r for r in data['runs']if r['id']==old['id'])!=old:raise ValueError('Scoped status export changed an existing run summary')
    if data['breast_campaign']!=before['breast_campaign']:raise ValueError('The existing breast campaign is a separate scope')
    for rid,run in by_id.items():write(dist/'data/runs'/f'{rid}.json',run)
    (site/'tools/published-models.json').write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n')
    write(dist/'data/index.json',data)
    write(dist/'data/breast-marker-expansion.json',data['breast_marker_expansion']);write(dist/'data/gpu-activity.json',data['gpu_activity'])
    if final_module is not None or dcl_enabled:
        from refresh_live_results import write_csv
        keys=sorted(data['metrics'])
        write_csv(dist/'downloads/results.csv',['run_id','model','dataset','marker','split','protocol','tiles','rankable','training_hours']+keys,
            ([r['id'],r['name'],e['dataset'],e['marker'],e['split'],e['protocol'],e['n'],e['rankable'],r.get('training_hours')]+[e['metrics'].get(k)for k in keys]for r in data['runs']for e in r['evaluations']))
    apply_policy(dist,policy)
    published=read(dist/'data/index.json');old_evaluations={(r['id'],e['id']):e for r in before['runs']for e in r['evaluations']}
    from breast_marker_finals import verify_scientific_preservation
    new_scores=verify_scientific_preservation(before['runs'],published['runs'],[r for r in runs if r['id']in qualified_ids])
    return dict(passed=True,snapshot=snapshot['captured_utc'],new_status_run_ids=sorted(by_id),new_scientific_evaluations=new_scores,all_prior_evaluations_preserved=len(old_evaluations),
        queued=sum(r['scheduler_status']=='PENDING'for r in runs),running=sum(r['scheduler_status']=='RUNNING'for r in runs),requested_new_training_gpus=data['breast_marker_expansion']['unfinished_requested_training_gpus'],
        allocated_new_training_gpus=data['breast_marker_expansion']['allocated_new_training_gpus'],all_training_gpus=data['gpu_activity']['own_training_gpus'],
        selected_targets=120,prepared_targets=98,quality_held_targets=8,user_excluded_targets=16,previous_campaign_unchanged=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--workspace',type=Path,required=True);parser.add_argument('--snapshot',type=Path,required=True);parser.add_argument('--capacity-snapshot',type=Path,required=True);parser.add_argument('--qualified-finals-review',type=Path);args=parser.parse_args()
    print(json.dumps(refresh(Path(__file__).resolve().parents[1],args.workspace,args.snapshot,args.capacity_snapshot,args.qualified_finals_review),indent=2))
