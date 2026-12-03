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


def refresh(site,workspace,snapshot_path,capacity_path):
    from refresh_live_results import clean
    from publication_policy import apply_policy
    from followup_results import verify_gpu_snapshot
    site=Path(site);workspace=Path(workspace);snapshot_path=Path(snapshot_path);dist=site/'dist';contract=load_contract(workspace);tasks=verify_contract(contract);snapshot=read(snapshot_path)
    before=read(dist/'data/index.json');data=copy.deepcopy(before);policy=read(site/'tools/published-models.json');old_policy=copy.deepcopy(policy)
    known={r['id']:read(dist/'data/runs'/f'{r["id"]}.json')for r in before['runs']if r['id']in tasks}
    configs={}
    for rid,task in tasks.items():
        path=workspace/(PREFIX+'preparation/prepared/configs/'+Path(task['config']).name)
        if sha(path)!=task['config_sha256']:raise ValueError('Exact full-training recipe configuration required')
        configs[rid]=clean(path.read_text())
    bindings=[dict(file=str(snapshot_path.resolve().relative_to(workspace.resolve())),sha256=sha(snapshot_path),label='Actual full-training metadata only; no scores or technical-step promotion')]
    bindings += [dict(file=PREFIX+path,sha256=digest,label='Source-bound '+key+' for actual native production')for key,(path,digest)in PINS.items()]
    runs=import_runs(snapshot,contract,known,configs,bindings);by_id={r['id']:r for r in runs}
    summaries=[r for r in data['runs']if r['id']not in by_id]
    for run in runs:
        summaries.append({k:v for k,v in run.items()if k not in {'curves','gallery','distributions','configuration'}}|dict(has_curves=False,image_count=0,distribution_splits=[]))
    data['runs']=summaries;data['snapshot']=max(data['snapshot'],snapshot['captured_utc'])
    data['breast_marker_expansion']=campaign_summary(snapshot,contract,runs)
    data['breast_marker_expansion']['sources']=bindings
    data['gpu_activity']=merge_gpu_activity(data['gpu_activity'],snapshot,runs)
    capacity=read(capacity_path);data['gpu_activity']['partition']=partition_capacity(capacity,data['gpu_activity']['partition'])
    data['gpu_activity']['partition_snapshot']=capacity['captured_utc'];data['snapshot']=max(data['snapshot'],capacity['captured_utc'])
    capacity_binding=dict(file=str(Path(capacity_path).resolve().relative_to(workspace.resolve())),sha256=sha(capacity_path),label='Actual shared H200 partition and node capacity; unavailable nodes excluded from free GPUs')
    if capacity_binding not in data['gpu_activity'].setdefault('sources',[]):data['gpu_activity']['sources'].append(capacity_binding)
    verify_gpu_snapshot(data['gpu_activity'])
    policy=admit_policy(policy,tasks)
    if policy['excluded_runs']!=old_policy['excluded_runs']:raise ValueError('Unrelated publication exclusions changed')
    for old in before['runs']:
        if old['id']in by_id:continue
        if next(r for r in data['runs']if r['id']==old['id'])!=old:raise ValueError('Scoped status export changed an existing run summary')
    if data['breast_campaign']!=before['breast_campaign']:raise ValueError('The existing breast campaign is a separate scope')
    for rid,run in by_id.items():write(dist/'data/runs'/f'{rid}.json',run)
    (site/'tools/published-models.json').write_text(json.dumps(policy,indent=2,ensure_ascii=False)+'\n')
    write(dist/'data/index.json',data)
    write(dist/'data/breast-marker-expansion.json',data['breast_marker_expansion']);write(dist/'data/gpu-activity.json',data['gpu_activity'])
    apply_policy(dist,policy)
    published=read(dist/'data/index.json');old_evaluations={(r['id'],e['id']):e for r in before['runs']for e in r['evaluations']};after_evaluations={(r['id'],e['id']):e for r in published['runs']for e in r['evaluations']}
    if old_evaluations!=after_evaluations:raise ValueError('Execution-only export changed scientific evaluations')
    return dict(passed=True,snapshot=snapshot['captured_utc'],new_status_run_ids=sorted(by_id),new_scientific_evaluations=0,all_prior_evaluations_preserved=len(old_evaluations),
        queued=sum(r['scheduler_status']=='PENDING'for r in runs),running=sum(r['scheduler_status']=='RUNNING'for r in runs),requested_new_training_gpus=56,
        allocated_new_training_gpus=data['breast_marker_expansion']['allocated_new_training_gpus'],all_training_gpus=data['gpu_activity']['own_training_gpus'],
        selected_targets=120,prepared_targets=98,quality_held_targets=8,user_excluded_targets=16,previous_campaign_unchanged=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--workspace',type=Path,required=True);parser.add_argument('--snapshot',type=Path,required=True);parser.add_argument('--capacity-snapshot',type=Path,required=True);args=parser.parse_args()
    print(json.dumps(refresh(Path(__file__).resolve().parents[1],args.workspace,args.snapshot,args.capacity_snapshot),indent=2))
