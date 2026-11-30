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


def ranked(data):return {(r['id'],e['id']):copy.deepcopy(e)for r in data['runs']for e in r['evaluations']if e.get('rankable')}


def verify_preserved(before,after):
    current=ranked(after)
    for key,value in before.items():require(current.get(key)==value,'Changed or removed a published scientific payload: '+str(key))
    return len(before)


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


def refresh(site,workspace,snapshot_path,raw_manifest=None,publication_review=None,native_campaign=None,native_review=None,native_submission=None):
    snapshot=read(snapshot_path);require(snapshot.get('read_only')is True and snapshot.get('no_models_or_checkpoint_payloads_loaded')is True,'Read-only actual collector required')
    queue=queue_rows(snapshot);out=site/'dist';published=json.loads(subprocess.check_output(['git','-C',str(site),'show','HEAD:dist/data/index.json']))
    data=read(out/'data/index.json');before=ranked(published);updates={};sources=[];new_scores=0;curve_updates={}
    def source(path,label):
        path=Path(path);row=dict(file=str(path.resolve().relative_to(workspace.resolve())),sha256=sha(path),label=label)
        sources.append(row);return row
    observation=source(snapshot_path,'Source-bound current breast execution observations; final JSON projection is not scored evidence')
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
                run['curve_snapshot_utc']=record['captured_utc'];run['sources'].append(source(raw['history.jsonl'],'Exact complete native scalar history'))
        updates[rid]=run
    if publication_review:
        from reviewed_breast_cohort import integrate
        policy=read(site/'tools/published-models.json')
        known={r['id']:r for r in data['runs']}
        for rid,row in list(known.items()):
            if row['model']in {'m2plgan','pixrestore','sheafstain'}:known[rid]=read(out/'data/runs'/f'{rid}.json')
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
        for run in integrate(data,known,snapshot,queue,native_campaign,native_review,native_submission,read(site/'tools/published-models.json')):
            for item in [observation,*bindings]:
                if item not in run['sources']:run['sources'].append(item)
            updates[run['id']]=run
    require(updates,'No reviewed breast records found in collector')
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
    # Only actual observed mapped jobs change; shared partition/node capacity
    # retains its own timestamp and scope.
    for job in data.get('gpu_activity',{}).get('jobs',[]):
        if job.get('run_id')in updates:
            run=updates[job['run_id']];job.update(status=run['scheduler_status'],step=run.get('last_step'),reason=run.get('scheduler_reason'),status_as_of=run['status_as_of'])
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
    parser=argparse.ArgumentParser();parser.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[2]);parser.add_argument('--snapshot',type=Path,required=True);parser.add_argument('--raw-evidence',type=Path);parser.add_argument('--publication-review',type=Path);parser.add_argument('--native-campaign',type=Path);parser.add_argument('--native-review',type=Path);parser.add_argument('--native-submission',type=Path);parser.add_argument('--request-raw',action='store_true');args=parser.parse_args()
    if args.request_raw:print(json.dumps(raw_request(args.workspace,read(args.snapshot)),indent=2));return
    print(json.dumps(refresh(Path(__file__).resolve().parents[1],args.workspace,args.snapshot,args.raw_evidence,args.publication_review,args.native_campaign,args.native_review,args.native_submission),indent=2))


if __name__=='__main__':main()
