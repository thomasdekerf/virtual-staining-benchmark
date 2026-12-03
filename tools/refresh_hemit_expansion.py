"""Refresh only HEMIT execution; retain every published evaluation verbatim."""
from datetime import datetime,timezone
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

from architecture_catalog import create_run
from hemit_expansion_results import integrate
from publication_policy import apply_policy
from refresh_live_results import write,write_csv
from hemit_expansion_final import integrate_final
from hemit_original_final import integrate_original_final


def refresh(site,workspace):
    out=site/'dist'
    published=json.loads(subprocess.check_output(['git','-C',str(site),'show','HEAD:dist/data/index.json']))
    data=json.loads((out/'data/index.json').read_text())
    original_ids={r['id'] for r in data['runs']}
    runs={r['id']:(json.loads((out/'data/runs'/f'{r["id"]}.json').read_text()) if 'hemit_dataset'in r['datasets'] else r)for r in data['runs']}
    sources=[]
    def source(path,label):
        p=Path(path);row=dict(file=str(p.relative_to(workspace)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),label=label)
        sources.append(row);return row
    def register(run):runs[run['id']]=run;return run
    names={r['id']:r['name']for r in data['models']}
    def fresh_run(rid,model,dataset,**kw):return create_run(rid,model,dataset,names,**kw)
    campaign=integrate(site,workspace,data,runs,register,fresh_run,source,write)
    if campaign is None:raise ValueError('Complete46-family audit and fresh staged HEMIT evidence required')
    qualified=integrate_final(workspace,runs,source)
    original=integrate_original_final(workspace,runs,source)
    qualified['run_updates'].update(original['run_updates'])
    qualified['evaluations'].extend(original['evaluations'])
    qualified['policy']['new_ranked_evaluations']+=original['policy'].get('new_ranked_evaluations',0)
    qualified['policy']['qualified_original_models']=len(original['run_updates'])
    for rid,updates in qualified['run_updates'].items():runs[rid].update(updates)
    for item in qualified['evaluations']:
        run=runs[item['run_id']];evaluation=item['evaluation']
        run['evaluations']=[e for e in run['evaluations']if e['id']!=evaluation['id']]+[evaluation]
    for row in campaign['rows']:
        run=runs.get(row.get('run_id'))
        if run and run.get('training_complete') and run.get('evaluation_complete'):
            row.update(status='evaluated',training_complete=True,evaluated=True,step=run.get('last_step'))
            if row.get('run_id') in qualified['run_updates']:
                run.update(scheduler_status='COMPLETED',scheduler_reason=None)
                for job in data.get('gpu_activity',{}).get('jobs',[]):
                    if job.get('run_id')==run['id']:job.update(status='COMPLETED',reason=None)
    campaign['counts']=dict(Counter(row['status']for row in campaign['rows']))
    campaign['completed_models']=campaign['counts'].get('evaluated',0)
    campaign['unfinished_models']=sum(row['status']!='evaluated'and bool(row['run_id'])for row in campaign['rows'])
    campaign['final_result_policy']=qualified['policy']
    data['hemit_campaign']=campaign
    from hemit_ugatit_recovery_status_v3 import integrate as integrate_ugatit_recovery
    recovery=integrate_ugatit_recovery(workspace,data,runs,register,fresh_run,source,
        policy=json.loads((site/'tools/published-models.json').read_text()))
    from hemit_ugatit_inference_recovery_status import integrate as integrate_inference_recovery
    recovery=integrate_inference_recovery(workspace,data,runs,register,fresh_run,source,
        policy=recovery['policy'])
    # Additional released lineages are integrated only from their reviewed
    # actual release and immutable execution evidence. No score authority.
    from hemit_added49_execution import integrate as integrate_native_two
    native_two=integrate_native_two(workspace,data,runs,register,fresh_run,source,
        policy=recovery['policy'])
    recovery.update(policy=native_two['policy'],campaign=native_two['campaign'])
    write(site/'tools/published-models.json',recovery['policy'])
    campaign=recovery['campaign'];write(out/'data/hemit-dataset.json',campaign)
    write(out/'data/gpu-activity.json',data.get('gpu_activity',{}))
    preserved=0
    for run in published['runs']:
        require=next((r for r in runs.values()if r['id']==run['id']),None)
        if require is None:raise ValueError('Removed a published run: '+run['id'])
        for e in run['evaluations']:
            if not e.get('rankable'):continue
            current=next((v for v in require['evaluations']if v['id']==e['id']),None)
            if current!=e:raise ValueError('Changed a published evaluation payload: '+run['id']+'/'+e['id'])
            preserved+=1
    rows=[]
    for rid,run in runs.items():
        if 'hemit_dataset'in run['datasets']:
            write(out/'data/runs'/f'{rid}.json',run)
            row={k:v for k,v in run.items()if k not in {'curves','gallery','distributions','configuration','live_status','research_validation_report'}}
            row.update(has_curves=bool(run.get('curves')),image_count=len(run.get('gallery',[])),distribution_splits=list(run.get('distributions',{})))
        else:row=run
        rows.append(row)
    data.update(runs=rows,snapshot=campaign['snapshot'])
    for model in data['models']:
        mine=[r for r in rows if r['model']==model['id']]
        model.update(runs=len(mine),evaluated_runs=sum(any(e.get('rankable')and e['split']=='test'for e in r['evaluations'])for r in mine),
                     datasets=sorted({e['dataset']for r in mine for e in r['evaluations']if e.get('rankable')}))
    data['audit']['refresh_observed_utc']=campaign['snapshot']
    write(out/'data/index.json',data)
    if qualified['policy'].get('new_ranked_evaluations',0):
        keys=sorted(data['metrics'])
        write_csv(out/'downloads/results.csv',['run_id','model','dataset','marker','split','protocol','tiles','rankable','training_hours']+keys,
            ([r['id'],r['name'],e['dataset'],e['marker'],e['split'],e['protocol'],e['n'],e['rankable'],r.get('training_hours')]+[e['metrics'].get(k)for k in keys]for r in rows for e in r['evaluations']))
    scope=apply_policy(out)
    if scope['run_records']!=len(rows):raise ValueError('New HEMIT submission lacks explicit publication-policy review')
    report=dict(schema='hemit-execution-refresh-v1',captured_utc=campaign['snapshot'],exported_utc=datetime.now(timezone.utc).isoformat(),
        all_previously_published_rankable_evaluation_payloads_preserved=preserved,new_scores=qualified['policy'].get('new_ranked_evaluations',0),
        additional_submitted_run_records=sorted(set(runs)-original_ids),catalog_methods_accounted=len(campaign['rows']),sources=sources)
    write(out/'data/hemit-expansion-reconciliation.json',report)
    print(json.dumps(dict(preserved_rankable_evaluations=preserved,catalog_methods=len(campaign['rows']),submitted_models=campaign['model_families'],counts=campaign['counts'])))


if __name__=='__main__':
    site=Path(__file__).resolve().parents[1]
    refresh(site,site.parent)
