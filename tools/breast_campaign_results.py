"""Scoped source-bound breast execution updates; projected metadata never scores."""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import re

from execution_state import ACTIVE, TERMINAL, scheduler_code
from her2_campaigns import digest, verify_final_report, verify_resume_gate, review_new_campaign_protocol

DATASETS = {'BCI':'BCI','HER2Match':'her2match','MIST':'MIST','IHC4BC':'IHC4BC'}
LEGACY = {
 'legacy_hat_BCI': ('bci_published__hat_HER2_20261125','artifacts/runnable_audit_20261125/prepared_bci/campaign.json','hat_BCI_HER2'),
 'legacy_i2sb_HER2Match': ('her2match_complete__i2sb_20261123','artifacts/her2match_complete_20261123/frozen_architectures_v1/campaign.json','i2sb_HER2Match_HER2'),
 'legacy_palette_HER2Match': ('her2match_complete__palette_20261123','artifacts/her2match_complete_20261123/frozen_v1/campaign.json','palette_HER2Match_HER2'),
}
HEX=re.compile(r'[0-9a-f]{64}')


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):return json.loads(Path(path).read_text())

def queue_rows(snapshot):
    require(snapshot['queue']['returncode']==0,'Successful actual queue snapshot required')
    rows={}
    for line in snapshot['queue']['stdout'].splitlines():
        row=line.split('|');require(len(row)>=7,'Malformed actual scheduler row')
        require(row[0]not in rows,'Duplicate actual scheduler identity')
        gpu_counts=[int(parts[-1])for item in row[5].split(',')if (parts:=item.split(':'))[0]in {'gres/gpu','gpu'}and parts[-1].isdigit()]
        require(len(gpu_counts)<=1,'Ambiguous actual GPU resource count')
        rows[row[0]]=dict(state=scheduler_code(row[2]),reason=row[4],name=row[1],
            gpus=gpu_counts[0]if gpu_counts else None,nodes=row[6])
    return rows


def metadata(target,name):return target.get('metadata',{}).get(name,{})

def apply_status(run,target,snapshot,queue,recipe_check=digest):
    """Only statuses and counters; a projected final report is never imported."""
    import yaml
    cfg_row=metadata(target,'config.yml');source=metadata(target,'training_source.json').get('data',{})
    if cfg_row.get('exists'):
        require(HEX.fullmatch(cfg_row.get('sha256','')) and hashlib.sha256(cfg_row['text'].encode()).hexdigest()==cfg_row['sha256'],'Actual configuration SHA differs')
        cfg=yaml.safe_load(cfg_row['text'])
        require(cfg['model']['name']=={'hat':'hat_l','i2imamba':'i2i_mamba'}.get(target['model'],target['model']) and recipe_check(cfg)==run['scientific_config_sha256'],'Current recipe differs from the reviewed public run')
    if source:
        require(source.get('source_sha256')==run['source_sha256'] and source.get('scientific_config_sha256')==run['scientific_config_sha256']
            and source.get('model')==target['model'] and source.get('world_size')==4,'Current native source/recipe/world/model binding differs')
    saved=metadata(target,'status.json').get('data',{});launch=metadata(target,'launch_state.json').get('data',{})
    phase=launch.get('phase');q=queue.get(target['job_id'],{});code=q.get('state')
    # JobIDRaw is a flat ID for these legacy array tasks. Bind it through the
    # actual training-source/launch record rather than guessing the array ID.
    account={}
    require(snapshot['accounting']['returncode']==0,'Successful accounting snapshot required')
    flat=str(source.get('job_id')or launch.get('job_id')or '')
    for line in snapshot['accounting']['stdout'].splitlines():
        row=line.split('|')
        if row[0]in {flat,target['job_id']} and len(row)>=3:account=dict(state=scheduler_code(row[1]),exit_code=row[2])
    code=code or account.get('state','NOT_CAPTURED')
    failed=phase in {'failed','evaluation_failed'} or code in TERMINAL-{'COMPLETED'}
    active=bool(q and q['state']in ACTIVE and not failed)
    complete=saved.get('complete')is True
    if failed:state='Failed / needs attention'
    elif active:state=('Checkpointed / queued'if saved else 'Queued')if code=='PENDING'else 'Training'if phase=='production_training'else 'Native check / evaluation running'
    elif complete:state='Evaluated'if run.get('evaluation_complete')else 'Training complete / result verification pending'
    elif code=='COMPLETING':state='Scheduler cleanup; no new training observed'
    else:state='Paused / no current allocation'if saved else 'Submitted / not in current queue'
    run.update(state=state,scheduler_status=code,scheduler_reason=q.get('reason'),execution_active=active,
        execution_phase=phase,status_as_of=snapshot['captured_utc'],training_job=target['job_id'],
        training_complete=complete,result_verification_pending=bool(complete and not run.get('evaluation_complete')),
        live_status=copy.deepcopy(saved),status_evidence_projection_only=True)
    step=saved.get('step',saved.get('global_step'))
    if type(step)is int and step>=0:run['last_step']=step
    if 'max_steps'in saved:run['max_steps']=saved['max_steps']
    if saved.get('early_stop')is True:run['stop_reason']='Recorded native validation patience'
    return run


def bound_file(binding,workspace):
    path=Path(binding['local_path']);path=path if path.is_absolute()else workspace/path
    require(not path.is_symlink() and sha(path)==binding['sha256'],'Raw staged evidence SHA differs: '+str(path))
    return path


def validate_raw_record(run,record,workspace):
    """Bind raw scalar/report files to the same actual immutable native lineage."""
    import yaml
    plan_path=workspace/record['campaign'];plan=read(plan_path)
    require(sha(plan_path)==record['campaign_sha256'],'Frozen native campaign changed')
    task=next(t for t in plan['tasks']if t['public_run_id']==run['id'])
    require(task['source_sha256']==run['source_sha256'],'Raw final belongs to a different native lineage')
    paths={name:bound_file(row,workspace)for name,row in record['files'].items()}
    required={'config.yml','status.json','training_source.json'}
    require(required<=set(paths),'Full raw checkpoint-selection/gate evidence is required, not a projected collector report')
    cfg=yaml.safe_load(paths['config.yml'].read_text());saved=read(paths['status.json']);origin=read(paths['training_source.json'])
    require(digest(cfg)==task['scientific_config_sha256']==run['scientific_config_sha256'],'Unchanged native training recipe required')
    require(origin.get('source_sha256')==task['source_sha256'] and origin.get('scientific_config_sha256')==task['scientific_config_sha256'] and origin.get('world_size')==4,'Raw native training source differs')
    check=read(bound_file(record['source_check'],workspace))
    require(check.get('passed')is True and check.get('actual_sha256')==task['source_sha256'] and check.get('code_dir')==task['code_dir'],'Actual immutable native-source verification required')
    return task,cfg,paths


def native_adequacy(config,status,history):
    """Independent full reference plus a fresh native patience window."""
    horizon=config['train'].get('max_steps');early=config.get('validation',{}).get('early_stopping',{})
    require(type(horizon)is int and horizon>0,'Actual native update reference required')
    patience=early.get('patience');require(type(patience)is int and patience>0,'Original native stopping patience required')
    last=0;best=math.inf;bad=0;checks=0
    expected={'BCI':585,'HER2Match':3582}[config['data']['datasets'][0]]
    require(config['data'].get('max_val_samples')is None,'Partial validation cannot qualify native adequacy')
    for row in history:
        validation=row.get('validation')
        if not validation:continue
        pos=row.get('global_step',row.get('step'))
        require(type(pos)is int and pos>last and validation.get('samples',expected)==expected,'Full ordered native validation required')
        score=validation.get(config.get('validation',{}).get('selection_metric','lpips'))
        require(type(score)in (int,float)and math.isfinite(score),'Finite native stopping measurements required')
        if score<best-float(early.get('min_delta',0)):best=score;bad=0
        elif pos>horizon:bad+=1
        else:bad=0
        last=pos;checks+=1
    terminal=status.get('step',status.get('global_step',0))
    adequate=type(terminal)is int and terminal>=horizon and last==terminal and bad>=patience
    return dict(adequate=adequate,native_reference_updates=horizon,terminal_updates=terminal,
        full_validation_checks=checks,fresh_bad_checks_after_reference=bad,required_patience=patience,
        native_reference_reached=type(terminal)is int and terminal>=horizon,test_used_for_selection=False)


def add_qualified_final(run,record,workspace,site,source,published_evaluations):
    """Existing native validators; requires full raw files, gates and source check."""
    task,cfg,paths=validate_raw_record(run,record,workspace)
    require({'final_evaluation.json','smoke_receipt.json','resume_provenance.json'}<=set(paths),'Full raw final and native gate evidence required')
    require(read(paths['status.json']).get('complete')is True,'Completed native training required')
    report=read(paths['final_evaluation.json']);plan_path=workspace/record['campaign']
    verify_resume_gate(read(paths['smoke_receipt.json']),cfg,task,read(paths['resume_provenance.json']))
    verify_final_report(report,cfg,task)
    require(report.get('checkpoint')==task['run_dir']+'/best.pt','Final report must select this exact run checkpoint')
    history=[json.loads(line)for line in paths['history.jsonl'].read_text().splitlines()if line.strip()]if 'history.jsonl'in paths else []
    adequacy=native_adequacy(cfg,read(paths['status.json']),history);run['native_adequacy']=adequacy
    if not adequacy['adequate']:
        reason=(f"Stopped at {adequacy['terminal_updates']:,} before the native {adequacy['native_reference_updates']:,}-update reference"
            if not adequacy['native_reference_reached']else 'The full native reference plus fresh validation patience has not been independently established')
        run.update(native_adequacy_verified=False,result_verification_pending=True,new_scores_withheld_reason=reason,
            state='Stopped before native reference / continuation review'if not adequacy['native_reference_reached']else 'Native adequacy review pending',
            unranked_final_evidence=source(paths['final_evaluation.json'],'Full selected report retained; native training sufficiency not established'))
        return 0
    run['native_adequacy_verified']=True
    dataset=DATASETS[cfg['data']['datasets'][0]];evidence=source(paths['final_evaluation.json'],'Full source-bound selected-checkpoint breast evaluation')
    existing={e['id']:e for e in run['evaluations']};new=[]
    for split,row in report['full_splits'].items():
        per=row['per_dataset'][cfg['data']['datasets'][0]];from refresh_live_results import metrics
        values=metrics(per['metrics'])
        dab=per['dab'];values.update({k:v for k,v in {'dab_od_mae':dab['mean_absolute_error'],'dab_correlation':dab['correlation'],'dab_pred_mean':dab['mean_pred'],'dab_target_mean':dab['mean_target']}.items()if v is not None})
        protocol='FP32 · 0.46 µm/px · center256 · full HER2Match split'if dataset=='her2match'else f'Box SSIM · 256px · n={row["n"]:,}'
        # Same stable ID as the existing breast importer.
        from refresh_live_results import evaluation_id
        eid=evaluation_id(run['id'],dataset,split,protocol,row['n'])
        if eid in existing:
            require(existing[eid].get('checkpoint_sha256')==report['checkpoint_sha256'],'A different selected checkpoint needs a separate historical run, not an overwritten score')
            for key,value in existing[eid]['metrics'].items():require(key in values and abs(values[key]-value)<1e-9,'Previously published metric differs')
            continue
        coverage={k:row['n']for k in values};extra={}
        if dab['correlation']is None:coverage['dab_correlation']=0;extra['undefined_metrics']={'dab_correlation':'Undefined in the source DAB correlation accumulation; no numeric substitute is published.'}
        new.append(dict(id=eid,dataset=dataset,marker=run['marker'],split=split,n=row['n'],protocol=protocol,metrics=values,rankable=True,partial=False,
            coverage=coverage,group_macro=row.get('group_macro_bootstrap'),bootstrap_unit=row.get('bootstrap_unit'),manifest_sha256=row['manifest_sha256'],
            checkpoint_sha256=report['checkpoint_sha256'],metric_protocol=report.get('metric_protocol',report.get('protocol')),evidence={'file':evidence['file'],'sha256':evidence['sha256']},as_of=record['captured_utc'],dab_samples=dab['samples'],**extra))
    run['evaluations'].extend(new)
    review_new_campaign_protocol(run,task,plan_path,site,read(site/'dist/data/protocol-compatibility.json'),published_evaluations,source_code_dir=workspace/record['source_code_dir'])
    require(all(e.get('comparison_protocol_review_sha256')for e in new),'New scores require the original common metric/data protocol review')
    run.update(evaluation_complete=True,training_complete=True,result_verification_pending=False,checkpoint_sha256=report['checkpoint_sha256'],selection=report.get('selection'),position=report.get('position'))
    for key in ['training_hours','gpu_hours','evaluation_seconds','time_definition']:
        if report.get(key)is not None:run[key]=report[key]
    if not run.get('execution_active'):run['state']='Evaluated'
    return len(new)


def merge_raw_history(run,path,curve_csv=None):
    """Append exact recorded points; existing dense samples win on overlap."""
    import csv
    points={tag:{float(x):y for x,y in values}for tag,values in run.get('curves',{}).items()}
    if curve_csv and curve_csv.exists():
        for row in csv.DictReader(curve_csv.open()):points.setdefault(row['tag'],{})[float(row['step_or_epoch'])]=float(row['value'])
    for line in Path(path).read_text().splitlines():
        if not line.strip():continue
        row=json.loads(line);x=row.get('global_step',row.get('step',row.get('epoch')))
        require(type(x)in (int,float)and math.isfinite(x),'History must retain its actual numeric update axis')
        for group,prefix in [('train','train/'),('validation','val/')]:
            for key,value in row.get(group,{}).items():
                if type(value)in (int,float)and math.isfinite(value)and key!='samples':points.setdefault(prefix+key,{ }).setdefault(float(x),value)
    full={tag:[[x,values[x]]for x in sorted(values)]for tag,values in points.items()}
    run['curve_counts']={tag:len(values)for tag,values in full.items()}
    run['curves']={tag:(values if len(values)<=700 else [values[int(i*(len(values)-1)/699)]for i in range(700)])for tag,values in full.items()}
    return full
