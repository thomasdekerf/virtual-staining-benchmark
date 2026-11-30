"""Exact five-family BCI finals from raw, source-bound text evidence only.

Projected statuses never authorize scores. No Torch/model/checkpoint package is
imported. The immutable training checker is executed only as selected pure AST
functions; the evaluation-only RGB repair retains separate provenance.
"""
from __future__ import annotations
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import re

from breast_campaign_results import bound_file, require, read, sha, HEX
from native_breast_status import SOURCE, CAMPAIGN, MODELS, native_digest, reviewed_native

ROOT='artifacts/breast_gaps_20261130'
CONTROLLER='2834cb716026f1b067fe2a06ed8f54e35775f202aa82a820d20675bc18d2e2ff'
EVALUATOR='21e0c2c8a7acd382efffa9cd5b4341bb0a64c3308f03c3ad69ef377db5435bbe'
COUNTS=dict(train=3311,val=585,test=977)
CORE={'psnr','ssim','lpips','mae','delta_e76'}
METRICS_SHA='1d4f01fc42e767f9d5d09742426264a0fc76be7b2f4c1a820801cee45dc5e930'
DATA_SHA='3097ddf8f5ae83501e23462c7f4bf612e630b3224d71522861c81b8768568ac8'
LOSS_SHA='e2b1c94db6a91c4b313482a0f5c1b7d1b6f3702e7ad9a1eebffea588e9cf674b'
APPROVED_IMPORTS={'virtual_staining.hemit_specialist_gate','virtual_staining.breast_unistain_gate'}
REQUIRED={'config.yml','status.json','training_source.json','history.jsonl',
          'smoke_receipt.json','source_check.json','selected_checkpoint.json','preflight_capture.json',
          'repair_runtime_capture.json'}
FINAL_REQUIRED={'allocation_time.jsonl','final_evaluation.json','training_complete.json','heldout_val_cache.json','heldout_test_cache.json'}


def canonical(value):return (json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n').encode()
def finite(value):return type(value)in(int,float)and math.isfinite(value)
def _function(path,name):
    nodes=[n for n in ast.walk(ast.parse(Path(path).read_text()))if isinstance(n,ast.FunctionDef)and n.name==name]
    require(len(nodes)==1,'Unique reviewed function required: '+name);return nodes[0]
def _dump(node):return ast.dump(node,include_attributes=False)


def extract(path,namespace,names):
    found=set()
    for n in ast.parse(Path(path).read_text()).body:
        name=n.name if isinstance(n,ast.FunctionDef)else n.targets[0].id if isinstance(n,ast.Assign)and isinstance(n.targets[0],ast.Name)else None
        if name not in names:continue
        n=copy.deepcopy(n)
        for parent in ast.walk(n):
            if hasattr(parent,'body')and isinstance(parent.body,list):
                parent.body=[child for child in parent.body if not(isinstance(child,ast.ImportFrom)and child.module in APPROVED_IMPORTS)]
        require(not any(isinstance(x,(ast.Import,ast.ImportFrom))for x in ast.walk(n)),'Imports forbidden in metadata checker')
        exec(compile(ast.fix_missing_locations(ast.Module(body=[n],type_ignores=[])),str(path),'exec'),namespace);found.add(name)
    require(found==set(names),'Missing frozen metadata verifier')


def metric_equivalence(code,workspace):
    """Narrow RGB component equivalence; appended mIF factory is not selected."""
    code=Path(code);workspace=Path(workspace);canonical_code=workspace/'artifacts/her2match_complete_20261123/frozen_v1/code'
    native=code/'src/virtual_staining';original=canonical_code/'src/virtual_staining'
    require(sha(native/'metrics.py')==METRICS_SHA and sha(native/'breast_data.py')==DATA_SHA and sha(native/'losses.py')==LOSS_SHA,'Frozen RGB metric/data/SSIM bytes changed')
    require(sha(original/'metrics.py')=='3a455ba39d34b1170bdbfd32636793c8b3ec8d04c2b6b1216615f58959d8f584'
            and sha(original/'breast_data.py')==DATA_SHA and sha(original/'losses.py')==LOSS_SHA,'Canonical RGB metric reference changed')
    for name in ('batch_metrics','rgb_to_lab','forward'):
        require(_dump(_function(native/'metrics.py',name))==_dump(_function(original/'metrics.py',name)),'RGB metric arithmetic changed: '+name)
    def without_names(n):
        n=copy.deepcopy(n)
        for parent in ast.walk(n):
            if hasattr(parent,'body')and isinstance(parent.body,list):
                parent.body=[x for x in parent.body if not(isinstance(x,ast.Assign)and any(isinstance(t,ast.Attribute)and isinstance(t.value,ast.Name)and t.value.id=='self'and t.attr=='names'for t in x.targets))and not(isinstance(x,ast.Expr)and isinstance(x.value,ast.Call)and isinstance(x.value.func,ast.Attribute)and isinstance(x.value.func.value,ast.Attribute)and x.value.func.value.attr=='names')]
        return n
    require(_dump(without_names(_function(native/'metrics.py','__init__')))==_dump(without_names(_function(original/'metrics.py','__init__'))),'LPIPS backend/init changed beyond metric-name bookkeeping')
    require(_dump(_function(native/'losses.py','ssim_loss'))==_dump(_function(original/'losses.py','ssim_loss')),'SSIM arithmetic changed')
    return dict(schema='five_bci_native_rgb_metric_equivalence_v1',source_sha256=SOURCE,
        scope='Only the five reviewed BCI HER2 native256 RGB tasks; appended mIF factory is unselected. No DAB metrics are invented.',
        source_files_sha256={str(p.relative_to(code)):sha(p)for p in (native/'metrics.py',native/'breast_data.py',native/'losses.py')},
        canonical_metrics_sha256=sha(original/'metrics.py'),rgb_arithmetic_ast_identical=True,lpips_init_identical_except_names=True,
        comparison_protocol='FP32 native256 · box11 SSIM · AlexNet LPIPS · per-dataset tile mean',crop_size=256)


def evaluation_equivalence(original,repaired):
    require(sha(original)==CONTROLLER and sha(repaired)==EVALUATOR,'Training/evaluation source changed')
    old=ast.parse(Path(original).read_text());new=ast.parse(Path(repaired).read_text())
    oldf={n.name:n for n in old.body if isinstance(n,ast.FunctionDef)};newf={n.name:n for n in new.body if isinstance(n,ast.FunctionDef)}
    require(set(oldf)==set(newf),'Repair changed native function inventory')
    for name,before in oldf.items():
        after=copy.deepcopy(newf[name])
        if name=='score_split':
            a=ast.get_source_segment(Path(original).read_text(),before).replace("cfg['data']['target_space']","cfg['data'].get('target_space')")
            require(a==ast.get_source_segment(Path(repaired).read_text(),newf[name]),'Repair changed score/sampling arithmetic');continue
        if name=='evaluate':
            for n in ast.walk(after):
                if isinstance(n,ast.Dict):
                    rows=[(k,v)for k,v in zip(n.keys,n.values)if not(isinstance(k,ast.Constant)and k.value in {'evaluation_source_sha256','training_controller_sha256','evaluation_repair'})]
                    n.keys=[k for k,v in rows];n.values=[v for k,v in rows]
        require(_dump(before)==_dump(after),'Evaluation repair changed native function '+name)
    return True


def load_profile(workspace):
    workspace=Path(workspace);base=workspace/ROOT;code=base/'source_snapshot_v3/code';manifest=read(base/'source_manifest.json')
    require(manifest.get('sha256')==SOURCE and len(manifest['files'])==760,'Exact frozen native source inventory required')
    for rel,row in manifest['files'].items():
        p=code/rel;require(p.resolve().is_relative_to(code.resolve())and not p.is_symlink()and p.stat().st_size==row['bytes']and sha(p)==row['sha256'],'Frozen native source changed: '+rel)
    h=hashlib.sha256()
    for folder in ('src','scripts','configs/priority_suite','hpc'):
        for p in sorted((code/folder).rglob('*')):
            if p.is_file()and p.suffix in {'.py','.yml','.slurm','.sh'}and'__pycache__'not in p.parts:h.update(str(p.relative_to(code)).encode());h.update(p.read_bytes())
    require(h.hexdigest()==SOURCE,'Native source fingerprint differs')
    review=read(base/'independent_source_review_v3.json');require(review.get('passed')is True and review['source_sha256']==SOURCE and review['campaign_sha256']==CAMPAIGN,'Independent training review missing')
    repair=base/'evaluation_repair';rreview=read(repair/'independent_review.json')
    require(rreview.get('passed')is True and rreview.get('evaluation_source_sha256')==EVALUATOR and rreview.get('original_training_source_sha256')==SOURCE and rreview.get('original_campaign_sha256')==CAMPAIGN,'Independent evaluation-only review missing')
    for rel,digest in rreview['files'].items():require(sha(repair/rel)==digest,'Reviewed evaluation payload changed')
    bound_rows=reviewed_native(base/'prepared_bci/campaign.json',base/'independent_source_review_v3.json',base/'deployment/release_receipt.json')
    controller=code/'scripts/run_breast_expansion.py';evaluation_equivalence(controller,repair/'evaluate_only.py')
    ns=dict(math=math,re=re,json=json,copy=copy,hashlib=hashlib,Path=Path,sha256=sha,__file__=str(controller))
    extract(controller,ns,{'NATIVE_CAPACITIES','UNPAIRED_CAPACITIES','uses_discriminator','verify_capacity','recipe_digest'})
    extract(code/'src/virtual_staining/hemit_specialist_gate.py',ns,{'NAMES','_expected_count','verify_specialist_saved_gate'})
    extract(code/'src/virtual_staining/breast_unistain_gate.py',ns,{'CAPACITIES','UNI_CAPACITY','valid_sha','verify_saved'})
    extract(controller,ns,{'verify_gate'})
    extract(code/'scripts/breast_adequacy.py',ns,{'minimum','stopping','verify_guard','replay'})
    return dict(code=code,manifest=manifest,tasks={k:v['task']for k,v in bound_rows.items()},verify_gate=ns['verify_gate'],replay=ns['replay'],metric_review=metric_equivalence(code,workspace),repair_review=rreview)


def raw_paths(record,workspace):
    paths={name:bound_file(row,Path(workspace))for name,row in record['files'].items()}
    require(REQUIRED<=set(paths),'Full raw source/gate/history/selected checkpoint evidence required')
    capture_path=bound_file(record['capture'],Path(workspace));capture=read(capture_path)
    require(capture.get('schema')=='native_breast_raw_capture_v1'and capture.get('read_only')is True
            and capture.get('no_model_imports')is True and capture.get('no_checkpoint_deserialization')is True
            and capture['captured_utc']==record['captured_utc'],'Actual raw capture envelope required')
    return paths,capture


def verify_training(task,record,profile,workspace,*,require_complete=True):
    import yaml
    require(profile['tasks'].get(task['public_run_id'])==task,'Exact reviewed/released native task required')
    paths,capture=raw_paths(record,workspace)
    observed=next((r for r in capture['records']if r['run_id']==task['public_run_id']),None)
    require(observed is not None,'Actual captured native run identity missing')
    generated={'source_check.json':'source_check','selected_checkpoint.json':'selected_checkpoint','preflight_capture.json':'preflight','repair_runtime_capture.json':'repair_runtime'}
    for name,path in paths.items():
        if name in generated:require(read(path)==observed[generated[name]],'Staged derived evidence differs from raw capture')
        else:
            raw=observed['files'].get(name,{})
            require(raw.get('exists')is True and raw.get('sha256')==sha(path)and raw.get('text','').encode()==path.read_bytes(),'Staged raw bytes differ from actual capture')
    cfg=yaml.safe_load(paths['config.yml'].read_text())
    require(task['model']in MODELS and task['source_sha256']==SOURCE and native_digest(cfg)==task['scientific_config_sha256'],'Native frozen recipe/lineage differs')
    require(cfg['data']['dataset']=='BCI'and cfg['data']['datasets']==['BCI']and cfg['data']['marker']=='HER2'and cfg['data']['task']=='breast_he_to_ihc'
        and cfg['data']['crop_size']==256 and cfg['data']['geometry']=='native_pixels'and cfg['data'].get('target_space','rgb')=='rgb'
        and all(cfg['data'].get('max_'+s+'_samples')is None for s in COUNTS)
        and cfg['breast_protocol']['split_counts']==cfg['paired_protocol']['split_counts']==COUNTS
        and cfg['validation']['fp32']is True and cfg['validation']['aggregation']=='tile_mean','Full original BCI RGB geometry/cohort required')
    origin=read(paths['training_source.json']);require(origin.get('source_sha256')==SOURCE and origin.get('controller_sha256')==CONTROLLER
        and origin.get('scientific_config_sha256')==task['scientific_config_sha256']and origin.get('world_size')==4 and origin.get('model')==task['model']and origin.get('dataset')=='BCI'and origin.get('code_dir')==task['code_dir'],'Actual training origin differs')
    check=read(paths['source_check.json']);require(check.get('passed')is True and check.get('actual_sha256')==SOURCE and check.get('code_dir')==task['code_dir'],'Actual current immutable training source required')
    expected={rel:row for rel,row in profile['manifest']['files'].items()if any(rel.startswith(d+'/')for d in ('src','scripts','configs/priority_suite','hpc'))and Path(rel).suffix in {'.py','.yml','.slurm','.sh'}}
    require(check['files']==expected,'Actual complete executable-source inventory differs')
    pre=read(paths['preflight_capture.json']);require(pre.get('exists')is True and hashlib.sha256(pre['text'].encode()).hexdigest()==pre['sha256'],'Actual data/asset preflight raw bytes required')
    pre=json.loads(pre['text']);require(pre.get('passed')is True and pre.get('source_sha256')==SOURCE and pre.get('campaign_sha256')==CAMPAIGN and pre.get('split_counts')==COUNTS and pre.get('source_files_verified')==760 and pre.get('native_asset_files_verified')==21 and pre.get('paired_paths_verified')==9746,'Actual full data/asset preflight differs')
    runtime=read(paths['repair_runtime_capture.json'])
    for name,digest in profile['repair_review']['files'].items():
        r=runtime[name];require(r.get('exists')is True and r.get('sha256')==digest and hashlib.sha256(r['text'].encode()).hexdigest()==digest,'Actual evaluation-only runtime differs')
    status=read(paths['status.json'])
    if require_complete:require(status.get('complete')is True and not status.get('budget_pause'),'Complete native training required')
    gate=read(paths['smoke_receipt.json']);profile['verify_gate'](gate,task,cfg)
    # Native cached checkers historically accept length-only RNG digests; narrow
    # final admission strengthens those strings without changing the gate.
    def digests(value):
        if isinstance(value,dict):
            for k,v in value.items():
                if k.endswith('sha256')and v is not None and not isinstance(v,dict):require(isinstance(v,str)and HEX.fullmatch(v),'Malformed saved proof digest')
                digests(v)
        elif isinstance(value,list):
            for v in value:digests(v)
    digests(gate)
    rows=[r for l in paths['history.jsonl'].read_text().splitlines()if l.strip()and (r:=json.loads(l)).get('validation')]
    require(rows,'Full native validation history required')
    adequacy=profile['replay'](cfg,rows)
    if require_complete:require(adequacy['adequate']is True,'Native horizon plus fresh patience incomplete')
    terminal=rows[-1].get('step',rows[-1].get('global_step'))
    if require_complete:require(status.get('step')==terminal,'Terminal native status/history differs')
    else:require(type(status.get('step'))is int and status['step']>=terminal,'Current native status precedes recorded full validation')
    eligible=[r for r in rows if r.get('stage',2)==2]if task['model']=='diffvs'else rows
    best=min(eligible,key=lambda r:float(r['validation'][cfg['validation']['selection_metric']]))
    selected=read(paths['selected_checkpoint.json'])
    if not require_complete:return dict(task=task,cfg=cfg,paths=paths,capture=capture,status=status,history=rows,adequacy=adequacy,best=best,selected=selected)
    require(selected.get('exists')is True and selected.get('path')==task['run_dir']+'/best.pt'
        and HEX.fullmatch(selected.get('sha256',''))and selected.get('identity_before')==selected.get('identity_after')
        and selected.get('read_only')is True and selected.get('no_deserialization')is True,'Actual immutable selected checkpoint SHA required')
    require(selected['identity_before']['bytes']>0 and selected['identity_before']['nlink']==1,'Actual selected checkpoint identity missing')
    if 'best_metric'in status:require(math.isclose(status['best_metric'],float(best['validation']['lpips']),rel_tol=1e-7,abs_tol=1e-7),'Recorded selected full-VAL minimum differs')
    return dict(task=task,cfg=cfg,paths=paths,capture=capture,status=status,history=rows,adequacy=adequacy,best=best,selected=selected)


def qualify_final(task,record,profile,workspace):
    bound=verify_training(task,record,profile,workspace);paths=bound['paths'];cfg=bound['cfg']
    require(FINAL_REQUIRED<=set(paths),'Full585VAL/977TEST and completion proof not yet available')
    report=read(paths['final_evaluation.json']);completion=read(paths['training_complete.json'])
    expected=dict(source_sha256=SOURCE,evaluation_source_sha256=EVALUATOR,training_controller_sha256=CONTROLLER,
        evaluation_repair='missing_optional_rgb_target_space_guard_v1',clinical_score_evaluation=False,evaluation_scope='in_domain_frozen_split',selection='minimum full-validation LPIPS; test never selects weights')
    require(all(report.get(k)==v for k,v in expected.items())and report.get('checkpoint')==task['run_dir']+'/best.pt'
        and report.get('checkpoint_sha256')==bound['selected']['sha256']and report.get('protocol')==cfg['paired_protocol']
        and report.get('metric_protocol')==cfg['paired_protocol']['metric_protocol']and report.get('full_split_counts')==dict(val=585,test=977)
        and set(report.get('full_splits',{}))=={'val','test'},'Full selected report with separate training/evaluation provenance required')
    selected_step=bound['best'].get('step',bound['best'].get('global_step'))
    require(report['position'].get('global_step',report['position'].get('step'))==selected_step,'Report does not select the actual full-VAL raw minimum')
    for split,n in [('val',585),('test',977)]:
        row=report['full_splits'][split];metrics=row.get('per_dataset',{}).get('BCI',{})
        require(row.get('n')==n and row.get('manifest_sha256')==cfg['breast_protocol']['manifest_sha256'][split]
            and set(row.get('per_dataset',{}))=={'BCI'}and metrics.get('n')==n and CORE==set(metrics.get('metrics',{}))
            and all(finite(v)for v in metrics['metrics'].values())and row.get('dataset_macro')==metrics['metrics'],'Full finite original BCI split metrics required')
        cache=read(paths['heldout_'+split+'_cache.json']);identity=cache.get('identity',{})
        inference_sha=hashlib.sha256(json.dumps({k:cfg[k]for k in ('model','data','validation','paired_protocol')},sort_keys=True).encode()).hexdigest()
        require(cache.get('result')==row and identity==dict(checkpoint_sha256=report['checkpoint_sha256'],manifest_sha256=row['manifest_sha256'],inference_sha256=inference_sha,source_sha256=SOURCE),'Full held-out cache identity differs')
    require(completion.get('schema')=='breast_native_training_completion_v1'and completion.get('complete')is True
        and completion.get('source_sha256')==SOURCE and completion.get('scientific_config_sha256')==task['scientific_config_sha256']
        and completion.get('final_report_sha256')==sha(paths['final_evaluation.json'])and completion.get('selected_checkpoint_sha256')==report['checkpoint_sha256']
        and completion.get('history_sha256')==sha(paths['history.jsonl'])and completion.get('adequacy')==bound['adequacy']and completion.get('test_used_for_selection')is False,'Frozen native completion/adequacy/report proof differs')
    bound.update(report=report,completion=completion);return bound


def import_final(run,record,profile,workspace,source):
    """All-or-nothing; existing scientific records must remain byte-equivalent."""
    task=next(t for t in read(Path(workspace)/ROOT/'prepared_bci/campaign.json')['tasks']if t['public_run_id']==run['id'])
    bound=qualify_final(task,record,profile,workspace);report=bound['report'];result=copy.deepcopy(run)
    require(run.get('source_sha256')==SOURCE and run.get('scientific_config_sha256')==task['scientific_config_sha256'],'Public run identity differs')
    from refresh_live_results import evaluation_id,metrics
    evidence=source(bound['paths']['final_evaluation.json'],'Full selected BCI native result; training55204 / evaluation-only21e repair')
    protocol_review=profile['metric_review'];review_sha=hashlib.sha256(canonical(protocol_review)).hexdigest();old={e['id']:e for e in result['evaluations']}
    for split,row in report['full_splits'].items():
        label=f'Box SSIM · 256px · n={row["n"]:,}';eid=evaluation_id(run['id'],'BCI',split,label,row['n']);values=metrics(row['per_dataset']['BCI']['metrics'])
        if eid in old:
            require(old[eid].get('checkpoint_sha256')==report['checkpoint_sha256']and old[eid]['metrics']==values,'Previously published selected score changed');continue
        result['evaluations'].append(dict(id=eid,dataset='BCI',marker='HER2',split=split,n=row['n'],protocol=label,metrics=values,rankable=True,partial=False,
            coverage={k:row['n']for k in values},manifest_sha256=row['manifest_sha256'],checkpoint_sha256=report['checkpoint_sha256'],
            metric_protocol=report['metric_protocol'],comparison_protocol=protocol_review['comparison_protocol'],comparison_protocol_review_sha256=review_sha,crop_size=256,
            training_source_sha256=SOURCE,evaluation_source_sha256=EVALUATOR,evidence=dict(file=evidence['file'],sha256=evidence['sha256']),as_of=record['captured_utc']))
    result.update(evaluation_complete=True,training_complete=True,result_verification_pending=False,native_adequacy_verified=True,
        native_adequacy=bound['adequacy'],checkpoint_sha256=report['checkpoint_sha256'],selection=report['selection'],position=report['position'],
        independent_final_qualification_pending=False,full_evaluation_source_sha256=EVALUATOR)
    result=completed_repair_execution(result,task,bound)
    if not result.get('execution_active'):result['state']='Evaluated'
    for k in ('training_hours','gpu_hours','evaluation_seconds'):
        if k in report:require(finite(report[k])and report[k]>=0,'Finite nonnegative allocation accounting required');result[k]=report[k]
    return result,protocol_review


def completed_repair_execution(run,task,bound):
    """Called only after full qualification; never clear an arbitrary failure."""
    from execution_state import ACTIVE,TERMINAL,scheduler_code
    result=copy.deepcopy(run);capture=bound['capture'];job=str(1689669+task['index'])
    parent_status=run.get('parent_training_scheduler_status',run.get('scheduler_status'))
    parent_phase=run.get('parent_training_execution_phase',run.get('execution_phase'))
    parent_failed=scheduler_code(parent_status)in TERMINAL-{'COMPLETED'}or parent_phase in {'failed','evaluation_failed'}
    if parent_failed:
        observed=next(r for r in capture['records']if r['run_id']==task['public_run_id'])
        logs='\n'.join(r['text']for r in observed.get('logs',{}).values())
        require(parent_phase=='evaluation_failed'and "KeyError: 'target_space'"in logs and "cfg['data']['target_space']"in logs,
                'Full repair cannot erase an unrelated parent failure')
        result.setdefault('original_training_job_failure',dict(training_job=run['training_job'],phase=parent_phase,
            traceback_retained=True,diagnosis='Native training complete; original evaluator optional RGB target_space KeyError'))
    require(capture['queue']['returncode']==0 and capture['accounting']['returncode']==0,'Actual repair scheduler observations required')
    queued=[l.split('|')for l in capture['queue']['stdout'].splitlines()if l.split('|')[0]==job]
    accounting=[l.split('|')for l in capture['accounting']['stdout'].splitlines()if l.split('|')[0].strip()==job]
    require(len(queued)<=1 and len(accounting)<=1,'Ambiguous actual repair allocation identity')
    state=scheduler_code(queued[0][2])if queued else scheduler_code(accounting[0][1])if accounting else'NOT_CAPTURED'
    if state=='COMPLETED'and accounting:require(accounting[0][2].strip()=='0:0','Repair allocation did not complete successfully')
    result.update(parent_training_scheduler_status=parent_status,parent_training_execution_phase=parent_phase,
        parent_training_scheduler_reason=run.get('parent_training_scheduler_reason',run.get('scheduler_reason')),
        execution_job=job,evaluation_repair_job=job,execution_phase='complete',scheduler_status=state,
        scheduler_reason=queued[0][4]if queued else None,execution_active=bool(queued and state in ACTIVE),status_as_of=capture['captured_utc'],
        repair_completion_evidence='Full source-bound evaluation and training_complete markers; actual repair accounting/queue retained',
        repair_allocation_terminal_state_captured=bool(accounting and state in TERMINAL))
    return result


def admit_qualified(policy,qualified_ids):
    result=copy.deepcopy(policy);ids=set(qualified_ids)
    require(ids<=set(policy['eligible_run_ids'])and ids<={f'bci_native__{m}_HER2_20261130'for m in MODELS},'Only reviewed exact BCI five finals can leave status-only')
    result['status_only_run_ids']=[i for i in result.get('status_only_run_ids',[])if i not in ids]
    result['native_breast_qualified_run_ids']=sorted(set(result.get('native_breast_qualified_run_ids',[]))|ids);return result


def repair_activity(run,task,record,profile,workspace,release_path):
    """Known optional-field failure only; preserves the failed parent record."""
    bound=verify_training(task,record,profile,workspace);capture=bound['capture']
    remote=next(r for r in capture['records']if r['run_id']==run['id'])
    logs='\n'.join(r['text']for r in remote.get('logs',{}).values())
    require("KeyError: 'target_space'"in logs and "cfg['data']['target_space']"in logs,'Exact original optional RGB branch error evidence required')
    release=read(release_path);require(release.get('source_sha256')==SOURCE and release.get('evaluation_source_sha256')==EVALUATOR and release.get('released_utc'),'Reviewed evaluation repair release required')
    job=next(r for r in release['jobs']if r['run_dir']==task['run_dir']);require(job['model']==task['model']and job['parent']==('1689593_1'if task['index']==1 else '1689592_'+str(task['index']))and job['job']==str(1689669+task['index']),'Evaluation repair does not belong to this exact parent')
    require(capture['queue']['returncode']==0,'Actual repair queue required')
    rows=[l.split('|')for l in capture['queue']['stdout'].splitlines()if l.split('|')[0]==job['job']]
    result=copy.deepcopy(run);result['parent_training_scheduler_status']=run.get('parent_training_scheduler_status',run.get('scheduler_status'))
    result['parent_training_execution_phase']='evaluation_failed'
    result['parent_training_scheduler_reason']=run.get('parent_training_scheduler_reason',run.get('scheduler_reason'))
    result['original_training_job_failure']=dict(training_job=job['parent'],phase='evaluation_failed',traceback_retained=True,diagnosis='Native training complete; original evaluator optional RGB target_space KeyError')
    result.update(training_complete=True,native_adequacy_verified=True,native_adequacy=bound['adequacy'],evaluation_repair_job=job['job'],execution_job=job['job'],result_verification_pending=True)
    if rows:
        state=rows[0][2];require(state in {'PENDING','RUNNING','CONFIGURING','COMPLETING'},'Repair job is not active/queued')
        result.update(state='Training complete / evaluation queued'if state=='PENDING'else'Training complete / full evaluation running',execution_active=state in {'PENDING','RUNNING','CONFIGURING'},scheduler_status=state,scheduler_reason=rows[0][4],execution_phase='held_out_evaluation_repair',status_as_of=capture['captured_utc'])
    return result
