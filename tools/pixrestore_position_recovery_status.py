"""Execution only for ten selected-position metadata repairs; never score authority."""
import copy
import re
from pathlib import Path
from architecture_catalog import create_run
from breast_campaign_results import DATASETS, apply_status, read, require, sha
from native_breast_status import native_digest
from pixrestore_recovery_status import reviewed as original_reviewed

SOURCE='adb85b8d38332bdfb0a415a94a2c266bfbbd24cfc998b9aa4a5916a289aac669'
CAMPAIGN='2d8ad160163bb081520d49fb39766d0c8af9b33846fe9b65ff7c986150020325'
REVIEW='1990d8b895d58a9e5ad22dc6b2e3a2704bdffbb2b63d93b7f09f9d73cb7ced8b'
ROOT='/sofia/projects/2026_059/virtual_staining/breast_pixrestore_selected_position_recovery_20261201_v1'
OLD_ROOT='/sofia/projects/2026_059/virtual_staining/breast_pixrestore_native_recovery_20261130_v1'


def verify_historical_position(task,cfg,evidence,prepared):
    """Metadata identity only; actual checkpoint-state proof belongs to compute."""
    import hashlib,json,math
    e=evidence;policy=cfg['native_continuation'];required={'history','status','source'}
    require(isinstance(e,dict)and e.get('schema')=='pixrestore_unique_historical_selected_position_v1'
            and e.get('selection_metric')=='lpips','Exact reviewed historical selected-position evidence required')
    names={'history':'history.jsonl','status':'status.json','source':'training_source.json'};paths={}
    bindings={Path(row['path']).name:row for row in task['parent_metadata_bindings']}
    for role,name in names.items():
        binding=bindings[name];p=prepared/binding['archived_path']
        require(p.resolve().is_relative_to(prepared.resolve())and not p.is_symlink()
                and sha(p)==binding['sha256']==e[role+'_sha256']
                and e[role+'_path']==binding['path']==policy['parent_run_dir']+'/'+name,
                'Original source-bound parent selection metadata differs: '+role)
        paths[role]=p
    require(read(paths['source'])['source_sha256']==policy['producer_source_sha256'],'Original producer source differs')
    rows=[(json.loads(line),line)for line in paths['history'].read_text().splitlines()if line.strip()]
    scores=[r['validation']['lpips']for r,_ in rows]
    require(scores and all(type(v)in(int,float)and math.isfinite(v)for v in scores),'Finite historical LPIPS required')
    minimum=min(scores);chosen=[(r,line)for r,line in rows if r['validation']['lpips']==minimum]
    require(len(chosen)==1,'Historical selected position must be unique')
    row,line=chosen[0];position=row.get('step',row.get('global_step'))
    require(all(type(v)is int for v in [position,e['selected_global_step'],policy['parent_best_step'],task['parent_best_step']])
            and position>0 and position==e['selected_global_step']==policy['parent_best_step']==task['parent_best_step']
            and read(paths['status'])['best_metric']==e['selected_metric']==minimum
            and hashlib.sha256(line.encode()).hexdigest()==e['history_row_line_sha256']
            and e['selected_checkpoint_sha256']==task['parent_selected_checkpoint']['sha256'],
            'Historical selected position/metric/row/checkpoint identity differs')


def reviewed(campaign_path,review_path,release_path,workspace):
    import yaml
    campaign_path=Path(campaign_path);plan=read(campaign_path);review=read(review_path);release=read(release_path)
    require(sha(campaign_path)==review.get('campaign_sha256')==release.get('campaign_sha256')==CAMPAIGN
            and sha(review_path)==REVIEW and review.get('passed')is True
            and plan.get('source_sha256')==review.get('source_sha256')==release.get('source_sha256')==SOURCE
            and plan.get('remote_root')==ROOT and plan.get('world_size')==4
            and plan.get('logical_models_added')==0 and plan.get('operational_replacements')==10
            and plan.get('test_used_for_selection')is False and plan.get('original_parent_files_preserved')is True
            and release.get('released_utc')and release.get('requested_H200_GPUs')==40
            and release.get('storage_admission',{}).get('passed')is True
            and release.get('parent_quiescence',{}).get('old_failed_producers_absent')is True,
            'Exact reviewed replacement source, actual release and global admission required')
    original=Path(workspace)/'artifacts/breast_pixrestore_recovery_20261130'
    old=original_reviewed(original/'prepared/campaign.json',original/'independent_source_review.json',original/'deployment/release_receipt.json',workspace)
    old={rid:b for rid,b in old.items()if b['task']['model']=='pixrestore'}
    tasks=plan.get('tasks',[]);jobs=release.get('task_job_ids',[]);resources=release.get('actual_held_resource_review',[])
    require(len(tasks)==len(jobs)==len(set(jobs))==len(resources)==10
            and {t['operational_replacement_for']for t in tasks}==set(old),'Exact ten native PixRestore replacements required')
    result={}
    for i,task in enumerate(tasks):
        previous=old[task['operational_replacement_for']];prior=previous['task']
        config=campaign_path.parent/'configs'/Path(task['config']).name
        cfg=yaml.safe_load(config.read_text());old_cfg=yaml.safe_load(previous['config'].read_text())
        require(task['index']==i and task['model']=='pixrestore'and task['source_sha256']==SOURCE
                and task['per_task_gpus']==4 and re.fullmatch(r'\d+_'+str(i),jobs[i])
                and task['config']==ROOT+'/configs/'+config.name and task['run_dir']==ROOT+'/runs/'+task['id']
                and task['smoke_run']==ROOT+'/technical_gates/'+task['id']and task['code_dir']==ROOT+'/code'
                and sha(config)==task['config_sha256']and native_digest(cfg)==task['scientific_config_sha256']
                and task['public_run_id']==f"pixrestore_selected_position_recovery__{task['id']}_20261201"
                and task.get('logical_models_added')==0 and task.get('fresh_from_scratch')is False,
                'Exact replacement identity, native config and actual resource index required')
        for key in ['id','dataset','marker','parent_public_run_id','parent_checkpoint','parent_selected_checkpoint',
                    'parent_step','full_split_counts','manifest_sha256','target_minimum_updates']:
            require(task[key]==prior[key],'Original native lineage changed: '+key)
        require(cfg['output_dir']==task['run_dir']and cfg['study']=='pixrestore_selected_position_metadata_recovery_'+task['id']
                and cfg['native_continuation'].pop('operational_replacement_for',None)==task['operational_replacement_for'],
                'Exact selected-position recovery metadata required')
        evidence=cfg['native_continuation'].pop('selected_position_evidence',None)
        verify_historical_position(task,cfg,evidence,campaign_path.parent)
        require(old_cfg['native_continuation']['parent_best_step']is None,'Only the diagnosed NULL-parent-position repair is authorized')
        cfg['native_continuation']['parent_best_step']=None
        cfg['native_continuation']['operational_replacement_for']=old_cfg['native_continuation']['operational_replacement_for']
        cfg['study']=old_cfg['study'];cfg['output_dir']=old_cfg['output_dir']
        cfg['paired_protocol']['canonical_source_fingerprint']=old_cfg['paired_protocol']['canonical_source_fingerprint']
        require(cfg==old_cfg,'Native model/loss/Adam/EMA/RNG/250000-update stopping recipe changed')
        resource=resources[i];fields=resource['fields']
        require(resource['job']==jobs[i]and resource['task']==task['id']and fields['Partition']=='zen4_h200'and fields['NumCPUs']==fields['CPUs/Task']=='96'
                and fields['MinMemoryCPU']=='7712M'and fields['Command']==ROOT+'/train.slurm'
                and fields['WorkDir']==ROOT and fields['ArrayTaskId']==str(i)and fields['Requeue']=='1'
                and fields['NumTasks']=='1'and fields['NumNodes']in {'1','1-1'}
                and fields['TimeLimit']in {'04:00:00','4:00:00'}
                and dict(v.split('=',1)for v in fields['ReqTRES'].split(',')).get('gres/gpu')=='4',
                'Actual held native four-GPU allocation differs')
        result[task['public_run_id']]=dict(task=task,job=jobs[i],config=config)
    return result


def admit(policy,rows,review_path,release_path):
    result=copy.deepcopy(policy)
    result['eligible_run_ids']+=sorted(set(rows)-set(result['eligible_run_ids']))
    result['status_only_run_ids']=sorted(set(result.get('status_only_run_ids',[]))|set(rows))
    result['pixrestore_selected_position_recovery_review']=dict(source_sha256=SOURCE,campaign_sha256=CAMPAIGN,
        source_review_sha256=sha(review_path),actual_release_sha256=sha(release_path),logical_models_added=0,
        status_only_run_ids=sorted(rows))
    return result


def integrate(data,runs,snapshot,queue,rows):
    targets={t['run_dir']:t for t in snapshot['targets']};names={m['id']:m['name']for m in data['models']};result=[]
    for rid,bound in rows.items():
        task=bound['task'];target=targets.get(task['run_dir'])
        require(target and target['job_id']==bound['job']and target['model']==task['model']
                and target['dataset']==task['dataset']and target['marker']==task['marker'],
                'Current observation differs from actual released replacement')
        run=copy.deepcopy(runs.get(rid)or create_run(rid,'pixrestore',DATASETS[task['dataset']],names,
            marker=task['marker'],variant='Native PixRestore continuation · 250k minimum + fresh patience',
            configuration=bound['config'].read_text(),source_sha256=SOURCE,config_sha256=task['config_sha256'],
            scientific_config_sha256=task['scientific_config_sha256'],crop_size=256,
            train_tiles=task['full_split_counts']['train'],gate_passed=False,evaluation_complete=False,
            native_adequacy_verified=False,clinical_score_evaluation=False,
            notes='Operational repair for missing selected-parent position metadata. The native training recipe and original selected best remain preserved; actual serialized position is checked on compute before training.'))
        require(not any(e.get('rankable')for e in run['evaluations']),'Execution-only recovery cannot authorize scores')
        run.update(parent_run_id=task['parent_public_run_id'],continuation_of=task['parent_public_run_id'],
            operational_replacement_for=task['operational_replacement_for'],logical_models_added=0,
            parent_checkpoint_sha256=task['parent_checkpoint']['sha256'],
            parent_selected_checkpoint_sha256=task['parent_selected_checkpoint']['sha256'],parent_step=task['parent_step'],
            native_reference_updates=250000,fresh_post_native_patience=8,original_parent_files_preserved=True,
            legacy_rng_boundary_disclosed=False,selected_parent_position_metadata_verified=True,
            actual_selected_parent_position_verification_pending=True,parent_selected_checkpoint_step=task['parent_best_step'])
        apply_status(run,target,snapshot,queue,recipe_check=native_digest);result.append(run)
    return result
