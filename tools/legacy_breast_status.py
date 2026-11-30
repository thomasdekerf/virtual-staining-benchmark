"""Status only for three source-bound full-state native breast continuations.

Actual release and immutable parent lineage are mandatory. No projected final,
technical metric, or parent score is copied into the new scientific lineage.
"""
import copy,re
from pathlib import Path
from architecture_catalog import create_run
from breast_campaign_results import require,read,sha,apply_status,DATASETS
from native_breast_status import native_digest

SOURCE='94a7f04bf47a59365574bde62f38a3c56d529e3e07487668deb16bb0e88f76b3'
CAMPAIGN='ea44d27aafec0a5c4dde21e26ce14e8cfe28de08830d298d355e8180dc928181'
BINDINGS=dict(controller_sha256='304dbbad9908495931b4aba9ec46b0fa0cc6cc341eb21afb63d6da4264ccc0fc',wrapper_sha256='e29f8d394f132292359649ef2bfa35e04b54a2dcd68cb2f0f5e740b9b82dcb55',deployer_sha256='0f9269412ee060ac6811c10e5526e0abad0114de58c2595b91a15c3b81d3c485',remote_preflight_sha256='dd3df508d6edca84923d76a125ddfcd99d360a88890aa46ee9df4563d4a1e07d')
ROOT='/sofia/projects/2026_059/virtual_staining/breast_native_continuations_20261130_v1'
TUPLES={('hat','BCI','HER2'),('i2sb','HER2Match','HER2'),('palette','HER2Match','HER2')}
PARENTS={('hat','BCI'):'bci_published__hat_HER2_20261125',('i2sb','HER2Match'):'her2match_complete__i2sb_20261123',('palette','HER2Match'):'her2match_complete__palette_20261123'}
COUNTS={'BCI':dict(train=3311,val=585,test=977),'HER2Match':dict(train=11610,val=3582,test=5980)}

def reviewed(campaign_path,review_path,release_path):
    import yaml
    campaign_path=Path(campaign_path);plan=read(campaign_path);review=read(review_path);release=read(release_path)
    require(sha(campaign_path)==review.get('campaign_sha256')==release.get('campaign_sha256')==CAMPAIGN
        and plan.get('source_sha256')==review.get('source_sha256')==release.get('source_sha256')==SOURCE
        and review.get('passed')is True and all(review.get(k)==v for k,v in BINDINGS.items())
        and plan.get('remote_root')==release.get('remote_root',ROOT)==ROOT and plan.get('world_size')==4
        and plan.get('test_used_for_selection')is False and plan.get('original_parent_files_preserved')is True
        and release.get('released_utc')and release.get('storage_admission',{}).get('passed')is True
        and release.get('parent_quiescence',{}).get('passed')is True,'Exact reviewed source/campaign, released resources and parent quiescence required')
    tasks=plan.get('tasks',[]);jobs=release.get('task_job_ids',[])
    require(len(tasks)==len(jobs)==3 and len(set(jobs))==3 and {(t['model'],t['dataset'],t['marker'])for t in tasks}==TUPLES,'Exact three native continuation lineages required')
    require(len(release.get('actual_held_resource_review',[]))==3 and len(release.get('arrays',[]))==3,'Actual three distinct held allocations and release receipts required')
    rows={}
    for index,task in enumerate(tasks):
        config=campaign_path.parent/'configs'/Path(task['config']).name;cfg=yaml.safe_load(config.read_text());method=task['model'];dataset=task['dataset'];minimum=cfg['paired_protocol']['native_schedule_continuation']['minimum'];early=cfg['validation']['early_stopping'];native=cfg['native_continuation']
        require(task['index']==index and task['source_sha256']==SOURCE and task['per_task_gpus']==4
            and task['config']==ROOT+'/configs/'+config.name and task['code_dir']==ROOT+'/code'
            and task['run_dir']==ROOT+'/runs/'+task['id'] and task['smoke_run']==ROOT+'/technical_gates/'+method
            and re.fullmatch(r'\d+_'+str(index),jobs[index])and sha(config)==task['config_sha256']and native_digest(cfg)==task['scientific_config_sha256']
            and task['public_run_id']==f'breast_native_continuation__{method}_{dataset}_HER2_20261130'
            and cfg['model']['name']=={'hat':'hat_l'}.get(method,method)and cfg['data']['datasets']==[dataset]and cfg['data']['marker']=='HER2'
            and cfg['data']['crop_size']==256 and cfg['data'].get('unpaired',False)is False
            and all(cfg['data'].get('max_'+split+'_samples')is None for split in COUNTS[dataset])
            and task['full_split_counts']==cfg['paired_protocol']['split_counts']==cfg['breast_protocol']['split_counts']==COUNTS[dataset]
            and task['parent_checkpoint']==native['parent_checkpoint']and task['parent_selected_checkpoint']==native['parent_selected_checkpoint']
            and task['parent_run_dir']==native['parent_run_dir']and task['parent_step']==native['parent_step']
            and task.get('fresh_from_scratch')is False and native.get('old_parent_files_readonly')is True
            and cfg['train']['max_steps']==minimum['horizon']==80000 and cfg['train'].get('until_plateau')is True
            and cfg['train'].get('min_lr_ratio')==.05 and minimum['patience']==early['patience']==8 and early.get('enabled')is True,
            'Actual native full-state recipe, lineage, original full cohort or horizon changed')
        require((early['warmup_checks']==40 and minimum['guard_field']=='warmup_checks'and cfg['validation']['weights']=='ema')if method=='i2sb'else(early['warmup_steps']==80001 and minimum['guard_field']=='warmup_steps'and cfg['validation']['weights']=='online'),'Actual effective full native minimum stopping guard required')
        require(native['legacy_rng_boundary_disclosed']==(method!='i2sb')and native['historical_rng_trajectory_reconstructed']==(method=='i2sb'),'Missing historical RNG must remain explicitly disclosed')
        resource=release['actual_held_resource_review'][index]
        require(resource['job']==jobs[index]and resource['task']==task['id']and resource['fields']['NumCPUs']=='96'and resource['fields']['CPUs/Task']=='96'and resource['fields']['MinMemoryCPU']=='7712M'and resource['fields']['Command']==ROOT+'/train.slurm'and resource['fields']['Requeue']=='1'and resource['fields']['NumNodes']in {'1','1-1'}and resource['fields']['NumTasks']=='1'and dict(x.split('=',1)for x in resource['fields']['ReqTRES'].split(',')).get('gres/gpu')=='4','Actual reviewed continuation resource identity differs')
        rows[task['public_run_id']]=dict(task=task,job=jobs[index],config=config,parent_run_id=PARENTS[(method,dataset)])
    return rows

def admit(policy,rows,review_path,release_path):
    result=copy.deepcopy(policy);result['eligible_run_ids']+=sorted(set(rows)-set(result['eligible_run_ids']))
    result['status_only_run_ids']=sorted(set(result.get('status_only_run_ids',[]))|set(rows))
    result['legacy_breast_continuation_status_review']=dict(source_sha256=SOURCE,campaign_sha256=CAMPAIGN,source_review_sha256=sha(review_path),actual_release_receipt_sha256=sha(release_path),status_only_run_ids=sorted(rows))
    return result

def integrate(data,runs,snapshot,queue,rows):
    names={m['id']:m['name']for m in data['models']};targets={t['run_dir']:t for t in snapshot['targets']};result=[]
    for rid,bound in rows.items():
        task=bound['task'];target=targets.get(task['run_dir'])
        require(target and target['job_id']==bound['job']and target['model']==task['model']and target['dataset']==task['dataset']and target['marker']==task['marker'],'Current actual continuation target differs from reviewed released lineage')
        run=copy.deepcopy(runs.get(rid)or create_run(rid,task['model'],DATASETS[task['dataset']],names,marker='HER2',variant='Native full-state continuation · full80000 + fresh8 · original parent retained',configuration=bound['config'].read_text(),source_sha256=SOURCE,scientific_config_sha256=task['scientific_config_sha256'],config_sha256=task['config_sha256'],crop_size=256,train_tiles=task['full_split_counts']['train'],gate_passed=False,evaluation_complete=False,native_adequacy_verified=False,clinical_score_evaluation=False,independent_final_qualification_pending=True,
            notes='Original model/Adam/LR/scheduler/EMA/sampler states and selected parentbest are preserved. HAT/Palette lack historical stochastic states and disclose a once-only seed boundary; I2SB retains original four-rank RNG. Technical checks and projected reports are not scientific scores.'))
        require(not any(e.get('rankable')for e in run['evaluations']),'Status-only continuation review cannot authorize scores or copy parent results')
        run.update(parent_run_id=bound['parent_run_id'],continuation_of=bound['parent_run_id'],parent_checkpoint_sha256=task['parent_checkpoint']['sha256'],parent_selected_checkpoint_sha256=task['parent_selected_checkpoint']['sha256'],parent_step=task['parent_step'],native_reference_updates=80000,fresh_post_native_patience=8,legacy_rng_boundary_disclosed=task['legacy_rng_boundary_disclosed'],original_parent_files_preserved=True,native_checkpoint_selector_preserved=True)
        apply_status(run,target,snapshot,queue,recipe_check=native_digest);result.append(run)
    return result
