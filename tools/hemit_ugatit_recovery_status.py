"""One reviewed fresh UGAT execution lineage; no score or curve authority.

The original D6 run stays intact. A new status-only record refers to the actual
released job; only a future independently qualified importer may add results.
All evidence checks use text, hashes and literal AST metadata, never Torch.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import ast
import copy
import hashlib
import json
import re

from hemit_dataset_results import CHANNELS, COUNTS, MARKER, read, require, sha

RID='hemit_dataset__u_gat_it_fp64_recovery_seed42'
OLD_RID='hemit_dataset__u_gat_it_seed42'
JOB='1695406_0'
SOURCE='7765dc8f4ff8a736c96ed309658ecc604ef493207958a56868402277c8a55e48'
OLD_SOURCE='d6a41bd8c37ed5cf49905f9f888b052851991170fee3c36ff3639b0971d09653'
CAMPAIGN='5bf3ec1fa28591512f19abb28e537b05aa635a71df18f070886c6a85f77f036c'
REVIEW='5d4d2ac31bb25bad3cdf663f66f58602f36b4e1c4a44a34c40167e91d9b880f2'
RELEASE='688b9b4d109ab3ff90783af7b6513725d7a777effd68b72b9f1563cd2a296ebc'
HELD_HANDOFF='4466f1a3c372a0cb82347bcf9f39225ece3921e8d5795f016fe44055cc1d127b'
CONFIG='b08f94a3ba179f41797fa5ad04637b9cbb1d7ec5ef3c00c0f7df10fed40db87a'
ROOT='/sofia/projects/2026_059/virtual_staining/hemit_ugatit_fp64_recovery_20261201_v1'
PACKAGE='artifacts/hemit_expansion_20261127/ugatit_fp64_recovery_20261201_v3'
RELEASE_PATH='artifacts/hemit_expansion_20261127/ugatit_release_readiness_20261202/deployment/release_receipt.json'
PRECISION='ugatit_fp64_gradient_collective_and_adam_moments_v1'
CAPACITY={'G_A':278959808,'G_B':278959808,'D_GA':53130176,'D_GB':53130176,'D_LA':3290560,'D_LB':3290560}


def recipe_digest(cfg):
    value=copy.deepcopy(cfg);value.pop('_config_path',None);value['train'].pop('max_seconds',None)
    value.get('paired_protocol',{}).pop('status',None)
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify_recipe(cfg,policy):
    require(cfg['seed']==42 and cfg['output_dir']==ROOT+'/runs/u_gat_it'
        and cfg['model']==dict(name='u_gat_it',in_channels=3,out_channels=3)
        and cfg['native_translation']==dict(lr=.0001,betas=[.5,.999],weight_decay=.0001,native_horizon=1000000,
            light=False,base_channels=64,residual_blocks=4,global_D_layers=7,local_D_layers=5,
            adv_weight=1.,cycle_weight=10.,identity_weight=10.,cam_weight=1000.),'Full reviewed native UGAT capacity/objectives changed')
    train,early,data,protocol=cfg['train'],cfg['validation']['early_stopping'],cfg['data'],cfg['paired_protocol']
    require(train['max_steps']==1000000 and train['lr']==.0001 and train['betas']==[.5,.999]
        and train['weight_decay']==.0001 and train['amp']=='fp32'and train['schedule']=='native'
        and train['until_plateau']is True and train['min_lr_ratio']==.05 and train['batch_size']==1
        and train['validate_every']==2000 and early==dict(enabled=True,patience=8,min_delta=.0001,warmup_checks=500)
        and protocol['native_schedule_continuation']['horizon_is_not_a_cap']is True,
        'Full1M native horizon plus fresh8 full validations and positive refinement required')
    require(data['task']=='he_to_mif'and data['dataset']=='HEMIT'and data['target_space']=='mif'
        and data['target_channels']==list(CHANNELS)and data['crop_size']==256 and data['geometry']=='native_pixels'
        and data['unpaired']is True and not any(data.get('max_'+s+'_samples')is not None for s in COUNTS)
        and protocol['world_size']==4 and protocol['split_counts']==COUNTS and protocol['target_channels']==list(CHANNELS)
        and data['normalization']['sha256']=='34954cceca9922e7bda2bcd37f5929697c5e1ebd4d523656dbfac782e943f201',
        'Full frozen numerical HEMIT protocol changed')
    numeric=protocol['numerical_implementation'];lineage=protocol['recovery_lineage']
    expected=dict(schema=PRECISION,parameter_dtype='float32',forward_dtype='float32',backward_dtype='float32',
        scalar_loss_dtype='float32',gradient_collective_dtype='float64',optimizer_effective_gradient_dtype='float64',
        optimizer_first_moment_dtype='float64',optimizer_second_moment_dtype='float64',optimizer_update_arithmetic_dtype='float64',
        persistent_master_weights=False,optimizer='native_coupled_Adam',lr=.0001,betas=[.5,.999],eps=1e-8,weight_decay=.0001,
        gradient_clipping_added=False,native_rho_clipping=[0,1],loss_weights_changed=False,moment_repair=False,
        native_terminal_zero_update_preserved=True,post_native_lr=5e-6)
    require(numeric==expected and cfg.get('ugatit_numerical_precision')==PRECISION and not cfg.get('initialization')
        and not cfg.get('ema',{}).get('enabled')and lineage['initialization']=='fresh_seed42'
        and lineage['previous_source_sha256']==OLD_SOURCE and lineage['old_checkpoint_initialization_forbidden']is True
        and policy['all_four_actual_shared_model_save_and_resume_proof_required']is True
        and policy['old_or_private_weight_reuse']is False and policy['nonfinite_state_repair']is False
        and policy['full_four_GPU_gate_required']is True and policy['gate_moment_dtype']=='float64'
        and policy['native_learned_parameters']==sum(CAPACITY.values())==670761088,
        'Fresh numerical lineage, FP64 moments or required actual four-rank proof changed')
    return dict(kind='updates',horizon=1000000,patience=8,guard_field='warmup_checks',native_terminal_zero_update=1000000,
        positive_post_native_lr=5e-6,horizon_is_not_a_cap=True)


def verify_receipt_chain(plan,review,release):
    require(review.get('passed')is True and all(review.get(k)is True for k in ['fresh_from_scratch','old_checkpoint_reuse_forbidden',
        'four_GPU_native_gate_required','four_rank_shared_model_save_resume_proof_required'])and review.get('ugatit_optimizer_moment_dtype')=='float64'
        and plan['source_sha256']==review['source_sha256']==release['source_sha256']==SOURCE
        and review['campaign_sha256']==release['campaign_sha256']==CAMPAIGN and release['task_job_ids']==[JOB]
        and release.get('released_utc')and release['fresh_from_scratch']is True and release['old_checkpoint_reuse_forbidden']is True
        and release['all_old_outputs_preserved']is True and release['logical_models_added']==0
        and release['storage_admission']['passed']is True and release['storage_admission']['owner_groups']==75,
        'Actual fresh42 release/source/guarded storage proof differs')
    return True


def reviewed_recovery(workspace):
    import yaml
    workspace=Path(workspace);package=workspace/PACKAGE;plan_path=package/'prepared_final/campaign.json';review_path=package/'independent_source_review.json'
    release_path=workspace/RELEASE_PATH;config_path=package/'prepared_final/configs/u_gat_it.yml'
    require(sha(plan_path)==CAMPAIGN and sha(review_path)==REVIEW and sha(release_path)==RELEASE and sha(config_path)==CONFIG,
        'Exact reviewed and actually released UGAT lineage required')
    plan,review,release=read(plan_path),read(review_path),read(release_path);cfg=yaml.safe_load(config_path.read_text());policy=read(package/'prepared_final/policy.json')
    verify_receipt_chain(plan,review,release)
    require(len(plan['tasks'])==1 and plan['logical_models_added']==0 and plan['fresh_seed42_no_checkpoint_initialization']is True
        and plan['old_checkpoint_reuse_forbidden']is True,'One operational replacement, never an additional model family')
    task=plan['tasks'][0];require(task['model']=='u_gat_it'and task['index']==0 and task['dataset']=='HEMIT'
        and task['source_sha256']==SOURCE and task['per_task_gpus']==4 and task['code_dir']==ROOT+'/code'
        and task['run_dir']==ROOT+'/runs/u_gat_it'and task['config_sha256']==CONFIG
        and task['scientific_config_sha256']==recipe_digest(cfg)and task['resume_from_existing_checkpoint']is False,
        'Exact released task/config scientific digest differs')
    code=package/'source_snapshot/code';manifest_path=package/'source_manifest.json';manifest=read(manifest_path)
    require(sha(manifest_path)==review['source_manifest_sha256']and manifest['source_sha256']==SOURCE and len(manifest['files'])==780,
        'Complete780-file source freeze required')
    for row in manifest['files']:
        p=code/row['path'];require(not p.is_symlink()and p.resolve().is_relative_to(code.resolve())
            and p.stat().st_size==row['bytes']and sha(p)==row['sha256'],'Immutable native source differs: '+row['path'])
    digest=hashlib.sha256()
    for folder in ['src','scripts','configs/priority_suite','hpc']:
        for p in sorted((code/folder).rglob('*')):
            if p.is_file()and p.suffix in {'.py','.yml','.slurm','.sh'}and'__pycache__'not in p.parts:
                digest.update(str(p.relative_to(code)).encode());digest.update(p.read_bytes())
    require(digest.hexdigest()==SOURCE,'Actual full source fingerprint changed')
    for name,p in [('controller',code/'scripts/run_hemit_expansion.py'),('wrapper',package/'train.slurm'),('deployer',package/'deploy.py'),
                   ('remote_preflight',package/'remote_preflight.py'),('preparer',package/'prepare_campaign.py'),
                   ('compute_storage_forecast',package/'prepared_final/compute_storage_forecast.json')]:
        require(sha(p)==review[name+'_sha256'],'Reviewed execution binding changed: '+name)
    require(sha(package/'prepared_final/policy.json')==review['policy_sha256'],'Reviewed numerical policy changed')
    node=next(n for n in ast.parse((code/'scripts/native_translation_gate.py').read_text()).body
        if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='CAPACITIES'for t in n.targets))
    require(ast.literal_eval(node.value)['u_gat_it']==CAPACITY and review['full_native_parameters']==sum(CAPACITY.values()),
        'Full twoG/fourD native capacity metadata changed')
    minimum=verify_recipe(cfg,policy);pre_path=package/'deployment/preflight_receipt.json';pre=read(pre_path);held_path=package/'actual_held_handoff.json'
    require(sha(held_path)==HELD_HANDOFF,'Actual held/preflight provenance changed')
    held=read(held_path)
    require(sha(pre_path)==held['references']['deployment/preflight_receipt.json']['sha256']
        and held['source_sha256']==SOURCE and held['campaign_sha256']==CAMPAIGN and held['task_job_ids']==[JOB],
        'Actual source/data/asset preflight bytes must match the immutable held handoff')
    require(pre.get('passed')is True and pre['source_sha256']==SOURCE and pre['campaign_sha256']==CAMPAIGN
        and pre['source_files_verified']==780 and pre['paired_paths_verified']==10584 and pre['split_counts']==COUNTS
        and pre['no_models_or_tensors_loaded']is True and len(pre['assets_verified'])==2
        and pre['old_terminal_producer']['passed']is True and len(pre['old_terminal_producer']['both_old_unsafe_files_preserved'])==2
        and all(r['full_sha_checked']is True for r in pre['old_terminal_producer']['both_old_unsafe_files_preserved']),
        'Actual full source/data/assets/old-checkpoint preflight required')
    inspection_path=package/'prepared_final/old_checkpoint_inspection.json';inspection=read(inspection_path)
    require(sha(inspection_path)==policy['old_inspection_sha256']and inspection['safe_checkpoint_count']==0
        and inspection['optimizer_second_moment_overflow_confirmed']is True,'Actual old unsafe-optimizer diagnosis required')
    return dict(task=task,cfg=cfg,minimum=minimum,release=release,paths=[plan_path,review_path,manifest_path,config_path,pre_path,inspection_path,held_path,release_path])


def observed_queue(snapshot,binding):
    stamp=datetime.fromisoformat(snapshot['captured_utc'].replace('Z','+00:00'));released=datetime.fromisoformat(binding['release']['released_utc'].replace('Z','+00:00'))
    require(stamp.tzinfo is not None and stamp>released and snapshot.get('read_only')is True and snapshot.get('no_models_loaded')is True
        and snapshot['queue']['returncode']==0,'Fresh read-only snapshot AFTER actual release required')
    rows=[line.split('|')for line in snapshot['queue']['stdout'].splitlines()if line.strip()]
    require(all(len(r)==7 for r in rows)and len({r[0]for r in rows})==len(rows),'Expanded structured scheduler query required')
    matches=[r for r in rows if r[0]==JOB];require(len(matches)==1,'Actual released UGAT job must be present; no absence-based completion')
    r=matches[0];require(r[2]in {'PENDING','RUNNING'}and re.fullmatch(r'gres/gpu:4(?:\(.*\))?',r[5])
        and not(r[2]=='PENDING'and'JobHeldUser'in r[4]),'Actual released fourGPU queue identity/state differs')
    return dict(job=r[0],state=r[2],reason=r[4],node=r[6],gpus=4,status='queued'if r[2]=='PENDING'else'checking')


def admitted_policy(policy,workspace):
    binding=reviewed_recovery(workspace);result=copy.deepcopy(policy)
    require(RID not in result.get('excluded_runs',{})and 'u_gat_it'in result['models'],'Exact reviewed paper family must already be eligible')
    result['eligible_run_ids']=list(result['eligible_run_ids'])+([RID]if RID not in result['eligible_run_ids']else[])
    result['status_only_run_ids']=sorted(set(result.get('status_only_run_ids',[]))|{RID})
    result['hemit_ugatit_recovery_status_review']=dict(source_sha256=SOURCE,campaign_sha256=CAMPAIGN,source_review_sha256=REVIEW,
        actual_release_receipt_sha256=RELEASE,new_status_only_run_id=RID,operational_replacement_for=OLD_RID,logical_models_added=0,
        final_metrics_authorized=False,gate_pass_not_inferred=True)
    return result


def integrate(workspace,data,runs,register,fresh_run,source,*,snapshot_path=None,policy):
    workspace=Path(workspace);binding=reviewed_recovery(workspace);state=read(workspace/'artifacts/new_datasets_20261125/campaign_state.json')
    path=Path(snapshot_path or state['latest_progress_snapshot']);path=path if path.is_absolute()else workspace/path
    require(path.resolve()==Path(state['latest_progress_snapshot']).resolve()and sha(path)==state['latest_progress_sha256'],
        'Canonical source-bound latest HEMIT snapshot required')
    snapshot=read(path);q=observed_queue(snapshot,binding);old=runs.get(OLD_RID)
    require(old and old.get('model')=='u_gat_it'and old.get('source_sha256')==OLD_SOURCE,'Preserved original D6 run required')
    before=copy.deepcopy(old);current=runs.get(RID)
    require(current is None or current.get('source_sha256')==SOURCE and current.get('config_sha256')==CONFIG
        and not any(current.get(k)for k in ['evaluations','curves','gallery','distributions','gate_passed','training_complete','evaluation_complete','native_adequacy_verified','failure_diagnosis','prior_failed_attempts','operational_recoveries'])
        and (current is None or current.get('last_step')in {None,0}and current.get('last_epoch')is None and current.get('training_hours')in {None,0}and current.get('gpu_hours')in {None,0}),
        'Status-only adapter cannot import or overwrite scientific evidence')
    p=admitted_policy(policy,workspace);cfg=binding['cfg'];status=q['status'];captured=snapshot['captured_utc']
    run=copy.deepcopy(current)if current else fresh_run(RID,'u_gat_it','hemit_dataset')
    run.update(task='he_to_mif',marker=MARKER,target_space='mif',target_channels=list(CHANNELS),seed=42,
        variant='HEMIT · fresh FP64 optimizer recovery · seed42',source_sha256=SOURCE,config_sha256=CONFIG,
        scientific_config_sha256=binding['task']['scientific_config_sha256'],configuration=(workspace/PACKAGE/'prepared_final/configs/u_gat_it.yml').read_text(),
        operational_replacement_for=OLD_RID,logical_models_added=0,fresh_from_scratch=True,initialization_kind='fresh_seed42',
        old_checkpoint_initialization_forbidden=True,training_job=JOB,state='Queued'if status=='queued'else'Training readiness check',
        scheduler_status=q['state'],scheduler_reason=q['reason'],status_as_of=captured,crop_size=256,train_tiles=COUNTS['train'],
        normalization=copy.deepcopy(old['normalization']),native_minimum=binding['minimum'],native_capacity=copy.deepcopy(CAPACITY),
        curve_axis='iteration',curve_protocol=dict(position_units='native outer training iterations',cohort='Full630-field author VAL; numerical mIF channels'),
        curves={},curve_counts={},evaluations=[],gallery=[],distributions={},last_step=0,live_status={},
        production_progress_evidence_imported=False,training_updates_claimed=False,gate_passed=False,
        training_complete=False,evaluation_complete=False,native_adequacy_verified=False,independent_final_qualification_pending=True,
        full_capacity_four_GPU_gate_required=True,four_rank_shared_model_save_resume_proof_required=True,clinical_score_evaluation=False,
        numerical_precision=copy.deepcopy(cfg['paired_protocol']['numerical_implementation']),
        notes='Fresh seed42 numerical recovery keeps FP32 parameters/forward/backward and uses FP64 gradient averaging and Adam moments. Both old optimizer states are unsafe and excluded from initialization. The full1M native schedule precedes positive refinement and fresh8 full validations. Actual four-GPU learning/resume/shared-model proof and full630/945 finals remain pending. No production progress or historical curves are imported here.')
    run['sources']=[source(v,'Reviewed UGAT fresh numerical recovery evidence')for v in binding['paths']]+[source(path,'Fresh post-release scheduler snapshot')]
    campaign=copy.deepcopy(data['hemit_campaign']);require(campaign['model_families']==34,'Existing34 HEMIT logical families required')
    rows=[r for r in campaign['rows']if r['model']=='u_gat_it'];require(len(rows)==1,'One logical UGAT campaign row required')
    rows[0].update(run_id=RID,prior_failed_run_id=OLD_RID,status=status,reason=run['notes'],job=JOB,step=0,
        training_complete=False,evaluated=False,source_sha256=SOURCE,operational_replacement_for=OLD_RID,logical_models_added=0)
    campaign.update(snapshot=captured,counts=dict(Counter(r['status']for r in campaign['rows'])),runs=[r for r in campaign['rows']if r.get('run_id')])
    campaign['completed_models']=campaign['counts'].get('evaluated',0);campaign['unfinished_models']=sum(r['status']!='evaluated'and bool(r.get('run_id'))for r in campaign['rows'])
    gpu=copy.deepcopy(data.get('gpu_activity',{}));jobs=[j for j in gpu.get('jobs',[])if j.get('job')!=JOB]
    jobs.append(dict(job=JOB,run_id=RID,model='u_gat_it',dataset='HEMIT',status=q['state'],reason=q['reason'],gpus=4,
        step=0,kind='native update/resume check',source_sha256=SOURCE,operational_replacement_for=OLD_RID))
    running=[j for j in jobs if j.get('status')=='RUNNING'];gpu.update(snapshot=captured,jobs=jobs,
        own_training_gpus=sum(j['gpus']for j in running if j.get('kind')!='held-out evaluation'),
        own_running_training_jobs=sum(j.get('kind')!='held-out evaluation'for j in running),
        own_evaluation_gpus=sum(j['gpus']for j in running if j.get('kind')=='held-out evaluation'),
        own_running_evaluation_jobs=sum(j.get('kind')=='held-out evaluation'for j in running),
        hemit_running_gpus=sum(j['gpus']for j in running if j.get('dataset')=='HEMIT'),completing_jobs_excluded_from_useful_training=True)
    require(old==before,'Original D6 record changed during recovery overlay')
    register(run);data['hemit_campaign']=campaign;data['gpu_activity']=gpu
    return dict(run=run,campaign=campaign,policy=p,source_sha256=SOURCE,new_run_id=RID,operational_replacement_for=OLD_RID,
        logical_models_added=0,snapshot=captured,scientific_result_authorization=False)
