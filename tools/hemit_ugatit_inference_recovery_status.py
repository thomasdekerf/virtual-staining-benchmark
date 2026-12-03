"""One reviewed fresh UGAT execution lineage; no score or curve authority.

The original D6 and failed7765 records stay intact. A new status-only record refers to the actual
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
from refresh_live_results import clean

RID='hemit_dataset__u_gat_it_inference_recovery_seed42'
OLD_RID='hemit_dataset__u_gat_it_fp64_recovery_seed42'
JOB='1699685_0'
SOURCE='0cfbdac7d6921d2647afd6c0238519f69b7902b94f5bdcd6ef65965153675fba'
OLD_SOURCE='7765dc8f4ff8a736c96ed309658ecc604ef493207958a56868402277c8a55e48'
UNSAFE_SOURCE='d6a41bd8c37ed5cf49905f9f888b052851991170fee3c36ff3639b0971d09653'
CAMPAIGN='fd68cac5e137f0b1f62567ff920ebcd66265def1519a0d65429d012e41594c52'
REVIEW='ca2fe1219d1f577e59f371f54e0f75b129a62d53993177bfd2762cb9d22eaa25'
RELEASE='e4f0f68c54882e7d152aa4513b995d1978d99f1cfad834a3249e11446a57d51e'
OBSERVATION_PATH='artifacts/hemit_expansion_20261127/progress/heartbeat_20261203_ugatit_inference_recovery/ugatit_observation_20261203T085337Z.json'
OBSERVATION_SHA='0e40207bf0a8b06b788615ad013cc2c24feabb49a3eb1e8ff24392c5cee76dcf'
CONFIG='194261a47ce54248280d95356160528174497c292cca462723026e0717812aa3'
ROOT='/sofia/projects/2026_059/virtual_staining/hemit_ugatit_inference_factory_recovery_20261203_v1'
PACKAGE='artifacts/hemit_expansion_20261127/ugatit_inference_factory_recovery_20261203'
RELEASE_PATH='artifacts/hemit_expansion_20261127/ugatit_inference_factory_recovery_20261203/release_20261203/release_receipt.json'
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
        and lineage['previous_source_sha256']==UNSAFE_SOURCE and lineage['old_checkpoint_initialization_forbidden']is True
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
    import importlib.util
    import yaml
    workspace=Path(workspace);package=workspace/PACKAGE
    plan_path=package/'prepared_final/campaign.json';review_path=package/'independent_source_review.json'
    config_path=package/'prepared_final/configs/u_gat_it.yml';release_path=workspace/RELEASE_PATH
    require(sha(plan_path)==CAMPAIGN and sha(review_path)==REVIEW and sha(config_path)==CONFIG and sha(release_path)==RELEASE,
            'Exact independently reviewed and actually released inference recovery required')
    plan,review,release=read(plan_path),read(review_path),read(release_path)
    require(sha(package/'deploy.py')=='a5ba5d25fea35c8fa8603a5e55383ae819070d41ef2e32999062e27d360802e1',
            'Frozen metadata-only deployment verifier changed')
    spec=importlib.util.spec_from_file_location('ugatit_inference_recovery_deployment',package/'deploy.py')
    deployment=importlib.util.module_from_spec(spec);spec.loader.exec_module(deployment)
    deployment.verify(package/'prepared_final',package/'source_snapshot/code',package,package/'source_manifest.json',review_path)
    verify_receipt_chain(plan,review,release)
    require(review['inference_factory_operational_correction_only'] is True and review['previous_source_sha256']==OLD_SOURCE
            and review['full_native_learned_parameters']==sum(CAPACITY.values())==670761088,
            'Five-line configuration correction cannot change native math or capacity')
    task=plan['tasks'][0];cfg=yaml.safe_load(config_path.read_text());policy=read(package/'prepared_final/policy.json')
    require(task['public_run_id']==RID and task['source_sha256']==SOURCE and task['config_sha256']==CONFIG
            and task['scientific_config_sha256']==recipe_digest(cfg) and task['resume_from_existing_checkpoint'] is False,
            'Fresh released task/scientific configuration changed')
    minimum=verify_recipe(cfg,policy)
    pre_path=package/'deployment/preflight_receipt.json';submission_path=package/'deployment/submit-held_receipt.json'
    pre,submission=read(pre_path),read(submission_path)
    require(sha(pre_path)=='6d155ed14100bb1506e2fc437927defdf8bfb7e78a3a1c2cf72493bc50db1ef1'
            and sha(submission_path)=='f65d24f3caacbcad79ce35814060664aad0b3234076b8b64a25a02427815ceb0'
            and submission['task_job_ids']==[JOB] and submission['source_sha256']==SOURCE and submission['campaign_sha256']==CAMPAIGN,
            'Actual corrected full preflight and held submission required')
    require(pre.get('passed') is True and pre['source_sha256']==SOURCE and pre['campaign_sha256']==CAMPAIGN
            and pre['source_files_verified']==780 and pre['paired_paths_verified']==10584 and pre['split_counts']==COUNTS
            and pre['no_models_or_tensors_loaded'] is True and len(pre['assets_verified'])==2
            and pre['old_terminal_producer']['passed'] is True
            and len(pre['old_terminal_producer']['both_old_unsafe_files_preserved'])==2
            and all(r['full_sha_checked'] is True for r in pre['old_terminal_producer']['both_old_unsafe_files_preserved']),
            'Actual full original source/data/metric assets and protected D6 states required')
    prior=pre['inference_factory_predecessor'];portable=prior['portable_GPFS_identity_correction']
    require(prior['passed'] is True and prior['source_sha256']==OLD_SOURCE and prior['job']=='1695406_0'
            and prior['source_files_verified']==780 and prior['previous_independent_gate_passed'] is False
            and prior['previous_production_started'] is False and len(prior['technical_checkpoint_identities'])==2
            and portable['original_policy_unchanged'] is True
            and portable['same_host_device_and_full_stat_before_after_equal'] is True,
            'Preserved failed7765 lineage and portable-only GPFS correction proof required')
    portable_review=package/'portable_metadata_v2_review.json'
    require(sha(portable_review)=='103df2047a32e6a06eb9678ca24a1383c818b983875aed7a428f8f2591cf05b6'
            and read(portable_review)['passed'] is True, 'Independent metadata-only device correction review required')
    return dict(task=task,cfg=cfg,minimum=minimum,release=release,paths=[plan_path,review_path,config_path,
        package/'source_manifest.json',pre_path,submission_path,portable_review,release_path])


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
    result['hemit_ugatit_inference_recovery_status_review']=dict(source_sha256=SOURCE,campaign_sha256=CAMPAIGN,source_review_sha256=REVIEW,
        actual_release_receipt_sha256=RELEASE,job=JOB,new_status_only_run_id=RID,operational_replacement_for=OLD_RID,
        previous_source_sha256=OLD_SOURCE,original_unsafe_source_sha256=UNSAFE_SOURCE,prior_failed_run_id=OLD_RID,logical_models_added=0,
        final_metrics_authorized=False,gate_pass_not_inferred=True)
    return result


def integrate(workspace,data,runs,register,fresh_run,source,*,snapshot_path=None,policy):
    workspace=Path(workspace);binding=reviewed_recovery(workspace);state=read(workspace/'artifacts/new_datasets_20261125/campaign_state.json')
    path=Path(snapshot_path or state['latest_progress_snapshot']);path=path if path.is_absolute()else workspace/path
    require(path.resolve()==Path(state['latest_progress_snapshot']).resolve()and sha(path)==state['latest_progress_sha256'],
        'Canonical source-bound latest HEMIT snapshot required')
    snapshot=read(path);q=observed_queue(snapshot,binding)
    observed_path=workspace/OBSERVATION_PATH
    require(sha(observed_path)==OBSERVATION_SHA,'Actual post-release new-root metadata observation required')
    observation=read(observed_path)
    require(observation.get('read_only') is True and observation.get('no_models_loaded') is True
            and observation.get('no_checkpoint_payload_read') is True and observation['actual_source_sha256']==SOURCE,
            'Read-only current-source metadata required')
    stamp=datetime.fromisoformat(snapshot['captured_utc'].replace('Z','+00:00'))
    observed=datetime.fromisoformat(observation['captured_utc'].replace('Z','+00:00'))
    require(0<=(observed-stamp).total_seconds()<=600,'Current canonical queue and post-release metadata must be within ten minutes')
    manifest=read(workspace/PACKAGE/'source_manifest.json')
    require(observation['source_files_verified']=={r['path']:dict(bytes=r['bytes'],sha256=r['sha256'])for r in manifest['files']},
            'All780 actual deployed current-source bytes must match')
    for name,digest in [('campaign.json',CAMPAIGN),('independent_source_review.json',REVIEW),('preflight.json','6d155ed14100bb1506e2fc437927defdf8bfb7e78a3a1c2cf72493bc50db1ef1'),('submission.json','f65d24f3caacbcad79ce35814060664aad0b3234076b8b64a25a02427815ceb0')]:
        require(observation['metadata'][name].get('sha256')==digest,'Actual released metadata changed: '+name)
    require(observation['metadata']['runs/u_gat_it/status.json']['exists'] is False
            and observation['metadata']['runs/u_gat_it/history.jsonl']['exists'] is False,
            'Actual production metadata is now available; extend the separately reviewed progress importer before exporting this lineage')
    old=runs.get(OLD_RID)
    require(old and old.get('model')=='u_gat_it'and old.get('source_sha256')==OLD_SOURCE,'Preserved previous7765 failed-gate record required')
    before=copy.deepcopy(old);current=runs.get(RID)
    require(current is None or current.get('source_sha256')==SOURCE and current.get('config_sha256')==CONFIG
        and not any(current.get(k)for k in ['evaluations','curves','gallery','distributions','gate_passed','training_complete','evaluation_complete','native_adequacy_verified','failure_diagnosis','prior_failed_attempts','operational_recoveries'])
        and (current is None or current.get('last_step')in {None,0}and current.get('last_epoch')is None and current.get('training_hours')in {None,0}and current.get('gpu_hours')in {None,0}),
        'Status-only adapter cannot import or overwrite scientific evidence')
    p=admitted_policy(policy,workspace);cfg=binding['cfg'];status=q['status'];captured=snapshot['captured_utc']
    run=copy.deepcopy(current)if current else fresh_run(RID,'u_gat_it','hemit_dataset')
    run.update(task='he_to_mif',marker=MARKER,target_space='mif',target_channels=list(CHANNELS),seed=42,
        variant='HEMIT · full-config inference recovery · seed42',source_sha256=SOURCE,config_sha256=CONFIG,
        scientific_config_sha256=binding['task']['scientific_config_sha256'],configuration=clean((workspace/PACKAGE/'prepared_final/configs/u_gat_it.yml').read_text()),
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
        notes='Fresh seed42 operational recovery passes the full numerical configuration to independent inference; native FP32 forward/backward and FP64 gradient averaging/Adam are unchanged. The original D6 best4000 and last10001 optimizer states are unsafe. The separate failed7765 gate states are preserved as technical evidence and are also excluded from initialization. The full1M native schedule precedes positive refinement and fresh8 full validations. Actual four-GPU learning/resume/shared-model proof and full630/945 finals remain pending. No production progress or historical curves are imported here.')
    run['sources']=[source(v,'Reviewed UGAT fresh numerical recovery evidence')for v in binding['paths']]+[source(path,'Fresh post-release scheduler snapshot'),source(observed_path,'Actual post-release source/gate/production metadata')]
    campaign=copy.deepcopy(data['hemit_campaign']);require(campaign['model_families']in {34,36},'Original34 or explicit added2 HEMIT logical families required')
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
    require(old==before,'Previous failed7765 record changed during recovery overlay')
    register(run);data['hemit_campaign']=campaign;data['gpu_activity']=gpu
    return dict(run=run,campaign=campaign,policy=p,source_sha256=SOURCE,new_run_id=RID,operational_replacement_for=OLD_RID,
        logical_models_added=0,snapshot=captured,scientific_result_authorization=False)
