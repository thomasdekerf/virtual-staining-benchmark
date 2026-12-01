"""Expose every catalog decision and actual HEMIT submissions without scores.

The original final-evaluation importer remains the authority for scored rows.
This overlay only publishes fresh, hash-bound execution and numerical histories.
"""
from collections import Counter
import copy
import csv
import json
from pathlib import Path
import re

from hemit_dataset_results import CHANNELS, COUNTS, MARKER, merge_history, read, require, sha


def verify_catalog_scope(items, names, supplemental):
    decisions={r['model']:r for r in items}
    extra_names=set(names)-set(decisions)
    require(len(items)==len(decisions)==46 and set(decisions)<=set(names)
        and extra_names<=set(supplemental.get('supplemental_model_ids',[]))
        and (not extra_names or re.fullmatch('[0-9a-f]{64}',supplemental.get('supplemental_recipe_review_sha256',''))),
        'Frozen46-family HEMIT audit plus independently reviewed publication supplements required')


def bound(workspace, binding, path_key='path', hash_key='sha256'):
    path=workspace/binding[path_key]
    require(sha(path)==binding[hash_key], 'HEMIT expansion evidence bytes changed: '+str(path))
    return path


def correct_archived_munit_diagnosis(workspace,run,state,source):
    """Replace an earlier safe-resume claim with the actual saved-state finding."""
    failure=next((f for f in state.get('operational_failures',[])
        if f.get('model')=='munit'and f.get('source_sha256')==run.get('source_sha256')),None)
    require(failure and failure.get('optimizer_second_moment_overflow_confirmed')is True
        and failure.get('safe_resume_checkpoint_step')is None,
        'Archived MUNIT failure needs the corrected bound optimizer inspection')
    path=bound(workspace,failure,'checkpoint_inspection_analysis','checkpoint_inspection_analysis_sha256')
    inspection=read(path);checks=inspection.get('checkpoints',[])
    identities={'best2000':'7d1cab8bb45a78b0fb5e05b2f68e5b0ac8bab7863c08f0ec83d020b907174b00',
                'last13000':'98f4e4b04d1103b3aa1fa6cf95e0922f0f25d426d80871fe1237fa3a4b49c728'}
    require(inspection.get('passed')is True and inspection.get('inspection_job')=='1688546'
        and len(checks)==2 and {c.get('label')for c in checks}==set(identities)
        and all(c.get('checkpoint_unchanged')is True
            and c.get('checkpoint',{}).get('sha256')==identities[c['label']]
            and c.get('native_meta_mapping_unambiguous')is True
            and c.get('all_system_parameters_and_buffers_finite_and_expected_shape_dtype')is True
            and c.get('total_positive_Infinity_second_moment_elements',0)>0 for c in checks),
        'Actual unchanged MUNIT checkpoints must show finite model weights and overflowing variance')
    diagnosis=copy.deepcopy(run.get('failure_diagnosis',{}))
    diagnosis.update(safe_resume_checkpoint_step=None,optimizer_second_moment_overflow_confirmed=True,
        model_weights_finite=True,both_saved_optimizer_states_unsafe_to_resume=True,
        first_nonfinite_backward_primitive_identified=False,numerical_cause_identified=False)
    run['failure_diagnosis']=diagnosis
    evidence=source(path,'Actual named-parameter saved Adam overflow inspection')
    if evidence not in run.setdefault('sources',[]):run['sources'].append(evidence)


def queue_rows(snapshot):
    require(snapshot['queue']['returncode']==0, 'HEMIT publication needs a successful fresh queue query')
    rows={}
    for line in snapshot['queue']['stdout'].splitlines():
        fields=line.split('|')
        if len(fields)>=7:
            rows[fields[0]]=dict(job=fields[0],name=fields[1],state=fields[2],reason=fields[4],node=fields[6])
    return rows


def integrate(site,workspace,data,runs,register,fresh_run,source,write):
    root=workspace/'artifacts/hemit_expansion_20261127'
    audit_path=root/'review/full_panel_audit.json'
    pointer_path=root/'site_evidence/latest.json'
    if not audit_path.exists() or not pointer_path.exists():return None
    audit=read(audit_path);items=audit['items']
    decisions={r['model']:r for r in items}
    names={m['id']:m['name'] for m in data['models']}
    supplemental=read(site/'tools/published-models.json')
    verify_catalog_scope(items,names,supplemental)
    manifest_path=bound(workspace,read(pointer_path),'manifest')
    evidence=read(manifest_path)
    snapshot_path=bound(workspace,evidence,'progress_snapshot','progress_sha256')
    snapshot=read(snapshot_path);queue=queue_rows(snapshot)
    captured=snapshot['captured_utc']
    bindings=[source(audit_path,'All46 published-family HEMIT eligibility decisions'),
              source(manifest_path,'Read-only fresh HEMIT text metadata capture'),
              source(snapshot_path,'Current HEMIT scheduler and status snapshot')]
    staged={}
    for row in evidence['files']:
        path=bound(workspace,row,'local_path')
        staged[(row['campaign'],row['model'],row['name'])]=path
    state=read(workspace/'artifacts/new_datasets_20261125/campaign_state.json')
    submitted={}
    registry_path=root/'campaign_registry.json'
    if registry_path.exists():
        registry=read(registry_path)
        from hemit_expansion_final import declared_supersessions
        superseded=declared_supersessions(workspace,registry,runs)
        for entry in registry['campaigns']:
            plan_path=bound(workspace,entry,'campaign','campaign_sha256');plan=read(plan_path)
            receipt_path=bound(workspace,entry,'submission_receipt','submission_sha256');receipt=read(receipt_path)
            require(receipt.get('held_before_review') is True and receipt.get('per_task_gpus')==4,
                    'HEMIT submissions require held four-GPU review')
            jobs=receipt['task_job_ids']
            require(len(jobs)==len(plan['tasks']) and len(set(jobs))==len(jobs),'HEMIT submission/task cardinality changed')
            bindings.extend([source(plan_path,'Frozen HEMIT expansion campaign'),source(receipt_path,'Durable HEMIT expansion job receipt')])
            for task,job in zip(plan['tasks'],jobs):
                if task['model'] in superseded[entry['remote_root']]:continue
                require(task['model'] not in submitted, 'Duplicate HEMIT expansion model')
                submitted[task['model']]=dict(task=task,job=job,campaign=Path(entry['remote_root']).name,plan=plan,prepared=plan_path.parent/'configs'/Path(task['config']).name)
            for dependency in entry.get('storage_dependencies',[]):
                submitted[dependency['model']]['storage_dependency']=dependency
                if dependency.get('resolution'):
                    bindings.append(source(bound(workspace,dependency['resolution']),
                        'Actual automatic resolution of the former storage prerequisite'))
            for recovery in entry.get('operational_replacements',[]):
                proof_path=bound(workspace,recovery,'receipt');proof=read(proof_path)
                if proof['model'] in superseded[entry['remote_root']]:
                    old_task=next(t for t in plan['tasks']if t['model']==proof['model'])
                    require(proof.get('logical_models_added')==0 and proof.get('per_task_gpus')==4
                            and proof.get('source_sha256')==old_task['source_sha256']
                            and proof.get('config_sha256')==old_task['config_sha256'],
                            'Historical operational attempt changed its scientific task')
                    bindings.append(source(proof_path,'Preserved failed attempt before the separately reviewed fresh numerical lineage'))
                    continue
                item=submitted[proof['model']]
                require(proof.get('logical_models_added')==0 and proof.get('per_task_gpus')==4 and proof['source_sha256']==item['task']['source_sha256']
                    and proof['config_sha256']==item['task']['config_sha256'] and proof['original_job']==item['job'],'Runtime repair is not bound to the original scientific task')
                item.update(job=proof['replacement_job'],runtime_recovery=proof)
                bindings.append(source(proof_path,'Source-preserving native operational restart'))
    # Parent+native continuations remain one logical run, with original scores.
    baseline=set(('unet','pix2pix','nafnet','hemit','cut','uformer','bbdm','i2sb'))
    original_jobs={'bbdm':'1678822_6','i2sb':'1663216_7'}
    original_jobs.update(state.get('datasets',{}).get('HEMIT',{}).get('current_operational_job_ids',{}))
    bbdm_candidates=[]
    for recovery in state.get('operational_recoveries',[]):
        if recovery.get('model')=='bbdm':
            proof=read(bound(workspace,recovery,'receipt','receipt_sha256'));bbdm_candidates=proof['task_job_ids']
    if bbdm_candidates:
        original_jobs['bbdm']=next((j for j in bbdm_candidates if queue.get(j,{}).get('state')=='RUNNING'),
            next((j for j in bbdm_candidates if queue.get(j,{}).get('state')=='PENDING' and queue[j].get('reason')!='(Dependency)'),bbdm_candidates[-1]))
        for campaign in snapshot['campaigns']:
            if Path(campaign['root']).name!='hemit_native_schedule_20261125_v1':continue
            for task in campaign['tasks']:
                provenance=task.get('files',{}).get('continuation_provenance.json',{}).get('data',{})
                if task['model']=='bbdm' and provenance.get('not_needed') is True:
                    original_jobs['bbdm']=bbdm_candidates[0]
    rows=[];hemit_jobs=[]
    for model in names:
        if model not in decisions:continue  # Separate reviewed cohorts retain their own dataset scope.
        decision=decisions[model]
        rid=f'hemit_dataset__{model}_seed42'
        run=runs.get(rid)
        task_record=submitted.get(model)
        reason=decision.get('reason',decision.get('eligibility_reason',''))
        if model=='u_frame' and state.get('uframe_data_preparation',{}).get('state')=='FAILED_PHYSICAL_GRID_AUDIT' and not task_record:
            prep=state['uframe_data_preparation']
            observation=bound(workspace,prep,'observation','observation_sha256')
            bindings.append(source(observation,'Actual TRAIN-only U-Frame physical-region preparation failure'))
            reason='The author trainer was recovered and the native adapter passed CPU checks. Preparation read all 3,717 TRAIN fields, but its physical-region overlap audit did not pass. Source/target geometry diagnosis is ongoing before training can start.'
        eligible=decision.get('runnable_HEMIT',False) or bool(task_record)
        status='preparing' if eligible else 'integrating' if decision['classification']=='integration' else 'blocked'
        job=None;production=False
        if model in baseline:
            require(run is not None,'Original HEMIT model disappeared')
            final=bool(run.get('training_complete') and run.get('evaluation_complete'))
            status='evaluated' if final else 'queued'
            if not final:
                job=original_jobs.get(model)
                q=queue.get(job,{})
                status='training' if q.get('state')=='RUNNING' else 'queued'
                campaign='hemit_native_schedule_20261125_v1' if model=='i2sb' or (model=='bbdm' and bbdm_candidates and job==bbdm_candidates[-1]) else 'hemit_benchmark_20261125_v1'
                production=True
        elif task_record:
            task=task_record['task'];job=task_record['job'];campaign=task_record['campaign'];q=queue.get(job,{})
            require(task.get('source_sha256',task_record['plan'].get('source_sha256')),'Expansion source fingerprint missing')
            import yaml
            prepared=task_record['prepared'];require(sha(prepared)==task['config_sha256'],'Prepared expansion configuration changed')
            config=yaml.safe_load(prepared.read_text());protocol=config['paired_protocol']
            require(protocol['target_space']=='mif' and protocol['target_channels']==list(CHANNELS) and protocol['split_counts']==COUNTS and protocol['world_size']==4,'Expansion changed the numerical HEMIT protocol')
            previously_final=bool(run and run.get('training_complete') and run.get('evaluation_complete'))
            from hemit_expansion_final import MUNIT_REPAIR_SOURCE
            if run and run.get('source_sha256')!=task['source_sha256'] and model=='munit':
                require(run.get('source_sha256')=='d6a41bd8c37ed5cf49905f9f888b052851991170fee3c36ff3639b0971d09653'
                        and task['source_sha256']==MUNIT_REPAIR_SOURCE and not previously_final
                        and not any(e.get('rankable')for e in run.get('evaluations',[])),
                        'A fresh MUNIT numerical lineage cannot overwrite a scored trial')
                correct_archived_munit_diagnosis(workspace,run,state,source)
                prior={k:copy.deepcopy(run[k])for k in ['source_sha256','training_job','state','status_as_of',
                    'last_step','curve_axis','curve_counts','failure_diagnosis','operational_recoveries',
                    'training_hours','gpu_hours','sources']if k in run}
                old_csv=site/'dist/downloads'/f'{rid}_curves.csv'
                if old_csv.is_file():
                    archive=old_csv.with_name(f'{rid}_prior_d6a41bd8_curves.csv')
                    require(not archive.exists() or archive.read_bytes()==old_csv.read_bytes(),'Archived failed MUNIT curve bytes changed')
                    if not archive.exists():archive.write_bytes(old_csv.read_bytes())
                    prior['curves_download']=dict(url='downloads/'+archive.name,sha256=sha(archive))
                    with old_csv.open('w',newline='')as handle:
                        csv.writer(handle).writerow(['tag','step_or_epoch','value'])
                run.setdefault('prior_failed_attempts',[]).append(prior)
                for key in ['last_step','last_epoch','position','live_status','failure_diagnosis','operational_recoveries',
                            'training_hours','gpu_hours','allocation_segments','time_definition','native_adequacy']:
                    run.pop(key,None)
                run.update(curves={},curve_counts={},compute_complete=False,gate_passed=False)
            run=register(run or fresh_run(rid,model,'hemit_dataset',name=names[model]))
            schedule=protocol['native_schedule_continuation']
            minimum=schedule.get('minimum') or dict(kind='updates',horizon=schedule['horizon'],patience=schedule['fresh_full_validation_patience'],guard_field=schedule['guard'])
            newly_integrated=decision['classification']=='integration'
            catalog=task['trainer']=='virtual_staining.train_native_translation'
            curve_axis=task.get('curve_axis', 'iteration' if catalog else 'epoch' if task['trainer'] in {'virtual_staining.train_pyramid','virtual_staining.train_uframe'} else 'step')
            if newly_integrated:
                reason='Native published architecture and complete objectives added and independently reviewed; real four-GPU training/resume checks precede production. '+('Evaluation uses a fixed preregistered latent without target-reference conditioning.' if model in {'munit','stargan_v2'} else 'Deterministic source-only evaluation without target-reference conditioning.')
                if model=='registain':
                    reason+=' The HEMIT adaptation uses three H&E input channels and three numerical fluorescence targets; the paper uses two autofluorescence input channels and an H&E target.'
                if model=='munit'and task['source_sha256']==MUNIT_REPAIR_SOURCE:
                    reason+=' Fresh seed42 numerical recovery uses FP32 model parameters/forward/backward and FP64 gradient averaging plus native Adam accumulation. All native losses, coupled weight decay, learning rate and the1M reference are preserved; old corrupted optimizer states are not reused.'
                meta=next(m for m in data['models'] if m['id']==model)
                meta['implementation']='Full native published implementation; HEMIT training submitted'
                meta['notes']=reason
            run.update(task='he_to_mif',marker=MARKER,target_space='mif',target_channels=list(CHANNELS),
                       seed=42,variant='HEMIT numerical mIF · native published method · seed42',
                       crop_size=256,train_tiles=COUNTS['train'],training_job=job,
                       source_sha256=task.get('source_sha256',task_record['plan'].get('source_sha256')),
                       sources=list(bindings)+[source(prepared,'Frozen HEMIT published-method configuration')],configuration=prepared.read_text(),config_sha256=task['config_sha256'],
                       native_minimum=minimum,curve_axis=curve_axis,
                       normalization=copy.deepcopy(runs['hemit_dataset__unet_seed42']['normalization']),
                       curve_protocol=dict(position_units='native outer training iterations' if curve_axis=='iteration' else 'completed native epochs' if curve_axis=='epoch' else 'optimizer updates',
                           cohort='Full630-field author VAL; normalized numerical mIF channels',inherited_parent_deduplicated=True),
                       training_complete=previously_final,evaluation_complete=previously_final,
                       notes=reason,clinical_score_evaluation=False)
            if task_record.get('runtime_recovery'):
                repair=task_record['runtime_recovery'];run['operational_recoveries']=[dict(original_job=repair['original_job'],replacement_job=repair['replacement_job'],
                    reason=repair.get('public_reason','Missing Mamba library in generic container; restarted unchanged model/data with the existing native Mamba runtime'),runtime=repair['runtime'],logical_models_added=0)]
                if repair.get('public_reason'):reason+=' '+repair['public_reason']
            if task_record.get('storage_dependency'):
                run['storage_dependency']=task_record['storage_dependency']
                reason+=' '+task_record['storage_dependency']['reason']
            if model=='u_frame' and q.get('state')=='PENDING' and 'JobHeldUser' in q.get('reason',''):
                reason+=' Full TRAIN data preparation passed. This four-GPU submission is held until fresh shared checkpoint-storage admission passes; production training has not started.'
                run['notes']=reason
            status='evaluated' if previously_final else 'checking' if q.get('state')=='RUNNING' else 'queued'
        if run is not None and status!='evaluated' and job:
            q=queue.get(job,{})
            files={name:path for (c,m,name),path in staged.items() if c==campaign and m==model}
            saved=read(files['status.json']) if 'status.json'in files else {}
            launch=read(files['launch_state.json']) if 'launch_state.json'in files else {}
            production=production or launch.get('phase') in {'production','production_training','training','held_out_evaluation','evaluation','complete'} or bool(saved)
            if q.get('state')=='RUNNING':status='training' if production else 'checking'
            if 'failure.json'in files and q.get('state')!='RUNNING':status='failed';reason=read(files['failure.json']).get('error','Native training check failed; diagnosis required')
            if launch.get('phase') in {'failed','evaluation_failed'} and q.get('state') not in {'RUNNING','PENDING'}:
                status='failed';reason='The native controller recorded a failure; its saved job log requires diagnosis.'
            saved_state_failure=next((f for f in state.get('operational_failures',[])if f.get('model')==model
                and f.get('source_sha256')==run.get('source_sha256')
                and f.get('job')==job and f.get('state')in {'SAVED_ADAM_PREFLIGHT_FAILED_AFTER_FINITE_TRAINING',
                    'SAVED_ADAM_SECOND_MOMENT_OVERFLOW_CONFIRMED_REPAIR_REQUIRED'}),None)
            if saved_state_failure and q.get('state')not in {'RUNNING','PENDING'}:
                proof=bound(workspace,saved_state_failure,'failure_observation','failure_observation_sha256')
                actual=read(proof)
                require('FAILED|1:0'in actual.get('accounting','')and any('Actual finite Adam moments must match'in line for line in actual.get('tail',[])),
                    'Actual saved-state failure needs failed accounting and the native guard traceback')
                status='failed'
                reason='U-GAT-IT logged finite training through10,000 updates, then failed the saved Adam type/shape/finiteness check after its training segment. Both production checkpoints are preserved. A read-only inspection is diagnosing the exact predicate before a safe resume or repair can be selected.'
                run['notes']=reason
                run['failure_diagnosis']=dict(kind='saved_optimizer_preflight_failure',last_finite_logged_step=10000,
                    saved_checkpoint_step=10001,safe_resume_checkpoint_step=None,exact_failed_predicate_identified=False)
                run['sources']=run.get('sources',[])+[source(proof,'Actual U-GAT-IT failed accounting and post-segment saved-Adam guard traceback')]
                if saved_state_failure.get('optimizer_second_moment_overflow_confirmed')is True:
                    inspection=bound(workspace,saved_state_failure,'checkpoint_inspection_analysis','checkpoint_inspection_analysis_sha256')
                    facts=read(inspection)
                    checkpoint_hashes={'3fcf43efbd7f23f29a5da48103825530af10553aa6f6fa9ea263d90e1b1b6f81',
                                       '1eba7d59ed2d325a5096b102cbd535c88cc8ba4f78870f17bc733205c0892eee'}
                    require(facts.get('passed')is True and facts.get('inspection_job')=='1689327'
                        and facts.get('safe_checkpoint_count')==0 and len(facts.get('checkpoints',[]))==2
                        and {c.get('checkpoint_sha256')for c in facts['checkpoints']}==checkpoint_hashes
                        and all(c.get('checkpoint_unchanged')is True and c.get('model_weights_finite')is True
                            and c.get('native_meta_mapping_unambiguous')is True
                            and c.get('positive_Infinity_second_moment_elements',0)>0 for c in facts['checkpoints']),
                        'U-GAT-IT optimizer diagnosis needs the actual complete read-only inspection')
                    reason='U-GAT-IT stopped after10,000 finite logged updates. Read-only inspection confirmed infinite FP32 generator Adam variance in both best4,000 and last10,001 checkpoints. Model weights and first moments are finite, but neither optimizer state is safe to resume. The first original backward primitive remains unidentified; a numerical repair is required.'
                    run['notes']=reason
                    run['failure_diagnosis'].update(optimizer_second_moment_overflow_confirmed=True,
                        model_weights_finite=True,both_saved_optimizer_states_unsafe_to_resume=True,
                        exact_failed_predicate_identified=True,first_original_backward_primitive_identified=False)
                    run['sources'].append(source(inspection,'Actual U-GAT-IT named-parameter saved Adam variance overflow inspection'))
            repaired_failure=next((f for f in state.get('operational_failures',[])if f.get('model')==model
                and f.get('source_sha256')==run.get('source_sha256')and f.get('job')==job
                and f.get('state')=='NUMERICAL_GUARD_FAILURE_IN_FP64_PRODUCTION'),None)
            if repaired_failure and q.get('state')not in {'RUNNING','PENDING'}:
                proof=bound(workspace,repaired_failure,'failure_observation','failure_observation_sha256');actual=read(proof)
                require('FAILED|1:0'in actual.get('accounting','')and any('Nonfinite or invalid MUNIT FP32 parameter/gradient or FP64 Adam state before update'in line for line in actual.get('tail',[])),
                    'Actual numerical recovery failure needs failed accounting and its native pre-update guard')
                status='failed'
                reason='MUNIT passed its four-GPU native learning/resume check, but fresh production stopped at the FP32 parameter/gradient or FP64 Adam pre-update guard after1,450 finite logged updates. The1,000-update checkpoint is preserved; the exact failing tensor and a safe resume require private diagnosis. Further unchanged production retries have stopped.'
                run['notes']=reason
                run['failure_diagnosis']=dict(kind='FP64_production_preupdate_guard_failure',last_finite_logged_step=1450,
                    saved_checkpoint_step=1000,safe_resume_checkpoint_step=None,exact_failed_predicate_identified=False,
                    actual_native_GPU_gate_passed=True,further_unchanged_retries_stopped=True)
                run['sources']=run.get('sources',[])+[source(proof,'Actual fresh FP64 MUNIT production guard failure after its successful native GPU gate')]
            numerical=next((f for f in state.get('operational_failures',[]) if f.get('model')==model
                and f.get('source_sha256','d6a41bd8c37ed5cf49905f9f888b052851991170fee3c36ff3639b0971d09653')==run.get('source_sha256')
                and f.get('state')=='NUMERICAL_FAILURE_RECURRED_AFTER_SINGLE_CONTROLLED_RETRY'),None)
            if numerical and status=='failed':
                proof_path=bound(workspace,numerical,'failure_observation','failure_observation_sha256')
                reason='MUNIT hit a nonfinite generator gradient again after 13,300 updates. Its saved 13,000-update checkpoint is preserved. Further unchanged retries have stopped while the numerical cause is investigated.'
                if numerical.get('full_resume_validation_passed')is False:
                    resume_proof=bound(workspace,numerical,'resume_preflight_failure_audit','resume_preflight_failure_audit_sha256')
                    reason+=' A private replay stopped before any update because the saved Adam state failed its type/shape/finiteness check. A safe full resume point has not been verified.'
                    run['sources']=run.get('sources',[])+[source(resume_proof,'Actual saved-Adam preflight failure before private replay')]
                if numerical.get('optimizer_second_moment_overflow_confirmed')is True:
                    inspection=bound(workspace,numerical,'checkpoint_inspection_analysis','checkpoint_inspection_analysis_sha256')
                    reason='MUNIT failed after 13,300 updates. Read-only inspection confirmed infinite FP32 generator Adam variance values in both the saved 2,000-update best and 13,000-update last checkpoints. Model weights are finite, but neither optimizer state is safe to resume. A fresh restart with reviewed higher-precision optimizer accumulation is being prepared; no repair success or score is claimed.'
                    run['sources']=run.get('sources',[])+[source(inspection,'Actual named-parameter saved Adam overflow inspection')]
                run['notes']=reason
                run['failure_diagnosis']=dict(kind='recurrent_nonfinite_generator_gradient',last_finite_logged_step=13300,
                    failure_step_window_inclusive=numerical['failure_step_window_inclusive'],saved_checkpoint_step=13000,
                    safe_resume_checkpoint_step=numerical.get('safe_resume_checkpoint_step',13000),
                    further_unchanged_retries_stopped=True,numerical_cause_identified=False)
                run['sources']=run.get('sources',[])+[source(proof_path,'Actual recurrent MUNIT failure log and preserved production checkpoint evidence')]
            run.update(state={'training':'Training','checking':'Training readiness check','queued':'Queued','failed':'Failed / diagnosis pending'}[status],
                       scheduler_status=q.get('state','Not in active queue'),scheduler_reason=q.get('reason'),
                       training_job=job,status_as_of=captured,live_status=saved,training_complete=False,evaluation_complete=False)
            if saved:run['last_step']=saved.get('step',saved.get('global_step'));run['last_epoch']=saved.get('epoch')
            if 'config.yml'in files:
                run['configuration']=files['config.yml'].read_text();run['config_sha256']=sha(files['config.yml'])
                import yaml
                config=yaml.safe_load(run['configuration'])
                run['curve_axis']='epoch' if task_record and task_record['task'].get('trainer') in {'virtual_staining.train_pyramid','train_pyramid'} else run.get('curve_axis','step')
            if 'history.jsonl'in files:
                history=[files['history.jsonl']]
                parent=staged.get(('hemit_benchmark_20261125_v1',model,'history.jsonl'))
                if model in {'i2sb','bbdm'} and campaign=='hemit_native_schedule_20261125_v1' and parent:history.insert(0,parent)
                axis=run.get('curve_axis','step')
                run['curves']=merge_history(history,axis);run['curve_counts']={k:len(v) for k,v in run['curves'].items()}
                with (site/'dist/downloads'/f'{rid}_curves.csv').open('w',newline='') as handle:
                    writer=csv.writer(handle);writer.writerow(['tag','step_or_epoch','value'])
                    writer.writerows([tag,x,y] for tag,points in run['curves'].items() for x,y in points)
            run['sources']=run.get('sources',[])+[source(path,'Fresh HEMIT '+name) for name,path in files.items()]
            hemit_jobs.append(dict(job=job,run_id=rid,model=model,dataset='HEMIT',status=q.get('state','Not in active queue'),gpus=4,
                                   step=run.get('last_step'),reason=q.get('reason'),kind='training' if production else 'native update/resume check'))
        rows.append(dict(model=model,name=names[model],run_id=rid if run else None,status=status,reason=reason,
                         classification='implemented_after_audit' if task_record and decision['classification']=='integration' else decision['classification'],initial_audit_classification=decision['classification'],runnable_HEMIT=eligible,job=job,
                         step=run.get('last_step') if run else None,quality_note=run.get('quality_note') if run else None,
                         training_complete=status=='evaluated',evaluated=status=='evaluated'))
    counts=dict(Counter(row['status'] for row in rows))
    campaign=data['hemit_campaign']|dict(snapshot=captured,model_families=len(baseline|set(submitted)),catalog_families=46,
        completed_models=counts.get('evaluated',0),unfinished_models=sum(row['status']!='evaluated' and bool(row['run_id']) for row in rows),
        counts=counts,rows=rows,runs=[row for row in rows if row['run_id']],sources=bindings,
        download='data/hemit-dataset.json',note='All46 methods in the frozen HEMIT audit are accounted for. Additional reviewed cohorts keep their own publication and dataset eligibility evidence. Preparation and blockers are explicit; only actual submitted runs enter the benchmark. Native GPU checks precede production. Final scores require adequate training and complete VAL630/TEST945 evaluation.')
    data['hemit_campaign']=campaign;write(site/'dist/data/hemit-dataset.json',campaign)
    gpu=data.get('gpu_activity',{});jobs=[]
    for old in gpu.get('jobs',[]):
        if old.get('dataset')=='HEMIT':continue
        old=dict(old);q=queue.get(old['job'])
        if q:old.update(status=q['state'],reason=q['reason'],progress_snapshot_is_older=True)
        elif old.get('status') in {'RUNNING','PENDING','COMPLETING'}:old.update(status='Not in active queue',reason='Fresh scheduler does not list this job; no completion inferred')
        jobs.append(old)
    jobs.extend(hemit_jobs)
    running=[j for j in jobs if j['status']=='RUNNING']
    gpu.update(snapshot=captured,jobs=jobs,own_training_gpus=sum(j['gpus'] for j in running if j.get('kind')!='held-out evaluation'),
               own_running_training_jobs=sum(j.get('kind')!='held-out evaluation' for j in running),
               own_evaluation_gpus=sum(j['gpus'] for j in running if j.get('kind')=='held-out evaluation'),own_running_evaluation_jobs=0,
               hemit_running_gpus=sum(j['gpus'] for j in hemit_jobs if j['status']=='RUNNING'),
               completing_jobs_excluded_from_useful_training=True)
    limits_path=root/'scheduler/fresh_limits.json'
    if limits_path.exists():
        limits=read(limits_path);nodes=[]
        for command in limits['commands']:
            if command['command'][:2]!=['scontrol','show'] or command['command'][2] not in {'node','nodes'}:continue
            require(command['returncode']==0,'HEMIT GPU capacity query failed')
            for line in command['stdout'].splitlines():
                fields=dict(re.findall(r'(\w+)=([^ ]+)',line))
                if not fields.get('NodeName','').startswith('acc'):continue
                total=re.search(r'(?:^|,)gres/gpu=(\d+)',fields.get('CfgTRES',''))
                allocated=re.search(r'(?:^|,)gres/gpu=(\d+)',fields.get('AllocTRES',''))
                total=int(total.group(1)) if total else 0;allocated=int(allocated.group(1)) if allocated else 0
                usable=not any(tag in fields['State'] for tag in ('DOWN','DRAIN','NOT_RESPONDING','FAIL','RESERVED'))
                nodes.append(dict(name=fields['NodeName'],state=fields['State'],gpus=total,allocated_gpus=allocated,free_gpus=max(0,total-allocated) if usable else 0,usable=usable))
        require(len(nodes)==22,'HEMIT needs every H200 node in the capacity snapshot')
        gpu['partition']=dict(name='zen4_h200',physical_gpus=sum(n['gpus'] for n in nodes),
            schedulable_gpus=sum(n['gpus'] if n['usable'] else n['allocated_gpus'] for n in nodes),
            allocated_gpus=sum(n['allocated_gpus'] for n in nodes),free_schedulable_gpus=sum(n['free_gpus'] for n in nodes),
            allocated_on_draining_nodes=sum(n['allocated_gpus'] for n in nodes if not n['usable']),
            largest_free_gpus_per_node=max(n['free_gpus'] for n in nodes),nodes=nodes,snapshot=limits['captured_utc'])
        gpu['sources']=gpu.get('sources',[])+[source(limits_path,'Current H200 partition, user association and normal QOS limits')]
    gpu['limits'].update(new_campaign_artificial_concurrency_cap=None,hemit_additional_submitted_models=len(submitted),hemit_catalog_methods_accounted=46,
                         memory_per_cpu_mb=7712,user_association_finite_gpu_limit_reported=False,normal_qos_finite_gpu_limit_reported=False,
                         inherited_project_limits_fully_visible=False,remaining_credit_balance_verified=False)
    data['gpu_activity']=gpu;write(site/'dist/data/gpu-activity.json',gpu)
    return campaign
