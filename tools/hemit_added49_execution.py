"""Released HEMIT M2PL/PixRestore execution only; no scientific score authority."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import ast
import copy
import hashlib
import importlib.util
import json
import math
import re

from hemit_dataset_results import CHANNELS, COUNTS, MARKER, read, require, sha

SOURCE = '251eb89faa43286afb2b8778c3a47d578751627b1cbbf285b360f8ffd12a70a1'
CAMPAIGN = '86761e06634785b24435d0c6358552decd36d7c5c54a4cb31cf8fa9691735d79'
REVIEW = 'e59ae9a1018cd0877bd26a721473ff5ca4c6f7a109fe786b5fcc1cee260864ee'
CATALOG_REVIEW = 'be0aa2cc95f9dd891eedb70a7be423cbe95af90a1afa9fd5c2968106faf89b8a'
INSPECTION = '031beec15cba1b1385d485e174c1e4ba17fe659e24aefcbd104f18cf47ff19f0'
CONTROLLER = '8644d4af299d6efb9391a010a2b693030b359fc692b564fdb3b8866bbe8fd626'
PACKAGE = 'artifacts/hemit_added49_native_20261201'
ROOT = '/sofia/projects/2026_059/virtual_staining/hemit_added49_native_continuations_20261201_v1'
MODELS = ('m2plgan', 'pixrestore')
RUN_IDS = {model: 'hemit_added49_native__' + model + '_seed42' for model in MODELS}
PREPARER = 'a1943ffcf3f93038b8669cad2d9b2ca0d8aacc5de9fc77ddbca4646c2027071c'
HEX = re.compile('[0-9a-f]{64}')


def recipe_digest(cfg):
    value = copy.deepcopy(cfg)
    value.pop('_config_path', None)
    value['train'].pop('max_seconds', None)
    for key in ('paired_protocol', 'breast_protocol'):
        value.get(key, {}).pop('status', None)
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def bound(workspace, row):
    path = Path(row['path'])
    path = path if path.is_absolute() else Path(workspace) / path
    require(not path.is_symlink() and path.is_file() and sha(path) == row['sha256'],
            'Immutable released native2 evidence changed')
    return path


def reviewed_binding(workspace):
    import yaml
    workspace = Path(workspace)
    package = workspace / PACKAGE
    plan_path = package / 'prepared_v3/campaign.json'
    review_path = package / 'independent_actual_native2_review_20261203.json'
    catalog_path = workspace / 'artifacts/hemit_expansion_20261127/review/added49_HEMIT_compatibility_20261201.json'
    receipt_path = package / 'prepared_v3/actual_parent_inspection_receipt.json'
    require(sha(plan_path) == CAMPAIGN and sha(review_path) == REVIEW and sha(catalog_path) == CATALOG_REVIEW
            and sha(receipt_path) == INSPECTION and sha(package / 'prepare_campaign_v3.py') == PREPARER,
            'Exact independently reviewed actual native2 packet and parent inspection required')
    plan, review, catalog = read(plan_path), read(review_path), read(catalog_path)
    require(review['passed'] is True and review['source_sha256'] == plan['source_sha256'] == SOURCE
            and review['campaign_sha256'] == CAMPAIGN and review['actual_inspection_four_ranks_verified'] is True
            and review['actual_native_inspection_receipt_sha256'] == INSPECTION
            and review['selected_positions'] == dict(m2plgan=2000, pixrestore=84000)
            and review['actual_new_four_GPU_learned_resume_nine_field_gate_pending'] is True,
            'Actual four-rank parent proof does not authorize a fabricated learned-update gate')
    spec = importlib.util.spec_from_file_location('_native2_preparation_proof', package / 'prepare_campaign_v3.py')
    preparer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preparer)
    preparer.verify_inspection(receipt_path)
    manifest_path = package / 'source_manifest.json'
    manifest = read(manifest_path)
    require(sha(manifest_path) == review['source_inventory_sha256'] and manifest['sha256'] == SOURCE,
            'Full native2 source inventory required')
    code = package / 'source_snapshot/code'
    for name, row in manifest['files'].items():
        path = code / name
        require(not path.is_symlink() and path.resolve().is_relative_to(code.resolve())
                and path.stat().st_size == row['bytes'] and sha(path) == row['sha256'],
                'Reviewed native2 source file changed: ' + name)
    for name, filename in [('controller', 'source_snapshot/code/scripts/run_hemit_added49_native.py'),
                           ('wrapper', 'train.slurm'), ('deployer', 'deploy_v3.py'),
                           ('remote_preflight', 'remote_preflight.py'), ('preparer', 'prepare_campaign_v3.py'),
                           ('compute_storage_forecast', 'prepared_v3/compute_storage_forecast.json')]:
        require(sha(package / filename) == review[name + '_sha256'], 'Reviewed native2 execution binding changed: ' + name)
    controller_path = code / 'scripts/run_hemit_added49_native.py'
    require(sha(controller_path) == CONTROLLER, 'Exact full-capacity native2 gate verifier required')
    tree = ast.parse(controller_path.read_text())
    names = {'valid_sha', 'recipe_digest', 'verify_gate'}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    require({node.name for node in nodes} == names, 'Native2 metadata-only gate verifier functions absent')
    namespace = dict(copy=copy, json=json, hashlib=hashlib, math=math,
                     sha256=lambda p: sha(Path(p)), __file__=str(controller_path))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(controller_path), 'exec'), namespace)
    tasks = {}
    configs = {}
    paths = [plan_path, review_path, catalog_path, receipt_path, manifest_path]
    require(len(plan['tasks']) == 2 and plan['remote_root'] == ROOT and plan['world_size'] == 4,
            'Exactly the two reviewed native continuations required')
    for index, task in enumerate(plan['tasks']):
        model = MODELS[index]
        cfg_path = package / 'prepared_v3/configs' / Path(task['config']).name
        cfg = yaml.safe_load(cfg_path.read_text())
        require(task['index'] == index and task['model'] == model and task['public_run_id'] == RUN_IDS[model]
                and task['source_sha256'] == SOURCE and task['per_task_gpus'] == 4
                and task['code_dir'] == ROOT + '/code' and task['run_dir'] == ROOT + '/runs/' + model
                and sha(cfg_path) == task['config_sha256'] and recipe_digest(cfg) == task['scientific_config_sha256']
                and cfg['data']['task'] == 'he_to_mif' and cfg['data']['target_channels'] == list(CHANNELS)
                and cfg['data']['crop_size'] == 256 and cfg['data']['geometry'] == 'native_pixels'
                and cfg['paired_protocol']['split_counts'] == COUNTS,
                'Exact native2 numerical cohort, task and scientific configuration required')
        require(task['parent_best_step'] == {'m2plgan': 2000, 'pixrestore': 84000}[model]
                and task['parent_step'] == {'m2plgan': 26000, 'pixrestore': 100000}[model]
                and task['native_minimum']['horizon'] == {'m2plgan': 46500, 'pixrestore': 250000}[model]
                and task['native_minimum']['patience'] == 8,
                'Inspected parent positions, native horizons or fresh patience changed')
        tasks[model] = task
        configs[model] = cfg
        paths.append(cfg_path)
    return dict(plan=plan, review=review, catalog=catalog, tasks=tasks, configs=configs,
                verify_gate=namespace['verify_gate'], paths=paths)


def validate_release(release, submission, binding):
    jobs = release.get('task_job_ids')
    require(isinstance(jobs, list) and len(jobs) == 2 and len(set(jobs)) == 2
            and all(isinstance(job, str) and re.fullmatch(r'[0-9]+_[01]', job) for job in jobs)
            and jobs == submission.get('task_job_ids') and release.get('released_utc'),
            'Actual exact native2 ordinary-array release, not a held submission, required')
    require(submission.get('source_sha256') == SOURCE and submission.get('campaign_sha256') == CAMPAIGN,
            'Actual native2 submitted source/campaign differs')
    for name, expected in [('source_sha256', SOURCE), ('campaign_sha256', CAMPAIGN)]:
        require(release.get(name) == expected, 'Released native2 source/campaign differs')
    admission = release.get('storage_admission', {})
    require(admission.get('passed') is True and admission.get('owner_groups', 0) >= 75,
            'Actual complete global storage admission required before native2 publication')
    for index, job in enumerate(jobs):
        require(job.endswith('_' + str(index)), 'Released task order must match the reviewed two-task packet')
    return dict(zip(MODELS, jobs))


def observed_job(snapshot, job):
    require(snapshot.get('read_only') is True and snapshot.get('no_models_loaded') is True
            and snapshot['queue']['returncode'] == 0 and snapshot['accounting']['returncode'] == 0,
            'Fresh successful metadata-only execution capture required')
    queue = [row.split('|') for row in snapshot['queue']['stdout'].splitlines() if row.strip()]
    require(all(len(row) == 7 for row in queue), 'Expanded seven-column queue required')
    matches = [row for row in queue if row[0] == job]
    require(len(matches) <= 1, 'Duplicate native2 queue identity')
    if matches:
        row = matches[0]
        require(row[2] in {'PENDING', 'RUNNING', 'COMPLETING'}
                and re.fullmatch(r'gres/gpu:4(?:\(.*\))?', row[5])
                and not (row[2] == 'PENDING' and 'JobHeldUser' in row[4]),
                'Actually released native4GPU queue identity required')
        return dict(job=job, state=row[2], reason=row[4], node=row[6], gpus=4,
                    status='queued' if row[2] == 'PENDING' else 'checking')
    accounting = [[cell.strip() for cell in row.split('|')] for row in snapshot['accounting']['stdout'].splitlines() if row.strip()]
    matches = [row for row in accounting if len(row) == 4 and row[0] == job]
    require(len(matches) == 1, 'Queue absence alone is not native2 completion evidence')
    state = scheduler_code(matches[0][1])
    require(state in {'FAILED', 'COMPLETED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED'},
            'Explicit native2 terminal accounting required when absent from queue')
    return dict(job=job, state=state, reason=matches[0][2], node=None, gpus=4,
                status='checking' if state == 'COMPLETED' else 'failed')


def scheduler_code(value):
    return value.strip().split()[0].rstrip('+') if isinstance(value, str) and value.strip() else None


def captured_metadata(snapshot, model, section, name):
    row = snapshot['models'][model][section].get(name)
    if row is None:
        return None
    require(model in MODELS and section in {'run', 'gate'} and Path(name).name == name,
            'Only exact native2 run/gate metadata names allowed')
    folder = ROOT + '/runs/' + model if section == 'run' else ROOT + '/technical_gates/' + model + '_HEMIT_DAPI_CD3_panCK'
    require(row.get('path') == folder + '/' + name, 'Technical or other-model metadata cannot become native2 production evidence')
    require(row.get('complete') is True and len(row['text'].encode()) == row['bytes']
            and hashlib.sha256(row['text'].encode()).hexdigest() == row['sha256'],
            'Complete hash-bound native2 JSON metadata required')
    return json.loads(row['text'])


def production_observation(snapshot, model, task, cfg, verify_gate):
    source = captured_metadata(snapshot, model, 'run', 'training_source.json')
    phase = captured_metadata(snapshot, model, 'run', 'launch_state.json')
    status = captured_metadata(snapshot, model, 'run', 'status.json')
    gate = captured_metadata(snapshot, model, 'gate', 'smoke_receipt.json')
    if source is not None:
        require(source.get('source_sha256') == SOURCE and source.get('controller_sha256') == CONTROLLER
                and source.get('scientific_config_sha256') == task['scientific_config_sha256']
                and source.get('code_dir') == ROOT + '/code' and source.get('model') == model
                and source.get('dataset') == 'HEMIT' and source.get('world_size') == 4
                and source.get('parent_public_run_id') == task['parent_public_run_id'],
                'Actual production source/controller/recipe/parent binding differs')
    if phase is not None:
        require(source is not None and phase.get('model') == model and phase.get('dataset') == 'HEMIT'
                and phase.get('phase') in {'gpu_smoke', 'production_training', 'paused_for_requeue', 'held_out_evaluation',
                                          'evaluation_paused_for_requeue', 'evaluation_failed', 'failed', 'complete'},
                'Typed source-bound native2 phase required')
    if gate is not None:
        require(source is not None and recipe_digest(gate['recipe']) == task['scientific_config_sha256'],
                'Gate recipe must bind the actual reviewed native2 production recipe')
        verify_gate(gate, task, cfg)
    if phase is not None and phase['phase'] not in {'gpu_smoke'}:
        require(gate is not None, 'A production phase requires the complete actual native gate')
    step = 0
    if status is not None:
        require(source is not None and gate is not None,
                'Technical gate status is not production progress')
        provenance = captured_metadata(snapshot, model, 'run', 'continuation_provenance.json')
        require(provenance is not None and provenance.get('parent_checkpoint') == task['parent_checkpoint']
                and provenance.get('parent_step') == task['parent_step']
                and provenance.get('copied_parent_history_once') is True
                and provenance.get('historical_stochastic_state_preserved') is True
                and provenance.get('legacy_rng_boundary_disclosed') is False,
                'Actual parent continuation initialization proof required before production progress')
        step = status.get('step', status.get('global_step'))
        require(type(step) is int and step >= task['parent_step'],
                'Actual production position must include its inspected parent')
    return dict(gate_passed=gate is not None, launch_phase=phase['phase'] if phase else None,
                last_step=step, new_optimizer_updates=max(0, step - task['parent_step']),
                production_progress_evidence_imported=status is not None,
                native_training_status_complete=bool(status and status.get('complete') is True))


def admitted_policy(policy, binding):
    value = copy.deepcopy(policy)
    require(set(MODELS) <= set(value['models']), 'Both added native2 methods must already have paper eligibility')
    for rid in RUN_IDS.values():
        require(rid not in value.get('excluded_runs', {}), 'Excluded recipe cannot be promoted by execution evidence')
        if rid not in value['eligible_run_ids']:
            value['eligible_run_ids'].append(rid)
    value['status_only_run_ids'] = sorted(set(value.get('status_only_run_ids', [])) | set(RUN_IDS.values()))
    value['hemit_added49_execution_review'] = dict(source_sha256=SOURCE, campaign_sha256=CAMPAIGN,
        actual_source_review_sha256=REVIEW, actual_parent_inspection_sha256=INSPECTION,
        new_status_only_run_ids=list(RUN_IDS.values()), scores_authorized=False,
        technical_and_parent_scores_imported=False)
    return value


def allocation_kind(phase, row_status):
    if phase in {'held_out_evaluation', 'evaluation_paused_for_requeue'}:
        return 'held-out evaluation', True
    if phase in {'complete', 'failed', 'evaluation_failed'}:
        return 'execution cleanup', False
    return ('native training' if row_status == 'training' else 'native update/resume check'), True


def verify_nonregression(captured, current, execution):
    require(datetime.fromisoformat(captured.replace('Z', '+00:00')) >= datetime.fromisoformat(current['status_as_of'].replace('Z', '+00:00'))
            and execution['last_step'] >= current.get('last_step', 0)
            and (not current.get('gate_passed') or execution['gate_passed']),
            'Native2 refresh must not regress existing current-source execution evidence')


def integrate(workspace, data, runs, register, fresh_run, source, *, policy, snapshot_path=None):
    from refresh_live_results import clean
    workspace = Path(workspace)
    binding = reviewed_binding(workspace)
    pointer = workspace / PACKAGE / 'website_status_20261203/latest.json'
    path = Path(snapshot_path) if snapshot_path else bound(workspace, read(pointer))
    path = path if path.is_absolute() else workspace / path
    snapshot = read(path)
    require(snapshot.get('schema') == 'HEMIT_native2_execution_snapshot_v1', 'Exact native2 execution snapshot schema required')
    release_path = bound(workspace, snapshot['release'])
    submission_path = bound(workspace, snapshot['submission'])
    release, submission = read(release_path), read(submission_path)
    jobs = validate_release(release, submission, binding)
    captured = snapshot['captured_utc']
    require(datetime.fromisoformat(captured.replace('Z', '+00:00')) > datetime.fromisoformat(release['released_utc'].replace('Z', '+00:00')),
            'Native2 execution capture must follow its actual release')
    require(snapshot['actual_campaign_sha256'] == CAMPAIGN and snapshot['actual_source_inventory_sha256'] == sha(workspace / PACKAGE / 'source_manifest.json')
            and snapshot['actual_source_files_verified'] == binding['review']['source_files_verified'],
            'Actual deployed native2 source/campaign bytes differ')
    before = {rid: copy.deepcopy(run) for rid, run in runs.items() if rid not in RUN_IDS.values()}
    campaign = copy.deepcopy(data['hemit_campaign'])
    original_rows = [copy.deepcopy(row) for row in campaign['rows'] if row['model'] not in {*MODELS, 'sheafstain'}]
    require(len(original_rows) == 46 and len({row['model'] for row in original_rows}) == 46,
            'Preserve every original46 HEMIT catalogue decision')
    normalization = copy.deepcopy(runs['hemit_dataset__nafnet_seed42']['normalization'])
    new_rows = []
    gpu = copy.deepcopy(data.get('gpu_activity', {}))
    gpu_jobs = [job for job in gpu.get('jobs', []) if job.get('run_id') not in RUN_IDS.values()]
    for model in MODELS:
        task, cfg, rid = binding['tasks'][model], binding['configs'][model], RUN_IDS[model]
        current = runs.get(rid)
        if current and current.get('evaluations'):
            # This producer has no score authority. Preserve only the exact
            # separately qualified whole result; arbitrary final flags fail.
            from completed_nontraining_finals import validate_public_final
            validate_public_final(current)
            register(copy.deepcopy(current))
            audit = next(row for row in binding['catalog']['decisions'] if row['model'] == model)
            new_rows.append(dict(model=model, name=current['name'], run_id=rid, status='evaluated',
                reason=audit['reason'] + ' Independently qualified full native training and original full630/945 final report.',
                classification='runnable', initial_audit_classification='integration_pending', runnable_HEMIT=True,
                job=current.get('training_job'), step=current['last_step'], training_complete=True, evaluated=True,
                native_parent_inspection_passed=True, actual_gpu_gate_passed=True, source_sha256=SOURCE))
            continue
        observed = observed_job(snapshot, jobs[model])
        execution = production_observation(snapshot, model, task, cfg, binding['verify_gate'])
        require(current is None or current.get('source_sha256') == SOURCE
                and not any(current.get(key) for key in ('evaluations', 'curves', 'gallery', 'distributions', 'training_complete', 'evaluation_complete', 'native_adequacy_verified')),
                'Execution-only importer cannot overwrite scientific results')
        if current:
            verify_nonregression(captured, current, execution)
        run = copy.deepcopy(current) if current else fresh_run(rid, model, 'hemit_dataset')
        row_status = observed['status']
        if execution['launch_phase'] in {'failed', 'evaluation_failed'}:
            row_status = 'failed'
        elif observed['state'] == 'RUNNING' and execution['gate_passed'] and execution['launch_phase'] == 'production_training':
            row_status = 'training'
        state = {'queued': 'Queued', 'training': 'Training', 'failed': 'Failed', 'checking': 'Training / evaluation readiness check'}[row_status]
        reason = ('Full native parent-resumed continuation after actual finite four-rank parent inspection. '
                  'Protect the native minimum and then eight fresh full-validation checks. '
                  'Actual learned/resume/independent9-field gate is required before production; scores await separate complete630/945 qualification.')
        run.update(task='he_to_mif', marker=MARKER, target_space='mif', target_channels=list(CHANNELS), seed=42,
            variant='HEMIT · full native horizon continuation · seed42', source_sha256=SOURCE,
            config_sha256=task['config_sha256'], scientific_config_sha256=task['scientific_config_sha256'],
            configuration=clean((workspace / PACKAGE / 'prepared_v3/configs' / Path(task['config']).name).read_text()),
            training_job=jobs[model], state=state, scheduler_status=observed['state'], scheduler_reason=observed['reason'],
            status_as_of=captured, crop_size=256, train_tiles=COUNTS['train'], normalization=normalization,
            native_minimum=copy.deepcopy(task['native_minimum']), source_parent_run_id=task['parent_public_run_id'],
            parent_step=task['parent_step'], parent_selected_step=task['parent_best_step'], logical_models_added=0,
            continuation_kind='full_state_native_horizon_extension', actual_parent_inspection_passed=True,
            actual_parent_inspection_sha256=INSPECTION, full_capacity_four_GPU_gate_required=True,
            curve_axis='step', curves={}, curve_counts={}, evaluations=[], gallery=[], distributions={},
            training_complete=False, evaluation_complete=False, native_adequacy_verified=False,
            independent_final_qualification_pending=True, clinical_score_evaluation=False,
            final_metrics_authorized=False, historical_parent_scores_imported=False,
            notes=reason, **execution)
        run['sources'] = [source(p, 'Reviewed released native2 HEMIT source/parent evidence') for p in binding['paths']]
        run['sources'] += [source(p, 'Actual native2 release and current execution observation') for p in (release_path, submission_path, path)]
        register(run)
        audit = next(row for row in binding['catalog']['decisions'] if row['model'] == model)
        new_rows.append(dict(model=model, name=run['name'], run_id=rid, status=row_status, reason=audit['reason'] + ' ' + reason,
            classification='runnable', initial_audit_classification='integration_pending', runnable_HEMIT=True,
            job=jobs[model], step=execution['last_step'], training_complete=False, evaluated=False,
            native_parent_inspection_passed=True, actual_gpu_gate_passed=execution['gate_passed'], source_sha256=SOURCE))
        kind, useful = allocation_kind(execution['launch_phase'], row_status)
        gpu_jobs.append(dict(job=jobs[model], run_id=rid, model=model, dataset='HEMIT', status=observed['state'],
                             reason=observed['reason'], gpus=4, step=execution['last_step'],
                             kind=kind, useful_allocation=useful, source_sha256=SOURCE))
    sheaf = next(row for row in binding['catalog']['decisions'] if row['model'] == 'sheafstain')
    require(sheaf['decision'] == 'INCOMPATIBLE_PUBLISHED_OBJECTIVE', 'Defining SheafStain objective exclusion must remain explicit')
    new_rows.append(dict(model='sheafstain', name='SheafStain', run_id=None, status='blocked',
        reason=sheaf['verified_scientific_blocker'], classification='blocked_model', runnable_HEMIT=False,
        initial_audit_classification='incompatible_published_objective', training_complete=False, evaluated=False,
        unchanged_retry_authorized=False, source_and_checkpoints_preserved=True))
    campaign.update(rows=original_rows + new_rows, model_families=36, catalog_methods=49, catalog_families=49, snapshot=captured)
    campaign['runs'] = [row for row in campaign['rows'] if row.get('run_id')]
    campaign['counts'] = dict(Counter(row['status'] for row in campaign['rows']))
    campaign['completed_models'] = campaign['counts'].get('evaluated', 0)
    campaign['unfinished_models'] = sum(bool(row.get('run_id')) and row['status'] != 'evaluated' for row in campaign['rows'])
    campaign['added49_source_review_sha256'] = CATALOG_REVIEW
    require(len(campaign['rows']) == len({row['model'] for row in campaign['rows']}) == 49
            and campaign['catalog_methods'] == campaign['catalog_families'] == 49
            and sum(bool(row.get('run_id')) for row in campaign['rows']) == 36,
            'All49 decisions and36 actually released logical HEMIT families required')
    running = [job for job in gpu_jobs if job.get('status') == 'RUNNING' and job.get('useful_allocation') is not False]
    gpu.update(snapshot=captured, jobs=gpu_jobs,
        own_training_gpus=sum(job['gpus'] for job in running if job.get('kind') != 'held-out evaluation'),
        own_running_training_jobs=sum(job.get('kind') != 'held-out evaluation' for job in running),
        own_evaluation_gpus=sum(job['gpus'] for job in running if job.get('kind') == 'held-out evaluation'),
        own_running_evaluation_jobs=sum(job.get('kind') == 'held-out evaluation' for job in running),
        hemit_running_gpus=sum(job['gpus'] for job in running if job.get('dataset') == 'HEMIT'),
        completing_jobs_excluded_from_useful_training=True)
    require(all(runs[rid] == old for rid, old in before.items()), 'Native2 overlay changed an existing scientific run')
    data['hemit_campaign'] = campaign
    data['gpu_activity'] = gpu
    final_policy = admitted_policy(policy, binding)
    completed = {row['run_id'] for row in new_rows if row.get('evaluated') is True}
    final_policy['status_only_run_ids'] = [rid for rid in final_policy['status_only_run_ids'] if rid not in completed]
    return dict(campaign=campaign, policy=final_policy, new_run_ids=list(RUN_IDS.values()),
                snapshot=captured, scientific_result_authorization=False, source_sha256=SOURCE)
