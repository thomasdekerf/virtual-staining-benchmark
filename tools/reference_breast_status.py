"""Status only for fourteen reviewed native epoch-reference migrations."""
import copy
import math
import re
from pathlib import Path

from architecture_catalog import create_run
from breast_campaign_results import DATASETS, apply_status, read, require, sha
from native_breast_status import native_digest

REVIEW_SHA256 = '630a33c71f08633ca78ca5344605a4d2b407319040c7890a23d3687e728993c3'
SOURCE_SHA256 = '6043d7022ea6193f1364c6ed77c72aec2df3b34db8d9c4f4ea6fda8c67212795'
CAMPAIGN_SHA256 = '02c4c8d135e38bfeb57ea9882bab8ade2c04645957fa916af01d65104293472b'
CONTROL_SHA256 = '667f09eb0358df82f0d4cae137fd9fc72632c7451b1c036b6963386b1a1d9184'
SHEAF_CAPTURE_SHA256 = 'b5561f36cf70dd8c9b753db3b9f8d87c9e735d6088e64d105752aff29cfa55c3'
STOPPED_CAPTURE_SHA256 = 'e681b76c3f2f101398c2f04e57a75a3adf817d1269f211b15a78b6d9493afb2f'
ROOT = '/sofia/projects/2026_059/virtual_staining/breast_recent_reference_migrations_20261130_v1'
MODELS = {'m2plgan', 'sheafstain'}
TASKS = {('m2plgan', 'IHC4BC', marker) for marker in ['HER2', 'ER', 'PR', 'Ki67']}
TASKS |= {('sheafstain', dataset, marker) for dataset, markers in
          [('BCI', ['HER2']), ('HER2Match', ['HER2']), ('MIST', ['HER2', 'ER', 'PR', 'Ki67']),
           ('IHC4BC', ['HER2', 'ER', 'PR', 'Ki67'])] for marker in markers}
ROLE_SHA256 = dict(
    controller_sha256='ad16ac3e8b56e91e3faa5dc8eea8d35295c467783ca4c81a1505d129410fbcfd',
    wrapper_sha256='95d9d5c273948da3957be37922515bf3062aece80f0c78efaecd79ed2334c7a3',
    deployer_sha256='0418f20813eae0faddb4e12325756ad375e7641d9db5705be3ece2d1a63be462',
    remote_preflight_sha256='f4e59b6e793dd426e24dafcb688f6d96c3047b19417e92cfe01df44d29991ea7',
    preparer_sha256='0bfae74ef5366e40be34a65049fad787eb17fa9e0d83b7f673542203ffc26515',
    compute_storage_forecast_sha256='0c08f03c3e701e71dba9c66836f5551653d74a026b27fade12e212be13ff89a9')


def reviewed(campaign_path, review_path, release_path):
    import yaml
    campaign_path = Path(campaign_path)
    plan, review, release = read(campaign_path), read(review_path), read(release_path)
    require(sha(review_path) == REVIEW_SHA256 and review.get('passed') is True and review.get('control_review_sha256') == CONTROL_SHA256,
            'Exact independent native-continuation review required')
    source = plan.get('source_sha256')
    require(re.fullmatch(r'[0-9a-f]{64}', source or '')
            and source == review.get('source_sha256') == release.get('source_sha256') == SOURCE_SHA256
            and sha(campaign_path) == review.get('campaign_sha256') == release.get('campaign_sha256') == CAMPAIGN_SHA256
            and plan.get('remote_root') == release.get('remote_root', ROOT) == ROOT
            and plan.get('world_size') == 4 and plan.get('test_used_for_selection') is False
            and plan.get('original_parent_files_preserved') is True
            and release.get('released_utc') and release.get('storage_admission', {}).get('passed') is True
            and release.get('parent_quiescence', {}).get('passed') is True,
            'Frozen source/campaign, actual release, storage and quiescence bindings required')
    for key, expected in ROLE_SHA256.items():
        require(review.get(key) == expected
                and (key not in plan or review[key] == plan[key]), 'Operational source binding differs: ' + key)
    tasks, jobs = plan.get('tasks', []), release.get('task_job_ids', [])
    require(len(tasks) == len(jobs) == len(set(jobs)) == 14
            and {(t['model'], t['dataset'], t['marker']) for t in tasks} == TASKS,
            'Exact fourteen independently reviewed reference-migration lineages required')
    actual_resources = release.get('actual_held_resource_review', [])
    resources = {r['job']: r for r in actual_resources}
    require(len(actual_resources) == len(resources) == len(tasks) and set(resources) == set(jobs),
            'Actual held resource evidence required exactly once for every released task')
    rows = {}
    for index, task in enumerate(tasks):
        model, dataset, marker = task['model'], task['dataset'], task['marker']
        require(model in MODELS and dataset in {'BCI', 'HER2Match', 'MIST', 'IHC4BC'}
                and marker in ({'HER2'} if dataset in {'BCI', 'HER2Match'} else {'HER2', 'ER', 'PR', 'Ki67'})
                and (model, dataset, marker) in TASKS,
                'Only published breast continuations needing additional training are admitted')
        config = campaign_path.parent / 'configs' / Path(task['config']).name
        cfg = yaml.safe_load(config.read_text())
        native = cfg['native_continuation']
        minimum = cfg['paired_protocol']['native_schedule_continuation']['minimum']
        early = cfg['validation']['early_stopping']
        counts = task['full_split_counts']
        horizon = minimum['horizon']
        require(task['index'] == index and task['source_sha256'] == source and task['per_task_gpus'] == 4
                and re.fullmatch(r'\d+_' + str(index), jobs[index])
                and task['config'] == ROOT + '/configs/' + config.name
                and task['run_dir'] == ROOT + '/runs/' + task['id'] and task['code_dir'] == ROOT + '/code'
                and task['smoke_run'] == ROOT + '/technical_gates/' + task['id']
                and sha(config) == task['config_sha256']
                and native_digest(cfg) == task['scientific_config_sha256']
                and cfg['model']['name'] == model and cfg['seed'] == 42
                and cfg['data']['datasets'] == [dataset] and cfg['data']['marker'] == marker
                and cfg['data']['crop_size'] == 256 and cfg['data'].get('unpaired', False) is False
                and all(cfg['data'].get('max_' + split + '_samples') is None for split in ['train', 'val', 'test'])
                and counts == task['expected_counts'] == cfg['paired_protocol']['split_counts'] == cfg['breast_protocol']['split_counts']
                and task['manifest_sha256'] == cfg['paired_protocol']['manifest_sha256'] == cfg['breast_protocol']['manifest_sha256']
                and cfg['paired_protocol']['canonical_source_fingerprint'] == source
                and cfg['paired_protocol']['native_asset_sha256'] == {a['path']: a['sha256'] for a in task['pretrained_assets']}
                and minimum['kind'] == 'updates' and minimum['patience'] == early['patience'] == 8
                and cfg['train']['max_steps'] == horizon and cfg['train'].get('until_plateau') is True
                and early.get('enabled') is True and math.isfinite(cfg['train']['lr']) and cfg['train']['lr'] > 0,
                'Exact full native recipe and fresh stopping guard required')
        require(native['schema'] == 'recent_native_breast_continuation_v1'
                and task['native_continuation'] == native and task['fresh_from_scratch'] is False
                and native['target_minimum_updates'] == horizon
                and task['parent_checkpoint'] == native['parent_checkpoint']
                and task['parent_selected_checkpoint'] == native['parent_selected_checkpoint']
                and task['parent_step'] == native['parent_step']
                and task['parent_best_step'] == native['parent_best_step']
                and task['parent_run_dir'] == native['parent_run_dir']
                and native.get('legacy_rng_boundary_disclosed') is False
                and native.get('historical_rng_trajectory_reconstructed') is True
                and native.get('old_parent_files_readonly') is True
                and native.get('gate_weights_never_initialize_production') is True
                and native.get('technical_stop_after_step') is None
                and all(re.fullmatch(r'[0-9a-f]{64}', task[key]['sha256'])
                        for key in ['parent_checkpoint', 'parent_selected_checkpoint']),
                'Native complete-state and selected-parent lineage binding differs')
        for key, name in [('parent_checkpoint', 'last.pt'), ('parent_selected_checkpoint', 'best.pt')]:
            rec = task[key]; identity = rec['identity']
            require(rec['path'] == task['parent_run_dir'] + '/' + name
                    and identity.get('nlink') == 1 and all(type(identity.get(k)) is int and identity[k] > 0
                    for k in ['inode', 'bytes', 'mtime_ns', 'ctime_ns', 'device', 'allocated_bytes']),
                    'Exact original parent path and portable identity proof required')
        batch = 2 if model == 'sheafstain' else 1
        expected_ref = math.ceil(counts['train'] / 4) // batch
        epochs = 400 if model == 'sheafstain' else 50
        old_ref = 200 if model == 'sheafstain' else 1600
        constant = 200 if model == 'sheafstain' else 40
        decay = 200 if model == 'sheafstain' else 10
        require(horizon == epochs * expected_ref and native['reference_steps_per_epoch'] == expected_ref
                and native['original_reference_steps_per_epoch'] == old_ref
                and cfg['train']['reference_steps_per_epoch'] == expected_ref
                and cfg['train']['constant_epochs'] == constant and cfg['train']['decay_epochs'] == decay
                and cfg['train']['schedule'] == 'native_epoch_linear' and cfg['train']['lr'] == .0002
                and cfg['train']['optimizer'] == 'adam' and cfg['train']['betas'] == [.5, .999]
                and cfg['train'].get('min_lr_ratio') == .05 and cfg['train']['batch_size'] == batch
                and cfg['validation']['weights'] == 'online' and cfg['ema']['enabled'] is False
                and minimum['guard_field'] == 'warmup_checks'
                and early['warmup_checks'] == math.ceil(horizon / cfg['train']['validate_every'])
                and native.get('reference_correction') is True
                and native['parent_step'] < (constant + 1) * old_ref
                and native.get('parent_capture_sha256') == (SHEAF_CAPTURE_SHA256 if model == 'sheafstain' else STOPPED_CAPTURE_SHA256)
                and native.get('private_late_feature_probe_required') is (model == 'sheafstain'),
                'Full native epoch reference, unchanged historical prefix and fresh patience required')
        if model == 'sheafstain':
            require(cfg['train']['vfm_fm_start_step'] == 350 * expected_ref
                    and cfg['model']['target_stain'] == 'dab'
                    and cfg['model']['checkpoint_sha256'] == '56ef09b44a25dc5c7eedc55551b3d47bcd17659a7a33837cf9abc9ec4e2ffb40'
                    and cfg['paired_protocol']['native_asset_sha256'].get(cfg['model']['checkpoint']) == cfg['model']['checkpoint_sha256'],
                    'Published breast DAB objectives and full frozen UNI require the private late-feature gate')
        rid = f'recent_native_continuation__{model}_{dataset}_{marker}_20261130'
        require(task['public_run_id'] == rid and rid not in rows
                and task['parent_public_run_id'] == f'architecture__{model}_{dataset}_{marker}_20261129',
                'Unreviewed, duplicate or unrelated continuation identity')
        resource = resources[jobs[index]]
        fields = resource['fields']
        require(resource['task'] == task['id'] and fields['NumCPUs'] == fields['CPUs/Task'] == '96'
                and fields['Command'] == ROOT + '/train.slurm' and fields['Requeue'] == '1'
                and fields['WorkDir'] == ROOT and fields['ArrayTaskId'] == str(index)
                and fields['MinMemoryCPU'] == '7712M' and fields['NumTasks'] == '1'
                and fields['NumNodes'] in {'1', '1-1'}
                and fields['TimeLimit'] in {'04:00:00', '4:00:00'}
                and dict(x.split('=', 1) for x in fields['ReqTRES'].split(',')).get('gres/gpu') == '4',
                'Actual continuation resources changed')
        rows[rid] = dict(task=task, job=jobs[index], config=config, source=source,
                         horizon=horizon, parent_run_id=task['parent_public_run_id'])
    return rows


def admit(policy, rows, review_path, release_path):
    result = copy.deepcopy(policy)
    result['eligible_run_ids'] += sorted(set(rows) - set(result['eligible_run_ids']))
    result['status_only_run_ids'] = sorted(set(result.get('status_only_run_ids', [])) | set(rows))
    result['reference_native_breast_status_review'] = dict(source_sha256=SOURCE_SHA256,
        campaign_sha256=CAMPAIGN_SHA256, control_review_sha256=CONTROL_SHA256, source_review_sha256=sha(review_path),
        actual_release_receipt_sha256=sha(release_path), status_only_run_ids=sorted(rows))
    return result


def integrate(data, runs, snapshot, queue, rows, published_evaluations=None):
    names = {m['id']: m['name'] for m in data['models']}
    targets = {t['run_dir']: t for t in snapshot['targets']}
    result = []
    for rid, bound in rows.items():
        task = bound['task']
        target = targets.get(task['run_dir'])
        require(target and target['job_id'] == bound['job'] and target['model'] == task['model']
                and target['dataset'] == task['dataset'] and target['marker'] == task['marker'],
                'Actual continuation observation differs from reviewed released task')
        run = copy.deepcopy(runs.get(rid) or create_run(rid, task['model'], DATASETS[task['dataset']], names,
            marker=task['marker'], variant='Full native epoch reference + fresh validation patience',
            configuration=bound['config'].read_text(), source_sha256=bound['source'],
            scientific_config_sha256=task['scientific_config_sha256'], config_sha256=task['config_sha256'],
            crop_size=256, train_tiles=task['full_split_counts']['train'], gate_passed=False,
            evaluation_complete=False, native_adequacy_verified=False, clinical_score_evaluation=False,
            independent_final_qualification_pending=True,
            notes='Full-state native continuation with original selected best and resume files retained. '
                  'The historical learning-rate and feature-phase prefix is preserved; future epochs use the full training set. Four-rank stochastic states remain intact. '
                  'Technical checks and parent evaluations are not new scientific scores.'))
        ranked = [e for e in run['evaluations'] if e.get('rankable')]
        require(not ranked or published_evaluations is not None and run.get('native_adequacy_verified') is True and run.get('evaluation_complete') is True and all(published_evaluations.get((rid, e['id'])) == e for e in ranked),
                'Reference status receipt cannot authorize scores; it can only preserve entire previously qualified scientific payloads')
        run.update(parent_run_id=bound['parent_run_id'], continuation_of=bound['parent_run_id'],
            parent_checkpoint_sha256=task['parent_checkpoint']['sha256'],
            parent_selected_checkpoint_sha256=task['parent_selected_checkpoint']['sha256'],
            parent_step=task['parent_step'], native_reference_updates=bound['horizon'],
            fresh_post_native_patience=8, original_parent_files_preserved=True,
            legacy_rng_boundary_disclosed=False, native_checkpoint_selector_preserved=True,
            original_reference_steps_per_epoch=task['native_continuation']['original_reference_steps_per_epoch'],
            native_reference_steps_per_epoch=task['native_continuation']['reference_steps_per_epoch'],
            native_reference_epochs=400 if task['model'] == 'sheafstain' else 50,
            late_feature_start_step=350 * task['native_continuation']['reference_steps_per_epoch'] if task['model'] == 'sheafstain' else None,
            private_late_feature_probe_required=task['model'] == 'sheafstain',
            native_gate_verification_pending=True)
        apply_status(run, target, snapshot, queue, recipe_check=native_digest)
        result.append(run)
    return result
