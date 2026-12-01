"""Source-bound execution only for reviewed native breast continuations."""
import copy
import math
import re
from pathlib import Path

from architecture_catalog import create_run
from breast_campaign_results import DATASETS, apply_status, read, require, sha
from native_breast_status import native_digest

REVIEW_SHA256 = '5b98bf67094b42269632ebd2f65f473c24a098edcd0ebde2a05b775c0b970b00'
SOURCE_SHA256 = 'dbd3dc9c4bd8683860c6781d998ad6a6e7b471aa9a9fcbf351653c26f45e910d'
CAMPAIGN_SHA256 = 'b12d2610fe061872f8350919ab34b1a39277036d81948c2068d0e9c868caae4a'
ROOT = '/sofia/projects/2026_059/virtual_staining/breast_recent_continuations_20261130_v1'
MODELS = {'m2plgan', 'pixrestore'}
TASKS = {('pixrestore', dataset, marker) for dataset, markers in
         [('BCI', ['HER2']), ('HER2Match', ['HER2']), ('MIST', ['HER2', 'ER', 'PR', 'Ki67']),
          ('IHC4BC', ['HER2', 'ER', 'PR', 'Ki67'])] for marker in markers}
TASKS |= {('m2plgan', dataset, marker) for dataset, marker in
          [('BCI', 'HER2'), ('HER2Match', 'HER2'), ('MIST', 'HER2'), ('MIST', 'ER'), ('MIST', 'Ki67')]}
ROLE_SHA256 = dict(
    controller_sha256='0f4adc44047187859c6d62a3a42d8f1c72c7a60282bac57fb796ac73c501d9a3',
    wrapper_sha256='95d9d5c273948da3957be37922515bf3062aece80f0c78efaecd79ed2334c7a3',
    deployer_sha256='d135c23052f07bf4b59fda493397e96db12b35d25d84e20ee903133f056935d0',
    remote_preflight_sha256='fdae8efb1e883ffcfc125cf378c7eba5afa45fd023baed2496fc4d70c6f1a639',
    preparer_sha256='cafdd744709040b688edc93f1837b1e94b9ed8ca912a042ff29479dcb2dfd4c9',
    compute_storage_forecast_sha256='b5a6c0c668e89f5e3337079544e6acb2115756c515cfc0c0a12ead725a091a1b')


def reviewed(campaign_path, review_path, release_path):
    import yaml
    campaign_path = Path(campaign_path)
    plan, review, release = read(campaign_path), read(review_path), read(release_path)
    require(sha(review_path) == REVIEW_SHA256 and review.get('passed') is True,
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
    require(len(tasks) == len(jobs) == len(set(jobs)) == 15
            and {(t['model'], t['dataset'], t['marker']) for t in tasks} == TASKS,
            'Exact initial fifteen independently reviewed released lineages required')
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
        if model == 'pixrestore':
            require(horizon == 250000 and cfg['train']['schedule'] == 'constant'
                    and cfg['train']['batch_size'] == 4 and cfg['train']['lr'] == .0001
                    and cfg['train']['optimizer'] == 'adamw' and cfg['train']['betas'] == [.9, .95]
                    and cfg['train']['weight_decay'] == .01 and cfg['ema']['enabled'] is True
                    and cfg['ema']['decay'] == .9999 and cfg['validation']['weights'] == 'ema'
                    and minimum['guard_field'] == 'warmup_steps' and early['warmup_steps'] == 250001,
                    'PixRestore requires its full constant-rate 250000-update minimum')
        else:
            per_rank_samples = math.ceil(counts['train'] / 4)
            expected_ref = per_rank_samples
            require(horizon == 50 * expected_ref and native['reference_steps_per_epoch'] == expected_ref
                    and native['original_reference_steps_per_epoch'] == expected_ref
                    and cfg['train']['reference_steps_per_epoch'] == expected_ref
                    and cfg['train']['constant_epochs'] == 40 and cfg['train']['decay_epochs'] == 10
                    and cfg['train']['schedule'] == 'native_epoch_linear' and cfg['train']['lr'] == .0002
                    and cfg['train']['optimizer'] == 'adam' and cfg['train']['betas'] == [.5, .999]
                    and cfg['train'].get('min_lr_ratio') == .05
                    and minimum['guard_field'] == 'warmup_checks'
                    and early['warmup_checks'] == math.ceil(horizon / cfg['train']['validate_every'])
                    and cfg['train']['batch_size'] == 1,
                    'Full native epochs must use the actual complete training set')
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
    result['recent_native_breast_status_review'] = dict(source_sha256=SOURCE_SHA256,
        campaign_sha256=CAMPAIGN_SHA256, source_review_sha256=sha(review_path),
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
            marker=task['marker'], variant='Full native reference + fresh validation patience',
            configuration=bound['config'].read_text(), source_sha256=bound['source'],
            scientific_config_sha256=task['scientific_config_sha256'], config_sha256=task['config_sha256'],
            crop_size=256, train_tiles=task['full_split_counts']['train'], gate_passed=False,
            evaluation_complete=False, native_adequacy_verified=False, clinical_score_evaluation=False,
            independent_final_qualification_pending=True,
            notes='Full-state native continuation with original selected best and resume files retained. '
                  'The original native learning-rate schedule, full-data reference and four-rank stochastic states are preserved. '
                  'Technical checks and parent evaluations are not new scientific scores.'))
        ranked = [e for e in run['evaluations'] if e.get('rankable')]
        require(not ranked or published_evaluations is not None and run.get('native_adequacy_verified') is True and run.get('evaluation_complete') is True and all(published_evaluations.get((rid, e['id'])) == e for e in ranked),
                'Continuation status receipt can only preserve entire previously qualified scientific payloads')
        run.update(parent_run_id=bound['parent_run_id'], continuation_of=bound['parent_run_id'],
            parent_checkpoint_sha256=task['parent_checkpoint']['sha256'],
            parent_selected_checkpoint_sha256=task['parent_selected_checkpoint']['sha256'],
            parent_step=task['parent_step'], native_reference_updates=bound['horizon'],
            fresh_post_native_patience=8, original_parent_files_preserved=True,
            legacy_rng_boundary_disclosed=False, native_checkpoint_selector_preserved=True)
        apply_status(run, target, snapshot, queue, recipe_check=native_digest)
        result.append(run)
    return result
