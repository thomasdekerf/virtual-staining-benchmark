"""Fresh Dec3 terminal gate diagnosis for the reviewed 7765 UGAT execution.

This separate profile preserves the original queued-only adapter and both run
lineages. It imports no scores, technical curves, completed gate or production
updates. Evidence is text/stat/SHA metadata; no Torch or model loading is used.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import copy
import hashlib
import json
import math
import re

import hemit_ugatit_recovery_status as base
from hemit_dataset_results import CHANNELS, COUNTS, MARKER, read, require, sha

RID, OLD_RID, JOB = base.RID, base.OLD_RID, base.JOB
OBSERVATION_PATH = 'artifacts/hemit_expansion_20261127/progress/heartbeat_20261203_morning_ugatit/ugatit_observation_20261203T085309Z.json'
OBSERVATION_SHA = '4d879bb1dec72e0b59aa18780ee30e2e6831a40e351db1f19b5136c262f7ed7b'
BASE_ADAPTER_SHA = '3dafc86673970abb458b554ed2f4d2ce16889ac4d50a47330e12af976e0d4f26'
NOTE = ('The four-GPU readiness job failed in independent inference setup after four technical updates. '
        'The generic inference factory passed an architecture-only config to a constructor requiring the full numerical config. '
        'Production has not started; the independent nine-field inference/resume gate is incomplete. '
        'Technical validation is not a benchmark result. The preserved checkpoints require a separately reviewed operational correction; no unchanged retry is authorized by this status record.')


def stamp(value):
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    require(result.tzinfo is not None, 'Timezone-aware evidence required')
    return result


def metadata(observation, name, *, absent=False, json_value=True):
    row = observation['metadata'][name]
    require(row['path'] == base.ROOT + '/' + name, 'Metadata path differs: ' + name)
    if absent:
        require(row['exists'] is False, 'Unexpected production/gate result: ' + name)
        return None
    require(row['exists'] is True and isinstance(row.get('text'), str)
            and len(row['text'].encode()) == row['bytes']
            and hashlib.sha256(row['text'].encode()).hexdigest() == row['sha256'],
            'Captured metadata bytes differ: ' + name)
    return json.loads(row['text']) if json_value else row['text']


def verify_failure_observation(observation, snapshot, binding, manifest):
    """Strictly distinguish a positive FAILED accounting row from queue absence."""
    require(observation.get('read_only') is True and observation.get('no_models_loaded') is True
            and observation.get('no_checkpoint_payload_read') is True
            and observation['actual_source_sha256'] == base.SOURCE,
            'Read-only current-source diagnosis required')
    require(stamp(binding['release']['released_utc']) < stamp(snapshot['captured_utc']) <= stamp(observation['captured_utc'])
            and (stamp(observation['captured_utc']) - stamp(snapshot['captured_utc'])).total_seconds() <= 600
            and snapshot.get('read_only') is True and snapshot.get('no_models_loaded') is True
            and snapshot['queue']['returncode'] == 0, 'Bound post-release scheduler snapshot required')
    queue = [v.split('|') for v in snapshot['queue']['stdout'].splitlines() if v.strip()]
    require(all(len(v) == 7 for v in queue) and len({v[0] for v in queue}) == len(queue)
            and not any(v[0] in {JOB, JOB.split('_')[0]} for v in queue),
            'Terminal profile cannot overwrite an active/unknown UGAT job')
    expected_source = {v['path']: dict(sha256=v['sha256'], bytes=v['bytes']) for v in manifest['files']}
    require(len(expected_source) == 780 and observation['source_files_verified'] == expected_source,
            'All 780 actual remote source hashes must match the reviewed local freeze')
    require(metadata(observation, 'campaign.json')['source_sha256'] == base.SOURCE
            and observation['metadata']['campaign.json']['sha256'] == base.CAMPAIGN
            and observation['metadata']['configs/u_gat_it.yml']['sha256'] == base.CONFIG
            and observation['metadata']['independent_source_review.json']['sha256'] == base.REVIEW,
            'Actual deployed campaign/config/review differs')
    accounting = observation['accounting']
    rows = [v.split('|') for v in accounting['stdout'].splitlines() if v.strip()]
    require(accounting['returncode'] == 0 and len(rows) == 1 and len(rows[0]) == 9,
            'One successful exact job accounting query required')
    a = rows[0]
    require(a[:5] == ['1695406', JOB, 'FAILED', '1:0', '00:03:34'] and a[8] == 'acc009'
            and all(v in a[5].split(',') for v in ['cpu=96', 'gres/gpu=4', 'gres/gpu:nvidia_h200=4', 'node=1']),
            'Actual exact four-H200 terminal failure required')
    job = observation['actual_job']
    require(job['returncode'] == 0, 'Actual scheduler identity query failed')
    fields = dict(re.findall(r'(?:^|\s)([A-Za-z][A-Za-z0-9:/]*)=([^\s]+)', job['stdout']))
    require(all(fields.get(k) == v for k, v in dict(JobId='1695406', ArrayJobId='1695406', ArrayTaskId='0',
            JobState='FAILED', ExitCode='1:0', Restarts='0', Partition='zen4_h200', NumNodes='1', NumCPUs='96',
            NumTasks='1', NodeList='acc009', Command=base.ROOT+'/train.slurm', WorkDir=base.ROOT).items())
            and fields.get('UserId') == 'vsc20775(2520775)', 'Actual owner/source/resource identity differs')
    launch = metadata(observation, 'runs/u_gat_it/launch_state.json')
    require(launch['phase'] == 'gpu_smoke' and launch['job_id'] == '1695406'
            and launch['model'] == 'u_gat_it' and launch['dataset'] == 'HEMIT', 'Failure is not the bound technical phase')
    for name in ['status.json', 'history.jsonl', 'training_complete.json', 'final_evaluation.json', 'smoke_receipt.json']:
        metadata(observation, 'runs/u_gat_it/' + name, absent=True)
    metadata(observation, 'technical_gates/u_gat_it/smoke_receipt.json', absent=True)
    checkpoints = observation['checkpoint_portable_stats']
    require(len(checkpoints) == 2 and {v['path'] for v in checkpoints} == {
        base.ROOT+'/technical_gates/u_gat_it/'+n for n in ['best.pt', 'last.pt']},
        'Only the two technical checkpoints may exist in this observation')
    require(all(v['regular'] is True and v['symlink'] is False and v['nlink'] == 1 and v['inode'] > 0
                and v['bytes'] == 13416236739 and v['allocated_bytes'] >= v['bytes']
                and v['mtime_ns'] > 0 and v['ctime_ns'] > 0 for v in checkpoints), 'Technical checkpoint identities differ')
    log = observation['logtails'][base.ROOT+'/logs/train-1695406_0.out']
    require(log['total_bytes'] == log['tail_bytes'] == len(log['tail'].encode())
            and hashlib.sha256(log['tail'].encode()).hexdigest() == log['tail_sha256'], 'Complete failure log binding differs')
    for text in ["phase('gpu_smoke');run_smoke(task,cfg)", "model=load_inference_model(target,state,'cuda')",
                 "model = build_model(cfg['model']).to(device)", 'return NativeTranslationGenerator(cfg)',
                 'require_precision(cfg)', "if cfg['model']['name'] == 'u_gat_it':", "KeyError: 'model'"]:
        require(text in log['tail'], 'Exact operational traceback differs: ' + text)
    status = metadata(observation, 'technical_gates/u_gat_it/status.json')
    history = [json.loads(v) for v in metadata(observation, 'technical_gates/u_gat_it/history.jsonl', json_value=False).splitlines()]
    require(status['world_size'] == 4 and status['step'] == status['max_steps'] == 4 and status['complete'] is True
            and status['budget_pause'] is False and [v['step'] for v in history] == [2, 4]
            and all(v['validation']['samples'] == 9 and all(math.isfinite(x) for x in v['validation'].values()) for v in history),
            'Actual technical-only four-step/nine-field training evidence differs')
    first = metadata(observation, 'technical_gates/u_gat_it/resume_provenance.json')
    require(first['step'] == 1 and re.fullmatch('[0-9a-f]{64}', first['checkpoint_sha256'])
            and first['checkpoint_storage'] == dict(bytes=13416235011, slot_bytes=15428709533, actual_full_state_serialized=True),
            'Actual first-leg serialization proof differs')
    evidence = first['native_learned_evidence']
    require(set(evidence) == set(base.CAPACITY) | {'rank_rng'}, 'All six learned native branches required')
    for name, count in base.CAPACITY.items():
        row = evidence[name]
        require(row['parameters'] == count and row['min_optimizer_step'] == row['max_optimizer_step'] == 1
                and row['finite_optimizer_state'] is True and row['fresh_fp64_optimizer_lineage'] is True
                and row['parameter_dtype'] == 'torch.float32' and row['gradient_collective_dtype'] == row['adam_moment_dtype'] == 'torch.float64'
                and row['learning_rates'] == [.0001] and row['weight_decays'] == [.0001] and row['epsilons'] == [1e-8],
                'Actual first-leg native precision/capacity proof differs: ' + name)
    rng = evidence['rank_rng'];shared = rng['shared_model_rank_state']['checkpoint']
    require(rng['world_size'] == rng['rank_states'] == rng['loader_states'] == 4
            and rng['shared_model_rank_state']['resume'] is None and shared['world_size'] == 4 and shared['global_step'] == 1
            and shared['all_actual_ranks_identical'] is True and [r['rank'] for r in shared['ranks']] == list(range(4))
            and all(r['valid'] is True and r['global_step'] == 1 and r['model'] == shared['shared_model'] for r in shared['ranks']),
            'Actual first-leg all-rank shared-model/RNG proof differs')
    return dict(kind='independent_inference_configuration_error', phase='gpu_smoke', error="KeyError: 'model'",
                source_sha256=base.SOURCE, job=JOB, scheduler_state='FAILED', exit_code='1:0', production_step=0,
                technical_step=4, technical_validation_fields=9, first_leg_all_six_native_branches_verified=True,
                first_leg_all_four_shared_model_and_RNG_verified=True, completed_independent_gate=False,
                final_resumed_shared_model_proof_independently_persisted=False, numerical_failure_established=False,
                model_or_checkpoint_payload_loaded_by_status_adapter=False, checkpoint_files_preserved=2,
                unchanged_retry_authorized=False)


def reviewed_failure(workspace, snapshot_path=None):
    workspace = Path(workspace);binding = base.reviewed_recovery(workspace)
    require(sha(Path(base.__file__)) == BASE_ADAPTER_SHA, 'Preserved reviewed base adapter changed')
    state = read(workspace/'artifacts/new_datasets_20261125/campaign_state.json')
    canonical = Path(state['latest_progress_snapshot']);canonical = canonical if canonical.is_absolute() else workspace/canonical
    path = Path(snapshot_path) if snapshot_path else canonical;path = path if path.is_absolute() else workspace/path
    require(path.resolve() == canonical.resolve() and sha(path) == state['latest_progress_sha256'], 'Canonical source-bound current snapshot required')
    observation_path = workspace/OBSERVATION_PATH
    require(sha(observation_path) == OBSERVATION_SHA, 'Exact independently reviewable terminal observation required')
    observation = read(observation_path);snapshot = read(path)
    manifest = read(workspace/base.PACKAGE/'source_manifest.json')
    diagnosis = verify_failure_observation(observation, snapshot, binding, manifest)
    return binding, snapshot, diagnosis, [path, observation_path]


def integrate(workspace, data, runs, register, fresh_run, source, *, snapshot_path=None, policy):
    workspace = Path(workspace);binding, snapshot, diagnosis, evidence_paths = reviewed_failure(workspace, snapshot_path)
    old = runs.get(OLD_RID);require(old and old.get('source_sha256') == base.OLD_SOURCE and old.get('model') == 'u_gat_it', 'Preserved original D6 run required')
    original = copy.deepcopy(old);current = runs.get(RID)
    require(current is None or current.get('source_sha256') == base.SOURCE and current.get('config_sha256') == base.CONFIG
            and not any(current.get(k) for k in ['evaluations', 'curves', 'gallery', 'distributions', 'gate_passed',
                'training_complete', 'evaluation_complete', 'native_adequacy_verified'])
            and current.get('last_step') in {None, 0} and current.get('last_epoch') is None,
            'Terminal status cannot replace scientific evidence or import technical progress')
    admitted = base.admitted_policy(policy, workspace)
    run = copy.deepcopy(current) if current else fresh_run(RID, 'u_gat_it', 'hemit_dataset')
    run.update(task='he_to_mif', marker=MARKER, target_space='mif', target_channels=list(CHANNELS), seed=42,
        variant='HEMIT · fresh FP64 optimizer recovery · seed42', source_sha256=base.SOURCE, config_sha256=base.CONFIG,
        scientific_config_sha256=binding['task']['scientific_config_sha256'],
        configuration=(workspace/base.PACKAGE/'prepared_final/configs/u_gat_it.yml').read_text(),
        operational_replacement_for=OLD_RID, logical_models_added=0, fresh_from_scratch=True, initialization_kind='fresh_seed42',
        old_checkpoint_initialization_forbidden=True, training_job=JOB, state='Failed', scheduler_status='FAILED',
        scheduler_reason='NonZeroExitCode', status_as_of=snapshot['captured_utc'], crop_size=256, train_tiles=COUNTS['train'],
        normalization=copy.deepcopy(old['normalization']), native_minimum=binding['minimum'], native_capacity=copy.deepcopy(base.CAPACITY),
        curve_axis='iteration', curves={}, curve_counts={}, evaluations=[], gallery=[], distributions={}, last_step=0, live_status={},
        production_progress_evidence_imported=False, training_updates_claimed=False, gate_passed=False, training_complete=False,
        evaluation_complete=False, native_adequacy_verified=False, independent_final_qualification_pending=True,
        full_capacity_four_GPU_gate_required=True, four_rank_shared_model_save_resume_proof_required=True, clinical_score_evaluation=False,
        numerical_precision=copy.deepcopy(binding['cfg']['paired_protocol']['numerical_implementation']),
        failure_diagnosis=diagnosis, technical_gate_progress=dict(step=4, world_size=4, validation_fields=9,
            independent_gate_passed=False, benchmark_result=False), notes=NOTE)
    run['sources'] = [source(p, 'Reviewed UGAT source/release evidence') for p in binding['paths']] + [
        source(p, 'Source-bound terminal gate diagnosis') for p in evidence_paths]
    campaign = copy.deepcopy(data['hemit_campaign']);require(campaign['model_families'] == 34, 'Existing 34 logical HEMIT families required')
    rows = [r for r in campaign['rows'] if r['model'] == 'u_gat_it'];require(len(rows) == 1, 'One logical UGAT row required')
    rows[0].update(run_id=RID, prior_failed_run_id=OLD_RID, status='failed', reason=NOTE, job=JOB, step=0,
        training_complete=False, evaluated=False, source_sha256=base.SOURCE, operational_replacement_for=OLD_RID,
        logical_models_added=0, failure_diagnosis=copy.deepcopy(diagnosis))
    campaign.update(snapshot=snapshot['captured_utc'], counts=dict(Counter(r['status'] for r in campaign['rows'])),
        runs=[r for r in campaign['rows'] if r.get('run_id')])
    campaign['completed_models'] = campaign['counts'].get('evaluated', 0)
    campaign['unfinished_models'] = sum(r['status'] != 'evaluated' and bool(r.get('run_id')) for r in campaign['rows'])
    gpu = copy.deepcopy(data.get('gpu_activity', {}));jobs = [j for j in gpu.get('jobs', []) if j.get('job') not in {JOB, JOB.split('_')[0]}]
    # A terminal accounting row is inventory, never an actual running allocation.
    jobs.append(dict(job=JOB, run_id=RID, model='u_gat_it', dataset='HEMIT', status='FAILED', reason='NonZeroExitCode',
        gpus=4, step=0, kind='native update/resume check', source_sha256=base.SOURCE, useful_training_gpus=0))
    running = [j for j in jobs if j.get('status') == 'RUNNING']
    gpu.update(snapshot=snapshot['captured_utc'], jobs=jobs,
        own_training_gpus=sum(j['gpus'] for j in running if j.get('kind') != 'held-out evaluation'),
        own_running_training_jobs=sum(j.get('kind') != 'held-out evaluation' for j in running),
        own_evaluation_gpus=sum(j['gpus'] for j in running if j.get('kind') == 'held-out evaluation'),
        own_running_evaluation_jobs=sum(j.get('kind') == 'held-out evaluation' for j in running),
        hemit_running_gpus=sum(j['gpus'] for j in running if j.get('dataset') == 'HEMIT'),
        completing_jobs_excluded_from_useful_training=True)
    require(old == original, 'Original D6 run changed')
    register(run);data['hemit_campaign'] = campaign;data['gpu_activity'] = gpu
    return dict(run=run, campaign=campaign, policy=admitted, source_sha256=base.SOURCE, new_run_id=RID,
        operational_replacement_for=OLD_RID, logical_models_added=0, snapshot=snapshot['captured_utc'], scientific_result_authorization=False)
