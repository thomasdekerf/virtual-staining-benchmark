"""Source-bound scheduler and archive observations, with no score authority."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import re

INPUT = Path(__file__).parent / 'immutable_publication_inputs/live_resources_20261207.json'
INPUT_SHA = '983937005353edf8ab0bf582ed8a626b09f6c59c15eebebb09827b7b1405762e'
ACCOUNT = 'zen4-h200-2026_059-1'
QUEUE_COMMAND = ['squeue', '-r', '-h', '-u', 'vsc20775', '-o', '%i|%j|%T|%M|%R|%b|%N|%a|%P']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(value, message):
    if not value: raise ValueError(message)


def _fields(text): return dict(re.findall(r'(?:^|\s)([A-Za-z0-9_/:.]+)=([^\s]+)', text))
def _tres(text): return dict(item.split('=', 1) for item in text.split(',') if '=' in item)


def parse_queue(record):
    require(record['command'] == QUEUE_COMMAND and record['returncode'] == 0, 'Exact successful expanded own-job queue required')
    jobs = {}
    for line in record['stdout'].splitlines():
        if not line.strip(): continue
        f = line.split('|')
        require(len(f) == 9 and re.fullmatch(r'\d+(?:_\d+)?', f[0]) and f[0] not in jobs,
                'Distinct expanded logical jobs and exact queue columns required')
        require(f[2] in {'PENDING', 'RUNNING', 'COMPLETING', 'CONFIGURING', 'SUSPENDED'}, 'Unexpected live scheduler state')
        if f[7] != ACCOUNT or f[8] != 'zen4_h200': continue
        match = re.fullmatch(r'gres/gpu(?::[A-Za-z0-9_]+)?:(\d+)(?:\([^)]*\))?', f[5])
        require(match is not None, 'Actual requested GPU count required')
        jobs[f[0]] = dict(job=f[0], status=f[2], gpus=int(match.group(1)), nodes=f[6],
            scheduler_pending_reason=f[4].strip('()') if f[2] == 'PENDING' else None)
    return jobs


def parse_partition(commands, snapshot):
    part = [r for r in commands if r['command'] == ['scontrol', 'show', 'partition', 'zen4_h200', '-o']]
    nodes = [r for r in commands if r['command'][:3] == ['scontrol', 'show', 'node']]
    require(len(part) == len(nodes) == 1 and part[0]['returncode'] == nodes[0]['returncode'] == 0,
            'Successful exact full partition/node metadata required')
    p = _fields(part[0]['stdout']); require(p['PartitionName'] == 'zen4_h200', 'Wrong GPU partition')
    total = int(_tres(p['TRES'])['gres/gpu']); rows = []
    for line in nodes[0]['stdout'].splitlines():
        if not line.strip(): continue
        f = _fields(line); require('zen4_h200' in f['Partitions'].split(','), 'Foreign node in native partition capture')
        configured = int(_tres(f['CfgTRES'])['gres/gpu']); allocated = _tres(f.get('AllocTRES', ''))
        if 'gres/gpu' in allocated: used = int(allocated['gres/gpu'])
        else:
            require(f.get('CPUAlloc') == f.get('AllocMem') == '0', 'Empty allocated TRES requires explicit zero CPU and memory allocation')
            used = 0
        require(0 <= used <= configured, 'Invalid native configured/allocated GPU count')
        flags = {s.strip('*~#$') for s in f['State'].split('+')}
        unavailable = bool(flags & {'DOWN', 'DRAIN', 'DRAINED', 'FAIL', 'FAILING', 'INVALID_REG', 'RESERVED', 'MAINT', 'NOT_RESPONDING', 'POWER_DOWN'})
        rows.append(dict(name=f['NodeName'], state=f['State'], configured_gpus=configured,
                         allocated_gpus=used, free_schedulable_gpus=0 if unavailable else configured - used))
    require(len(rows) == int(p['TotalNodes']) and len({r['name'] for r in rows}) == len(rows)
            and sum(r['configured_gpus'] for r in rows) == total, 'Complete distinct node inventory must match partition totals')
    allocated = sum(r['allocated_gpus'] for r in rows); free = sum(r['free_schedulable_gpus'] for r in rows)
    return dict(name='zen4_h200', physical_gpus=total, schedulable_gpus=allocated + free, allocated_gpus=allocated,
        free_schedulable_gpus=free, largest_free_gpus_per_node=max(r['free_schedulable_gpus'] for r in rows),
        allocated_on_draining_nodes=sum(r['allocated_gpus'] for r in rows if 'DRAIN' in r['state'].split('+')),
        nodes=rows, snapshot=snapshot, capacity_observed_utc=snapshot)


def derive(raw, raw_path, raw_sha):
    require(raw['read_only'] is True and raw['no_checkpoint_reads'] is True
            and raw['no_models_loaded'] is True and raw['no_HPC_mutations'] is True,
            'Read-only source metadata observation required')
    scheduler = raw['scheduler']; before = parse_queue(scheduler['queue_before']); after = parse_queue(scheduler['queue_after'])
    require(before == after, 'Queue changed during metadata capture; take a new observation')
    source = dict(file=raw_path, sha256=raw_sha)
    a = raw['archive']; mount = a['mount_query']
    require(mount['returncode'] == 0 and a['server_reachable'] is True and a['detected'] is True
            and a['readable'] is True and a['original_assets_verified'] is False,
            'Actual mounted/readable archive observation required')
    filesystems = json.loads(mount['stdout'])['filesystems']
    require(len(filesystems) == 1 and filesystems[0]['target'] == '/media/thomas/26T', 'Archive path resolves to another mount')
    archive = dict(schema='archive-readiness-observation-v2', read_only=True, archive_server_reachable=True,
        archive_volume_detected=True, archive_volume_mounted=True, archive_volume_readable=True,
        original_assets_verified=False, snapshot=raw['captured_utc'], source=source)
    ubuntu = raw['ubuntu']; gpu = ubuntu['gpu']; apps = ubuntu['gpu_processes']
    require(gpu['returncode'] == apps['returncode'] == 0, 'Actual Ubuntu NVIDIA metadata required')
    devices = [line.split(',') for line in gpu['stdout'].splitlines() if line.strip()]
    require(len(devices) == 1 and len(devices[0]) == 4 and '4080 SUPER' in devices[0][0], 'Exact separate Ubuntu GPU identity required')
    pid_args = {}
    for line in ubuntu['matching_evaluation_processes']:
        f = line.strip().split(None, 2)
        require(len(f) == 3 and f[0].isdigit(), 'Typed Ubuntu evaluation process required')
        pid_args[f[0]] = f[2]
    actual = []
    for line in apps['stdout'].splitlines():
        if not line.strip(): continue
        f = [s.strip() for s in line.split(',')]; require(len(f) == 3 and f[0].isdigit(), 'Typed actual CUDA process required')
        if f[0] in pid_args:
            require('evaluate_native_splits_cached.py --run hat_l_' in pid_args[f[0]], 'Unknown Ubuntu evaluation must remain unclassified')
            actual.append(dict(model='hat', dataset='orion', kind='held-out evaluation', device='NVIDIA RTX 4080 SUPER',
                device_scope='Ubuntu workstation; excluded from Sofia H200 allocations', status='RUNNING', gpus=1))
    require(len(actual) <= 1, 'Multiple evaluation CUDA owners need explicit review')
    return dict(schema='reviewed_live_resource_observation_v1', read_only=True, no_scientific_score_authority=True,
        snapshot=raw['captured_utc'], scheduler_snapshot=scheduler['captured_utc'], source=source,
        project_account=ACCOUNT, partition=parse_partition(scheduler['commands'], scheduler['captured_utc']),
        queue=list(after.values()), archive_observation=archive, external_evaluations=actual,
        archive_readiness_note='Mount availability alone does not verify each archived checkpoint, source, field or input bundle.')


def load_observation(workspace=None):
    require(INPUT_SHA is not None and INPUT.is_file() and not INPUT.is_symlink() and sha(INPUT) == INPUT_SHA,
            'Exact source-reviewed public resource observation required')
    value = json.loads(INPUT.read_text())
    require(value['schema'] == 'reviewed_live_resource_observation_v1' and value['read_only'] is True
            and value['no_scientific_score_authority'] is True, 'Resource snapshot has no score authority')
    if workspace is not None:
        raw_path = Path(workspace) / value['source']['file']
        if raw_path.exists():
            require(not raw_path.is_symlink() and sha(raw_path) == value['source']['sha256'], 'Raw resource observation changed')
            require(derive(json.loads(raw_path.read_text()), value['source']['file'], value['source']['sha256']) == value,
                    'Raw and portable resource observations differ')
    return value


def overlay(data, runs=None, *, workspace=None):
    """Return a copy, refreshing resource metadata only; scores stay untouched."""
    observation = load_observation(workspace); out = copy.deepcopy(data)
    activity = out.setdefault('gpu_activity', {}); snapshot = observation['scheduler_snapshot']
    by_id = runs or {r['id']: r for r in out.get('runs', [])}
    current = {row['job']: row for row in observation['queue']}
    old_jobs = {j['job']: copy.deepcopy(j) for j in activity.get('jobs', [])}
    preparation = {j['job']: copy.deepcopy(j) for j in activity.get('preparation_jobs', [])}
    for rid, run in by_id.items():
        job = run.get('training_job')
        if job in current and job not in old_jobs and job not in preparation:
            old_jobs[job] = dict(job=job, run_id=rid, model=run['model'], dataset=run['datasets'][0],
                                marker=run.get('marker'), step=run.get('last_step'), kind='training')
    seen = set(); jobs = []; prep = []
    for table, target in [(old_jobs, jobs), (preparation, prep)]:
        for job, row in table.items():
            require(job not in seen, 'One logical job cannot count as training and preparation')
            seen.add(job); observed = current.get(job)
            row.update(current_queue_confirmed=observed is not None, scheduler_observed_utc=snapshot,
                       useful_running=False, running_gpus=0)
            row.pop('scheduler_pending_reason', None); row.pop('pending_reason_observed_utc', None)
            if observed:
                row.update(status=observed['status'], scheduler_status=observed['status'], gpus=observed['gpus'],
                           nodes=observed['nodes'], useful_running=observed['status'] == 'RUNNING',
                           running_gpus=observed['gpus'] if observed['status'] == 'RUNNING' else 0)
                if observed['scheduler_pending_reason'] is not None:
                    row.update(scheduler_pending_reason=observed['scheduler_pending_reason'],
                               pending_reason_observed_utc=snapshot, reason=observed['scheduler_pending_reason'])
            elif row.get('status') in {'RUNNING', 'PENDING', 'COMPLETING', 'CONFIGURING'}:
                row.update(previous_scheduler_status=row['status'], status='NOT_IN_CURRENT_QUEUE',
                    scheduler_status='NOT_IN_CURRENT_QUEUE', reason='Not present in the current queue; terminal outcome is not inferred.')
            target.append(row)
    # Unknown current jobs are shown explicitly, never guessed to be training.
    for job in sorted(set(current) - seen):
        row = dict(current[job], model='unclassified', dataset='Sofia H200',
                   kind='unclassified research allocation', current_queue_confirmed=True,
                   scheduler_status=current[job]['status'], scheduler_observed_utc=snapshot,
                   useful_running=current[job]['status'] == 'RUNNING',
                   running_gpus=current[job]['gpus'] if current[job]['status'] == 'RUNNING' else 0)
        if row['scheduler_pending_reason'] is None: row.pop('scheduler_pending_reason')
        else: row.update(pending_reason_observed_utc=snapshot, reason=row['scheduler_pending_reason'])
        jobs.append(row)
    active = [j for j in jobs if j['current_queue_confirmed'] and j['status'] == 'RUNNING']
    evaluation = [j for j in active if j.get('kind') in {'held-out evaluation', 'evaluation'}]
    training = [j for j in active if j.get('kind') in {'training', 'native training'}]
    unknown = [j for j in active if j not in training + evaluation]
    preparing = [j for j in prep if j['current_queue_confirmed'] and j['status'] == 'RUNNING']
    sources = copy.deepcopy(activity.get('sources', []))
    binding = dict(observation['source'], label='Current read-only Sofia partition/queue and mounted archive observation')
    if binding not in sources: sources.append(binding)
    activity.update(snapshot=snapshot, jobs=jobs, preparation_jobs=prep, partition=observation['partition'],
        partition_snapshot=snapshot, pending_reasons_observed_utc=snapshot,
        own_training_gpus=sum(j['gpus'] for j in training), own_running_training_jobs=len(training),
        own_evaluation_gpus=sum(j['gpus'] for j in evaluation), own_running_evaluation_jobs=len(evaluation),
        own_preparation_gpus=sum(j['gpus'] for j in preparing), own_running_preparation_jobs=len(preparing),
        own_unclassified_gpus=sum(j['gpus'] for j in unknown),
        own_total_running_gpus=sum(j['gpus'] for j in active + preparing),
        hemit_running_gpus=sum(j['gpus'] for j in active if j.get('dataset', '').lower() in {'hemit', 'hemit_dataset'}),
        pending_jobs=sum(row['status'] == 'PENDING' for row in current.values()),
        account_gpu_minute_limited_jobs=sum(row['scheduler_pending_reason'] == 'AssocGrpGRESMinutes' for row in current.values()),
        archive_availability=observation['archive_observation'], external_evaluations=observation['external_evaluations'],
        resource_scope='Sofia H200 counters exclude Ubuntu workstation GPUs; queue absence does not prove completion.',
        sources=sources)
    out['archive_availability'] = copy.deepcopy(observation['archive_observation'])
    out['live_resource_observation'] = dict(schema=observation['schema'], public_input_sha256=INPUT_SHA,
        snapshot=observation['snapshot'], source=observation['source'], no_scientific_score_authority=True)
    # Per-item deferred/source/checkpoint requirements remain untouched.
    return out
