"""Publish verified additions into the current snapshot without rebuilding history.

Only independently sealed collectors may add scores. Every previously published
evaluation object is retained exactly. This controller never imports model code.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
from pathlib import Path
import re

from refresh_live_results import clean, write, write_csv
from publication_policy import apply_policy
from mist_er_scientific_hold import effective_rankable, evaluation_held


EXCLUDED_DETAIL_KEYS = {'curves', 'gallery', 'distributions', 'configuration', 'live_status', 'research_validation_report'}
LOCAL_HAT_CHECKPOINTS = {
    'hat_l_charbonnier_lpips_long128_job1356114': '58545531c9e6be3c279a7c710782abb8b2833f99fa6731a260313277ede878c2',
    'hat_l_charbonnier_lpips_long256_job1356129': '584926fc3c2ad42cddeaedb0ed998af2ce9713e1875247c840b8e5af5c085850',
    'hat_l_l1_long128_job1356114': 'd9f5525c78353d15518ab90559df9c7e72e22d3e16fb05648ef25c6eeeefb1db',
    'hat_l_l1_long256_job1356129': '53af150634450d35e34b3d27c076f0835d841c380428b1a13d699b4e021d880e',
}
LOCAL_HAT_SOURCES = {
    'hat.py': 'f872d449053d621d84630c9ef781aaecdaa48fae4658e3b0e1b86949dae34ccf',
    'hat_arch.py': '6b1f648ff0da2022d9001db9258682c47554bda594f401004dec66ade0d938ca',
    'data.py': '0c5b3a63222a0a5a80a4d56117521112f4694ffa79b01ab50b2ec0f5a933c3c5',
    'metrics.py': 'f74def1f5a2c43311fcd170af1f3014ce26b66658e6c4f856c28d9fac5746974',
    'losses.py': '55e73c5234f34a077083dc7c7e0f3aba7da596da6985786ed7be1389dc1ed98f',
    'cache_fp32.py': 'e605816037c3f3e8acab9e3afc57692f3717703ab6391ea71fb26a89d87ba461',
}
LOCAL_HAT_RUNNER = '1a7bc8242b7a6e842e654652cd085f8649b42f0909c9e5f74e45991cf9bf752b'
ORION_FULL_CORE_COLLECTORS = ('orion_hat_completed_core', 'orion_histdist_completed_core')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def objects(rows):
    values = [((row['id'], e['id']), e) for row in rows for e in row['evaluations']]
    require(len(dict(values)) == len(values), 'Duplicate scientific evaluation identity')
    return dict(values)


def public_result_delta(runs, baseline):
    """Measure public additions against the delivered site, not staging repeats."""
    prior = objects(baseline['runs'])
    current = objects(runs.values())
    require(all(current.get(key) == value for key, value in prior.items()),
            'Actual previously published scientific object changed')
    return prior, set(current) - set(prior)


def preserve_whole_evaluations(runs, prior):
    """Keep old scientific objects after corroborating refresh metadata changes.

    Reused identifiers cannot acquire different scores/cohorts/checkpoints.
    Missing historical checkpoint hashes remain missing rather than retrofitted.
    """
    for (rid, eid), old in prior.items():
        require(rid in runs, 'Previously published scientific run disappeared')
        matches = [e for e in runs[rid]['evaluations'] if e['id'] == eid]
        require(len(matches) == 1, 'Previously published scientific object disappeared or duplicated')
        current = matches[0]
        require(all(current.get(k) == old.get(k) for k in ('dataset', 'marker', 'split', 'n', 'protocol', 'rankable', 'metrics')),
                'Existing evaluation identifier cannot acquire different scientific values')
        for key in ('checkpoint_sha256', 'manifest_sha256'):
            if old.get(key) is not None:
                require(current.get(key) == old[key], 'Existing selected-checkpoint or cohort lineage changed')
        runs[rid]['evaluations'] = [copy.deepcopy(old) if e['id'] == eid else e for e in runs[rid]['evaluations']]


def merge_reviewed_result(runs, result):
    """Merge separate reviewed results without replacing a run's score history."""
    for rid, update in result['run_updates'].items():
        require(rid in runs and 'evaluations' not in update,
                'Completed metadata patches cannot invent runs or replace evaluations')
        runs[rid].update(copy.deepcopy(update))
    for item in result['evaluations']:
        target = runs[item['run_id']]['evaluations']
        old = [e for e in target if e['id'] == item['evaluation']['id']]
        require(not old or old == [item['evaluation']], 'Reviewed collector changed an existing whole result')
        if not old:
            target.append(copy.deepcopy(item['evaluation']))


def collect_orion_full_core(workspace, runs, source=None):
    changes, proofs = [], {}
    for name in ORION_FULL_CORE_COLLECTORS:
        module = importlib.import_module(name)
        result = module.integrate(workspace, runs, source)
        merge_reviewed_result(runs, result)
        changes.extend(result['evaluations'])
        proofs[name] = result['public_proof']
    return changes, proofs


def reconcile_completed_local_activity(site, workspace, index, runs):
    """Replace stale HAT progress only after all eight exact reports are present."""
    import orion_hat_completed_core as core
    result = core.integrate(workspace, runs)
    require(len(result['evaluations']) == 8 and
            all(item['new_evaluation'] is False for item in result['evaluations']),
            'Local completion requires the eight exact reviewed HAT reports')
    packet = copy.deepcopy(index.get('local_evaluation_activity', {}))
    packet.update(captured_utc=result['observed_utc'], device='NVIDIA RTX 4080 SUPER (Ubuntu)',
        original_run_ids=list(core.RUN_IDS), source_sha256=copy.deepcopy(LOCAL_HAT_SOURCES),
        runner_sha256=LOCAL_HAT_RUNNER, remaining_estimate_hours=0,
        full_core_results_published=True, all_optional_literature_metrics_complete=False,
        qualification_fixture_sha256=core.FIXTURE_SHA256,
        independent_qualification_review_sha256=core.FINAL_REVIEW_SHA256,
        runs=[copy.deepcopy(result['run_updates'][rid]['local_evaluation']) for rid in core.RUN_IDS])
    # Validate the original queue, checkpoints, sources, geometry and full counts.
    apply_local_activity(index, runs, packet)
    # The generic activity renderer has no score authority. Restore the exact
    # independently qualified metadata after its provisional-status overlay.
    for rid, patch in result['run_updates'].items():
        runs[rid].update(copy.deepcopy(patch))
    write(Path(site) / 'dist/data/local-evaluation-activity.json', packet)
    return packet


def apply_metadata_gallery_additions(site, workspace, runs):
    """Exact committed inputs only; these adapters have zero score authority."""
    site = Path(site); public = {}
    gallery_fixture = site / 'tools/immutable_publication_inputs/orion_gallery_inputs.json'
    if gallery_fixture.exists():
        import orion_gallery_inputs as module
        module.install_assets(site / 'dist')
        path = site / 'dist/data/prediction-gallery.json'
        write(path, module.integrate(read(path)))
    breast_fixture = site / 'tools/immutable_publication_inputs/breast_gallery_recovery.json'
    if breast_fixture.exists():
        import breast_gallery_recovery as module
        value = module.load_input()
        counts = module.install_assets(site / 'dist')
        path = site / 'dist/data/prediction-gallery.json'
        write(path, module.integrate(read(path)))
        public['breast_gallery_recovery'] = dict(
            schema='reviewed_breast_gallery_recovery_public_audit_v1',
            native_render_completed_utc=value['native_render_completed_utc'],
            recovery_profile=module.PROFILE, input_sha256=module.INPUT_SHA,
            manifest_sha256=module.MANIFEST, archive_manifest_sha256=module.ARCHIVE,
            selected_checkpoints=sum(len(group['models']) for group in value['groups'].values()),
            comparison_group_count=sum(group['comparison_eligible'] for group in value['groups'].values()),
            new_marker_panels=sum(not group['existing_dataset'] for group in value['groups'].values()),
            fixed_fields_per_panel=10, **counts,
            panels=[dict(id=group['dataset_id'], source_dataset_id=group['source_dataset_id'], marker=group['marker'], comparison_eligible=group['comparison_eligible'])
                    for _, group in sorted(value['groups'].items())])
        write(site / 'dist/data/breast-gallery-recovery.json', public['breast_gallery_recovery'])
    bbdm_fixture = site / 'tools/immutable_publication_inputs/native_bbdm_ihc_gallery_20261207.json'
    if bbdm_fixture.exists():
        import native_bbdm_ihc_gallery as module
        counts = module.install_assets(site / 'dist')
        path = site / 'dist/data/prediction-gallery.json'
        write(path, module.integrate(read(path)))
        public['native_bbdm_ihc_gallery'] = counts
        write(site / 'dist/data/bbdm-ihc-gallery-recovery.json', counts)
    quality_fixture = site / 'tools/immutable_publication_inputs/native_palette_quality_20261207.json'
    if quality_fixture.exists():
        import native_palette_quality as module
        before = copy.deepcopy(objects(runs.values()))
        result = module.integrate(site, workspace, runs)
        require(result.get('evaluations') == [], 'Quality diagnostics cannot add benchmark scores')
        for rid, update in result['run_updates'].items():
            require(rid in runs, 'Quality diagnostics cannot create model runs')
            runs[rid].update(copy.deepcopy(update))
        require(objects(runs.values()) == before, 'Quality diagnostics changed scientific objects')
        public['native_palette_quality'] = result['public_audit']
    return public


def apply_default_reviewed_collectors(site, workspace, data, runs, policy, source):
    """Shared ordinary-refresh hooks, after old execution overlays have finished."""
    changes = []; proofs = {}
    for name in ('orion_completed_core', 'completed_nontraining_finals'):
        module = importlib.import_module(name); result = module.integrate(workspace, runs, source)
        for rid, update in result['run_updates'].items():
            require(rid in runs, 'Reviewed collector cannot invent a run')
            runs[rid].update(copy.deepcopy(update))
        for item in result['evaluations']:
            run = runs[item['run_id']]; old = [e for e in run['evaluations'] if e['id'] == item['evaluation']['id']]
            require(not old or old == [item['evaluation']], 'Reviewed collector changed an existing whole result')
            if not old: run['evaluations'].append(copy.deepcopy(item['evaluation']))
            changes.append(item)
        if name == 'completed_nontraining_finals':
            policy = module.admitted_policy(policy, result)
            data['completed_nontraining_finals'] = result['policy']
    new_changes, new_proofs = collect_orion_full_core(workspace, runs, source)
    changes.extend(new_changes)
    data['orion_full_core_publication'] = dict(
        comparison_protocol='ORION native256 box11 AlexNet core sums v1',
        evaluation_ids=sorted(item['evaluation']['id'] for item in new_changes),
        optional_literature_metrics_complete=False)
    import breast_marker_dcl_final as dcl
    for rid in dcl.RUN_IDS:
        runs[rid] = dcl.integrate_run(runs[rid], workspace)
        changes.extend(dict(run_id=rid, evaluation=e) for e in runs[rid]['evaluations'])
    policy = dcl.admit_policy(policy, workspace)
    import breast_completed_curves as curves
    for rid in curves.RUN_IDS: runs[rid] = curves.integrate_run(runs[rid], workspace)
    curves.write_downloads(site)
    proofs.update(apply_metadata_gallery_additions(site, workspace, runs))
    data.update(proofs)
    import live_resource_observation as resources
    data = resources.overlay(data, runs, workspace=workspace)
    from archive_readiness import apply_archive_observation
    archive = resources.load_observation(workspace)['archive_observation']
    gallery = Path(site) / 'dist/data/prediction-gallery.json'
    write(gallery, apply_archive_observation(read(gallery), archive))
    write(Path(site) / 'dist/data/archive-readiness.json', archive)
    note = 'The 26 TB archive is mounted and readable. Deferred recipes retain their individual data, checkpoint and original-source verification requirements.'
    if data['gpu_activity'].get('blocked'): data['gpu_activity']['blocked']['reason'] = note
    if data.get('training_audit'):
        data['training_audit']['archive_availability'] = copy.deepcopy(archive)
        if isinstance(data['training_audit'].get('blocked'), dict): data['training_audit']['blocked']['reason'] = note
    write(Path(site) / 'dist/data/gpu-activity.json', data['gpu_activity'])
    for filename in ('deferred-training.json', 'training-audit.json'):
        path = Path(site) / 'dist/data' / filename
        if path.exists():
            record = read(path); record['archive_availability'] = copy.deepcopy(archive)
            if isinstance(record.get('blocked'), dict): record['blocked']['reason'] = note
            if filename == 'deferred-training.json': record['archive_readiness_note'] = note
            write(path, record)
    local = Path(site) / 'dist/data/local-evaluation-activity.json'
    if local.exists(): apply_local_activity(data, runs, read(local))
    reconcile_completed_local_activity(site, workspace, data, runs)
    return data, policy, changes


def export_results(dist, index):
    keys = sorted({key for run in index['runs'] for e in run['evaluations'] for key in e['metrics']})
    # Historical metrics include a training_hours key. A distinct run-level
    # column prevents the duplicate CSV header from hiding either value.
    header = ['run_id', 'model', 'dataset', 'marker', 'split', 'protocol', 'tiles', 'rankable', 'comparison_rankable', 'scientific_hold_reason', 'run_training_hours'] + keys
    require(len(header) == len(set(header)), 'Duplicate result CSV column')
    write_csv(dist / 'downloads/results.csv', header,
        ([run['id'], run['name'], e['dataset'], e['marker'], e['split'], e['protocol'], e['n'], e['rankable'], effective_rankable(run, e), run['scientific_hold']['reason'] if evaluation_held(run, e) else '', run.get('training_hours')]
         + [e['metrics'].get(key) for key in keys] for run in index['runs'] for e in run['evaluations']))


def apply_local_activity(index, runs, packet):
    require(set(packet['original_run_ids']) == set(LOCAL_HAT_CHECKPOINTS)
            and len(packet['original_run_ids']) == 4
            and {row['run_id'] for row in packet['runs']} == set(LOCAL_HAT_CHECKPOINTS)
            and len(packet['runs']) == 4 and sum(row['status'] == 'running' for row in packet['runs']) <= 1,
            'Source-bound sequential Ubuntu evaluation queue required')
    require(packet['source_sha256'] == LOCAL_HAT_SOURCES and packet['runner_sha256'] == LOCAL_HAT_RUNNER
            and packet['device'] == 'NVIDIA RTX 4080 SUPER (Ubuntu)', 'Exact reviewed native Ubuntu evaluation source required')
    datetime.fromisoformat(packet['captured_utc'].replace('Z', '+00:00'))
    for row in packet['runs']:
        rid = row['run_id']
        require(rid in runs and runs[rid]['model'] == 'hat' and runs[rid]['datasets'] == ['orion']
                and row['evaluation_crop'] == 256
                and row['training_crop'] == (128 if '_long128_' in rid else 256)
                and row['checkpoint_sha256'] == LOCAL_HAT_CHECKPOINTS[rid]
                and row['status'] in {'running', 'queued', 'complete', 'failed', 'paused'},
                'Unexpected local evaluation identity, checkpoint or geometry')
        require(row['val']['expected'] == 12402 and row['test']['expected'] == 10952
                and all(type(row[split]['processed']) is int and 0 <= row[split]['processed'] <= row[split]['expected'] for split in ('val', 'test')),
                'Invalid local held-out progress')
        if row['status'] == 'complete':
            require(all(row[s]['processed'] == row[s]['expected'] for s in ('val', 'test')), 'A complete local evaluation needs both full counts')
        run = runs[rid]
        run['local_evaluation'] = copy.deepcopy(row)
        if row['status'] in {'running', 'queued'}:
            run.setdefault('historical_training_scheduler_status', run.get('scheduler_status'))
            run.update(execution_active=True, execution_phase='held_out_evaluation',
                execution_failed=False,
                state='Evaluating held-out splits on Ubuntu' if row['status'] == 'running' else 'Queued for held-out evaluation on Ubuntu',
                scheduler_status='LOCAL_EVALUATION_' + row['status'].upper(), status_as_of=packet['captured_utc'])
        else:
            run.update(execution_active=False, execution_failed=row['status'] == 'failed',
                execution_phase='evaluation_failed' if row['status'] == 'failed' else 'held_out_evaluation_complete' if row['status'] == 'complete' else 'evaluation_paused',
                state='Held-out evaluation complete / qualification pending' if row['status'] == 'complete' else 'Held-out evaluation failed / needs attention' if row['status'] == 'failed' else 'Held-out evaluation paused',
                scheduler_status='LOCAL_EVALUATION_' + row['status'].upper(), status_as_of=packet['captured_utc'])
    index['local_evaluation_activity'] = copy.deepcopy(packet)


def refresh(site, workspace, collectors=('orion', 'dcl', 'nonbreast', 'orion_full'), *, local_activity=None, public_baseline=None):
    site, workspace = Path(site), Path(workspace)
    dist = site / 'dist'
    before = read(dist / 'data/index.json')
    index = copy.deepcopy(before)
    prior = objects(before['runs'])
    public_before = read(public_baseline) if public_baseline is not None else before
    public_prior = objects(public_before['runs'])
    require(all(prior.get(key) == value for key, value in public_prior.items()),
            'Staging snapshot differs from the declared previously published baseline')
    runs = {row['id']: read(dist / 'data/runs' / (row['id'] + '.json')) for row in before['runs']}
    old_details = copy.deepcopy(runs)
    policy = read(site / 'tools/published-models.json')
    changes, sources, public_proofs = [], [], {}

    def source(path, label):
        path = Path(path)
        record = dict(file=str(path.resolve().relative_to(workspace.resolve())), sha256=digest(path), label=label)
        sources.append(record)
        return record

    def merge_result(result):
        for rid, update in result['run_updates'].items():
            require(rid in runs, 'A completed collector cannot invent a run identity')
            runs[rid].update(copy.deepcopy(update))
        for row in result['evaluations']:
            target = runs[row['run_id']]['evaluations']
            previous = [e for e in target if e['id'] == row['evaluation']['id']]
            require(not previous or previous == [row['evaluation']], 'Previously published completed result changed')
            if not previous:
                target.append(copy.deepcopy(row['evaluation']))
        changes.extend(result['evaluations'])

    if public_baseline is not None:
        source(public_baseline, 'Previously delivered public index; staging rebuilds are not new publications')

    if 'orion' in collectors:
        import orion_completed_core as module
        result = module.integrate(workspace, runs, source)
        merge_result(result)
        public_proofs['orion_core'] = result['public_proof']
    if 'nonbreast' in collectors:
        import completed_nontraining_finals as module
        result = module.integrate(workspace, runs, source)
        merge_result(result)
        policy = module.admitted_policy(policy, result)
        public_proofs['completed_nontraining_finals'] = result['policy']
        index['completed_nontraining_finals'] = copy.deepcopy(result['policy'])
    if 'orion_full' in collectors:
        new_changes, new_proofs = collect_orion_full_core(workspace, runs, source)
        changes.extend(new_changes)
        public_proofs.update(new_proofs)
        index['orion_full_core_publication'] = dict(
            comparison_protocol='ORION native256 box11 AlexNet core sums v1',
            evaluation_ids=sorted(item['evaluation']['id'] for item in new_changes),
            optional_literature_metrics_complete=False)
    if 'dcl' in collectors:
        import breast_marker_dcl_final as module
        for rid in module.RUN_IDS:
            old = runs[rid]
            updated = module.integrate_run(old, workspace)
            previous = {e['id'] for e in old['evaluations']}
            runs[rid] = updated
            changes.extend(dict(run_id=rid, evaluation=e, new_evaluation=e['id'] not in previous) for e in updated['evaluations'])
        policy = module.admit_policy(policy, workspace)
        public_proofs['DCL_MIST_ER'] = dict(input_sha256=module.INPUT_SHA, run_ids=sorted(module.RUN_IDS))
        if index.get('breast_marker_expansion'):
            from breast_marker_finals import final_campaign_summary
            ids = set(policy.get('breast_marker_qualified_run_ids', []))
            released = [runs[row['run_id']] for row in index['breast_marker_expansion']['rows'] if row.get('run_id') in runs]
            index['breast_marker_expansion'] = final_campaign_summary(index['breast_marker_expansion'], released, ids)
    if 'curves' in collectors:
        import breast_completed_curves as module
        for rid in module.RUN_IDS:
            runs[rid] = module.integrate_run(runs[rid], workspace)
        module.write_downloads(site)

    # Campaign cards describe the same completed rows as the score table.
    campaign = index.get('hemit_campaign')
    if campaign:
        for row in campaign.get('rows', []):
            run = runs.get(row.get('run_id'))
            if run and run.get('evaluation_complete'):
                row.update(status='evaluated', training_complete=True, evaluation_complete=True,
                           evaluated=True, reason='Native training adequacy and full selected-checkpoint validation/test results independently verified.')
        from collections import Counter
        campaign['counts'] = dict(Counter(row['status'] for row in campaign.get('rows', [])))
        campaign['completed_models'] = campaign['counts'].get('evaluated', 0)
        campaign['unfinished_models'] = sum(bool(row.get('run_id')) and row['status'] != 'evaluated' for row in campaign.get('rows', []))
        by_id = {row.get('run_id'): row for row in campaign.get('rows', []) if row.get('run_id')}
        campaign['runs'] = [copy.deepcopy(by_id.get(row.get('run_id', row.get('id')), row)) for row in campaign.get('runs', [])]
    qualified_ids = {row['run_id'] for row in changes}
    for rid in qualified_ids:
        run = runs[rid]
        if type(run.get('parent_step')) is int and type(run.get('last_step')) is int:
            require(run['last_step'] >= run['parent_step'], 'Native continuation ends before its parent')
            run['new_optimizer_updates'] = run['last_step'] - run['parent_step']
    for campaign_key in ('followup_campaigns',):
        for row in index.get(campaign_key, []):
            if row.get('run_id') in qualified_ids:
                row['state'] = 'Evaluated'
    if index.get('runnable_campaign'):
        for row in index['runnable_campaign'].get('runs', []):
            if row.get('run_id') in qualified_ids:
                row.update(state='Evaluated', training_complete=True, evaluation_complete=True)
    if index.get('gpu_activity'):
        gpu = index['gpu_activity']
        gpu['jobs'] = [job for job in gpu['jobs'] if job.get('run_id') not in qualified_ids]
        running = [job for job in gpu['jobs'] if job['status'] == 'RUNNING']
        training = [job for job in running if job.get('kind') != 'held-out evaluation']
        evaluating = [job for job in running if job.get('kind') == 'held-out evaluation']
        gpu.update(own_training_gpus=sum(job['gpus'] for job in training), own_running_training_jobs=len(training),
                   own_evaluation_gpus=sum(job['gpus'] for job in evaluating), own_running_evaluation_jobs=len(evaluating))

    resource_input = site / 'tools/immutable_publication_inputs/live_resources_20261207.json'
    if resource_input.exists():
        import live_resource_observation as resources
        index = resources.overlay(index, runs, workspace=workspace)
        archive = resources.load_observation(workspace)['archive_observation']
        from archive_readiness import apply_archive_observation
        gallery_path = dist / 'data/prediction-gallery.json'
        write(gallery_path, apply_archive_observation(read(gallery_path), archive))
        write(dist / 'data/archive-readiness.json', archive)
        gpu = index['gpu_activity']
        allowed_models = {model['id'] for model in index['models']}
        gpu['unclassified_allocations'] = [job for job in gpu['jobs'] if job.get('model') not in allowed_models]
        gpu['jobs'] = [job for job in gpu['jobs'] if job.get('model') in allowed_models]
        archive_note = ('The 26 TB archive is mounted and readable. Deferred records retain their individual checkpoint, source, data and learning-rate checks. Training and evaluation status comes from its dated scheduler observation.')
        if gpu.get('blocked'): gpu['blocked']['reason'] = archive_note
        if index.get('training_audit'):
            index['training_audit']['archive_availability'] = copy.deepcopy(archive)
            if isinstance(index['training_audit'].get('blocked'), dict):
                index['training_audit']['blocked']['reason'] = archive_note
        write(dist / 'data/gpu-activity.json', gpu)
        for filename in ('deferred-training.json', 'training-audit.json'):
            path = dist / 'data' / filename
            if not path.exists(): continue
            record = read(path); record['archive_availability'] = copy.deepcopy(archive)
            if isinstance(record.get('blocked'), dict): record['blocked']['reason'] = archive_note
            if filename == 'deferred-training.json': record['archive_readiness_note'] = archive_note
            write(path, record)

    if local_activity is not None:
        packet = read(local_activity)
        body = json.dumps(packet)
        require(not any(value in body for value in ('/home/', '/Users/', '/sofia/', 'vsc20775', 'patient_id', 'case_id')), 'Private local activity fields')
        apply_local_activity(index, runs, packet)
        write(dist / 'data/local-evaluation-activity.json', packet)
        source(local_activity, 'Saved Ubuntu evaluation progress; separate from H200 cluster allocations')

    if 'orion_full' in collectors:
        reconcile_completed_local_activity(site, workspace, index, runs)

    quality_proofs = apply_metadata_gallery_additions(site, workspace, runs)
    public_proofs.update(quality_proofs)
    index.update(quality_proofs)

    after = objects(runs.values())
    require(all(after.get(key) == value for key, value in prior.items()), 'Previously published scientific object changed')
    allowed = {(row['run_id'], row['evaluation']['id']): row['evaluation'] for row in changes}
    require(set(after) - set(prior) <= set(allowed), 'Unreviewed score entered the publication')
    stamp = max([before['snapshot']] + [e.get('as_of', before['snapshot']) for row in runs.values() for e in row['evaluations']]
                + ([read(local_activity)['captured_utc']] if local_activity else [])
                + ([index['live_resource_observation']['snapshot']] if index.get('live_resource_observation') else []))
    if index.get('local_evaluation_activity'):
        stamp = max(stamp, index['local_evaluation_activity']['captured_utc'])
    if index.get('breast_gallery_recovery'):
        stamp = max(stamp, index['breast_gallery_recovery']['native_render_completed_utc'])
    if index.get('native_bbdm_ihc_gallery'):
        stamp = max(stamp, index['native_bbdm_ihc_gallery']['native_render_completed_utc'])
    index['snapshot'] = stamp
    index['runs'] = []
    for rid, run in runs.items():
        if run.get('curves') != old_details[rid].get('curves') and run.get('curves'):
            write_csv(dist / 'downloads' / (rid + '_curves.csv'), ['tag', 'step_or_epoch', 'value'],
                ([tag, x, y] for tag, points in run['curves'].items() for x, y in points))
        if run != old_details[rid]:
            write(dist / 'data/runs' / (rid + '.json'), run)
        row = {key: value for key, value in run.items() if key not in EXCLUDED_DETAIL_KEYS}
        row.update(has_curves=bool(run.get('curves')), image_count=len(run.get('gallery', [])), distribution_splits=list(run.get('distributions', {})))
        index['runs'].append(row)
    for model in index['models']:
        mine = [row for row in index['runs'] if row['model'] == model['id']]
        model.update(runs=len(mine), evaluated_runs=sum(any(e.get('rankable') and e['split'] == 'test' for e in row['evaluations']) for row in mine),
            datasets=sorted({e['dataset'] for row in mine for e in row['evaluations'] if e.get('rankable')}))
    for key in {key for row in runs.values() for e in row['evaluations'] for key in e['metrics']} - set(index['metrics']):
        index['metrics'][key] = dict(label=key.replace('_', ' ').title(), direction='—', unit='recorded units', description='Source-specific recorded diagnostic; consult its metric protocol.')
    _, public_new = public_result_delta(runs, public_before)
    require(public_new <= set(allowed), 'Each addition to the public baseline needs a reviewed score collector')
    new = [dict(run=rid, evaluation=eid, dataset=after[rid, eid]['dataset'], split=after[rid, eid]['split'],
                source_sha256=after[rid, eid].get('evidence', {}).get('sha256')) for rid, eid in public_new]
    index['audit'].update(previous_published_evaluation_objects_preserved=len(public_prior), new_rows_since_previous_snapshot=len(new),
        unstained_result_rows_verified=sum(e.get('rankable') and row['task'] == 'unstained' for row in index['runs'] for e in row['evaluations']),
        completed_results_publication='data/completed-results-publication.json')
    proof = dict(schema='verified-completed-results-publication-v1', observed_utc=stamp,
        exported_utc=datetime.now(timezone.utc).isoformat(), previously_published_evaluation_objects_preserved=len(public_prior),
        previous_public_index_sha256=digest(public_baseline) if public_baseline is not None else None,
        staging_evaluation_objects_preserved=len(prior),
        new_result_rows=sorted(new, key=lambda row: (row['run'], row['evaluation'])), sources=sources, qualification=public_proofs,
        no_new_training=True)
    (site / 'tools/published-models.json').write_text(json.dumps(policy, indent=2, ensure_ascii=False) + '\n')
    write(dist / 'data/index.json', index)
    write(dist / 'data/completed-results-publication.json', proof)
    for filename in ('reconciliation.json', 'refresh-provenance.json'):
        record = read(dist / 'data' / filename)
        record.setdefault('completed_results_publications', []).append(dict(file='data/completed-results-publication.json', new_rows=len(new)))
        if filename == 'reconciliation.json': record['audit'] = index['audit']
        write(dist / 'data' / filename, record)
    if index.get('breast_marker_expansion'): write(dist / 'data/breast-marker-expansion.json', index['breast_marker_expansion'])
    if index.get('hemit_campaign'): write(dist / 'data/hemit-campaign.json', index['hemit_campaign'])
    if index.get('runnable_campaign'): write(dist / 'data/runnable-campaign.json', index['runnable_campaign'])
    export_results(dist, index)
    apply_policy(dist, policy)
    published = read(dist / 'data/index.json')
    require(all(objects(published['runs']).get(key) == value for key, value in prior.items()), 'Publication filtering changed historical scores')
    old_summary = read(dist / 'data/visual-summary.json')
    from build_visual_summary import build
    historical_activity_sources = [row for row in old_summary.get('provenance', [])
        if row.get('label') != 'Current reconciled benchmark inventory'
        and not str(row.get('href', '')).startswith('data/runs/')]
    summary = build(dist, workspace, activity_override=(old_summary['activity'], historical_activity_sources))
    if summary.get('coverage_balance') is None and old_summary.get('coverage_balance'):
        summary['coverage_balance'] = copy.deepcopy(old_summary['coverage_balance'])
    write(dist / 'data/visual-summary.json', summary)
    # Invalidate the module import and its parent loader together.
    app = dist / 'app.js'
    app_text = app.read_text()
    for module_name in ('overview.js', 'prediction-gallery.js'):
        app_text = re.sub(r'(\./' + re.escape(module_name) + r')(?:\?[^\"\']*)?',
                          r'\1?v=' + digest(dist / module_name)[:12], app_text)
    app.write_text(app_text)
    html = dist / 'index.html'
    html.write_text(re.sub(r'src="app\.js(?:\?v=[^"]*)?"', 'src="app.js?v=' + digest(app)[:12] + '"', html.read_text()))
    return dict(passed=True, new_evaluations=len(new), preserved_evaluation_objects=len(public_prior), runs=len(published['runs']), snapshot=stamp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--site', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--collectors', default='orion,dcl,nonbreast,orion_full')
    parser.add_argument('--local-activity', type=Path)
    parser.add_argument('--public-baseline', type=Path, help='Exact previously delivered public index, when rebuilding a staged update')
    args = parser.parse_args()
    print(json.dumps(refresh(args.site, args.workspace, tuple(args.collectors.split(',')), local_activity=args.local_activity, public_baseline=args.public_baseline), indent=2))
