"""Finish the original HEMIT panel without rescoring its six published finals.

BBDM may legitimately finish in the parent: the immutable native controller
validates its full checkpoint, replays the stronger policy, and records a
reference-only no-op. I2SB requires its real migrated child and native GPU gate.
Only full final reports supply scores; no model/checkpoint/ML imports occur.
"""
from __future__ import annotations
import ast
import copy
import hashlib
import json
import math
from pathlib import Path

from hemit_dataset_results import (CHANNELS, COUNTS, HEX, MARKER, PROTOCOL,
    finite, jsonl, merge_allocations, numerical_metrics, read, require, sha)
from hemit_expansion_final import BASE_SOURCE, _extract, bound, recipe_digest, verify_protocol

PARENT = 'hemit_benchmark_20261125_v1'
NATIVE = 'hemit_native_schedule_20261125_v1'
SOURCE_CONTROLLER = '9c766aaa35b8d92fb5d0998a0135a67b41392235387962c61d5788258c7699a5'
NATIVE_CONTROLLER = '279792ea2bd211a73628cef6143b4de5f479aaff9d7b79475a92c730326355f1'


def replay_original(cfg, model, rows, status, minimum):
    """Site-side independent replay of full, gap-free original native history."""
    require(model in {'bbdm', 'i2sb'} and minimum == (
        dict(kind='updates', horizon=100000, guard_field='warmup_steps', guard=100001, patience=15) if model == 'bbdm' else
        dict(kind='updates', horizon=80000, guard_field='warmup_checks', guard=40, patience=8)),
        'Unknown original native adequacy policy')
    require(cfg['train'].get('until_plateau') is True and cfg['train']['max_steps'] == minimum['horizon']
        and cfg['validation']['early_stopping']['patience'] == minimum['patience']
        and cfg['data'].get('max_val_samples') is None and cfg['validation'].get('unpadded') is True,
        'Original native horizon/full-validation policy changed')
    if model == 'bbdm':
        require(cfg['train']['schedule'] == 'constant' and cfg['train']['lr'] == .0001
            and cfg['ema'] == dict(enabled=True, decay=.999), 'Native BBDM LR/EMA changed')
    cadence = cfg['train']['validate_every']
    require(cadence == 2000 and [row.get('step', row.get('global_step')) for row in rows]
        == list(range(cadence, status['step'] + 1, cadence)), 'Original full history is missing/duplicated/truncated')
    best, bad = math.inf, 0
    delta = cfg['validation']['early_stopping']['min_delta']
    for check, row in enumerate(rows, 1):
        val = row['validation']; require(val.get('samples') == 630 or (model == 'bbdm' and val.get('samples') is None),
            'Original history has partial validation')
        score = val['lpips']; require(finite(score), 'Nonfinite original validation LPIPS')
        eligible = row.get('step', row.get('global_step')) >= minimum['guard'] if model == 'bbdm' else check > minimum['guard']
        if score < best - delta: best, bad = score, 0
        elif eligible: bad += 1
    require(status.get('complete') is True and status.get('early_stop') is True
        and status.get('budget_pause') is False and status['step'] >= minimum['horizon']
        and bad >= minimum['patience'], 'Original run has not completed native reference plus fresh patience')
    return dict(independently_replayed_native_adequacy=True, adequate=True, minimum=minimum,
        full_validation_checks=len(rows), last_full_validation_position=status['step'],
        fresh_bad_checks_after_horizon=bad, validation_field_count=630, test_used_for_selection=False)


def load_original_profile(workspace):
    base = Path(workspace) / 'artifacts/new_datasets_20261125'
    manifest = read(base / 'deployment/source_manifest.json')
    require(manifest['source_sha256'] == BASE_SOURCE, 'Original HEMIT source is unreviewed')
    code = base / 'deployment/source_snapshot/code'
    for row in manifest['files']:
        path = code / row['path']
        require(path.resolve().is_relative_to(code.resolve()) and path.stat().st_size == row['bytes']
            and sha(path) == row['sha256'], 'Original frozen source changed: ' + row['path'])
    digest = hashlib.sha256()
    for folder in ('src', 'scripts', 'configs/priority_suite', 'hpc'):
        for path in sorted((code / folder).rglob('*')):
            if path.is_file() and path.suffix in {'.py', '.yml', '.slurm', '.sh'} and '__pycache__' not in path.parts:
                digest.update(str(path.relative_to(code)).encode()); digest.update(path.read_bytes())
    require(digest.hexdigest() == BASE_SOURCE, 'Original source fingerprint changed')
    parent_plan_path = base / 'model_integration/prepared_hemit/campaign.json'
    native_root = base / 'hemit/native_schedule_continuation'
    native_plan_path = native_root / 'prepared/campaign.json'
    native_controller = native_root / 'controller.py'; parent_controller = code / 'scripts/run_new_dataset_campaign.py'
    review = read(native_root / 'prepared/independent_submission_review.json')
    parent_review = read(base / 'deployment/submission_review.json')
    require(review.get('passed') is True and review['source_sha256'] == BASE_SOURCE
        and review['controller_sha256'] == sha(native_controller) == NATIVE_CONTROLLER
        and review['campaign_sha256'] == sha(native_plan_path), 'Native continuation review binding changed')
    require(parent_review.get('passed') is True and parent_review['source_sha256'] == BASE_SOURCE
        and parent_review['campaign_sha256'] == sha(parent_plan_path)
        and sha(parent_controller) == SOURCE_CONTROLLER, 'Original parent review/controller changed')
    env = dict(math=math, json=json, copy=copy, hashlib=hashlib, Path=Path,
        sha256=sha, __file__=str(parent_controller))
    _extract(parent_controller, env, {'uses_discriminator', 'recipe_digest', 'verify_gate'})
    parent_gate = env['verify_gate']
    # These metadata functions do not import Torch. The sole conditional HEMIT
    # dormant-set import is unreachable for this two-model scope and replaced
    # by its declared name; no ordinary model module is imported.
    native_env = dict(math=math, json=json, copy=copy, hashlib=hashlib, Path=Path,
        __file__=str(native_controller), sha=sha, HEMIT_DORMANT_NAMES=frozenset())
    _extract(native_controller, native_env, {'SOURCE', 'MODELS', 'recipe', 'expected_step', 'valid_sha'})
    node = next(n for n in ast.parse(native_controller.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'verify_saved_gate')
    class StripDormantImport(ast.NodeTransformer):
        def visit_ImportFrom(self, item):
            require(item.module == 'run_new_dataset_campaign' and [a.name for a in item.names] == ['HEMIT_DORMANT_NAMES'], 'Unreviewed native gate import')
            return ast.Pass()
    node = StripDormantImport().visit(copy.deepcopy(node))
    require(not any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(node)), 'Native metadata gate imports training code')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(native_controller), 'exec'), native_env)
    return dict(parent_plan=read(parent_plan_path), native_plan=read(native_plan_path),
        parent_plan_path=parent_plan_path, native_plan_path=native_plan_path,
        parent_gate=parent_gate, native_env=native_env, base=base, native_root=native_root,
        source_paths=[base / 'deployment/source_manifest.json', base / 'deployment/submission_review.json',
            native_root / 'prepared/independent_submission_review.json', native_controller])


def original_evaluations(report, cfg, task, captured, source_binding):
    require(report['source_sha256'] == BASE_SOURCE and report['protocol'] == cfg['paired_protocol']
        and report.get('clinical_score_evaluation') is False and report.get('partial', False) is False
        and report['metric_protocol'] == cfg['paired_protocol']['metric_protocol']
        and report['full_split_counts'] == dict(val=630, test=945)
        and set(report['full_splits']) == {'val', 'test'} and HEX.fullmatch(report['checkpoint_sha256'])
        and report['checkpoint'] == str(Path(task['run_dir']) / 'best.pt'), 'Original final report/selected checkpoint changed')
    rid = f'hemit_dataset__{task["model"]}_seed42'; results = []
    for split, record in report['full_splits'].items():
        raw = record['per_dataset']['HEMIT']
        require(record['n'] == raw['n'] == COUNTS[split] and set(record['per_dataset']) == {'HEMIT'}
            and record['manifest_sha256'] == cfg['paired_protocol']['manifest_sha256'][split]
            and 'delta_e76' not in raw['metrics'] and 'dab' not in raw, 'Original numerical final report is partial or misinterpreted')
        values, coverage, channels = numerical_metrics(record)
        require(all(finite(v) for v in values.values()), 'Original numerical metrics must be finite')
        for channel in CHANNELS:
            row = raw['fluorescence_channels'][channel]; n = row['pcc_defined_tiles']; pcc = row['pcc_mean_defined_tiles']
            frac = raw['metrics']['pcc_valid_fraction_' + channel]; total = raw['metrics']['pcc_sum_per_tile_' + channel]
            require((pcc is None if n == 0 else finite(pcc) and -1 <= pcc <= 1)
                and math.isclose(frac * COUNTS[split], n, abs_tol=1e-8)
                and (math.isclose(total, 0., abs_tol=1e-12) if n == 0 else math.isclose(total / frac, pcc, rel_tol=1e-8, abs_tol=1e-8)),
                'Original conditional PCC/coverage disagrees with total-denominator metrics')
        eid = hashlib.sha256(f'{rid}|{split}|{PROTOCOL}'.encode()).hexdigest()[:12]
        results.append(dict(id=eid, dataset='hemit_dataset', marker=MARKER, split=split, n=COUNTS[split],
            protocol=PROTOCOL, comparison_protocol=PROTOCOL, metrics=values, coverage=coverage,
            fluorescence_channels=channels, rankable=True, partial=False, target_space='mif', target_channels=list(CHANNELS),
            crop_size=256, checkpoint_sha256=report['checkpoint_sha256'], manifest_sha256=record['manifest_sha256'],
            source_sha256=BASE_SOURCE, metric_protocol=report['metric_protocol'],
            evidence=dict(file=source_binding['file'], sha256=source_binding['sha256']), as_of=captured,
            evaluation_scope='in_domain_frozen_author_field_split', clinical_score_evaluation=False))
    return results


def integrate_original_final(workspace, runs, source, *, evidence=None):
    """Add only original BBDM/I2SB finals, preserving every existing evaluation."""
    import yaml
    workspace = Path(workspace); root = workspace / 'artifacts/hemit_expansion_20261127'
    if evidence is None:
        evidence = read(bound(workspace, read(root / 'site_evidence/latest.json'), 'manifest'))
    snapshot_path = bound(workspace, evidence, 'progress_snapshot', 'progress_sha256')
    snapshot = read(snapshot_path); profile = load_original_profile(workspace)
    staged, records = {}, {}
    for row in evidence['files']:
        key = (row['campaign'], row['model'], row['name'])
        require(key not in staged, 'Duplicate original metadata capture')
        staged[key] = bound(workspace, row, 'local_path'); records[key] = row
    captures = {(Path(c['root']).name, t['model']): t for c in snapshot['campaigns'] for t in c.get('tasks', [])}
    ready_path = profile['base'] / 'hemit/final_receipts/readiness.json'; ready = read(ready_path)
    require(sha(ready_path) == 'c595304eaa56c01e1d1861d954a27f4186f94468b33d8f26ff1293d794101a8d', 'Original readiness changed')
    result = dict(run_updates={}, evaluations=[], pending=[], sources=[], policy={})
    shared_sources = [source(path, 'Original HEMIT source and independently reviewed native continuation') for path in profile['source_paths']]
    shared_sources.append(source(snapshot_path, 'Fresh original HEMIT native completion/GPU proof capture'))
    result['sources'] = shared_sources
    for model in ('bbdm', 'i2sb'):
        pt = next(t for t in profile['parent_plan']['tasks'] if t['model'] == model)
        nt = next(t for t in profile['native_plan']['tasks'] if t['model'] == model)
        parent = {name: p for (c, m, name), p in staged.items() if c == PARENT and m == model}
        child = {name: p for (c, m, name), p in staged.items() if c == NATIVE and m == model}
        captured_provenance = captures.get((NATIVE, model), {}).get('files', {}).get('continuation_provenance.json')
        needed_parent = {'config.yml', 'history.jsonl', 'allocation_time.jsonl', 'status.json', 'training_source.json', 'final_evaluation.json'}
        needed_child = needed_parent | {'continuation_complete.json'} if model == 'i2sb' else set()
        if not captured_provenance:
            needed_child |= {'continuation_provenance.json'}
        rid = f'hemit_dataset__{model}_seed42'
        if not needed_parent <= set(parent) or not needed_child <= set(child):
            result['pending'].append(dict(run_id=rid, reason='Full original native completion capture missing',
                missing_parent=sorted(needed_parent - set(parent)), missing_child=sorted(needed_child - set(child))))
            continue
        for campaign, task, files, names in ((PARENT, pt, parent, needed_parent), (NATIVE, nt, child, needed_child)):
            for name in names:
                require(records[(campaign, model, name)]['remote_path'] == str(Path(task['run_dir']) / name), 'Original metadata captured from wrong run')
        pcfg = yaml.safe_load(parent['config.yml'].read_text())
        prepared_parent = profile['parent_plan_path'].parent / 'configs' / Path(pt['config']).name
        require(sha(prepared_parent) == pt['config_sha256'] and recipe_digest(pcfg) == pt['scientific_config_sha256'], 'Original parent recipe changed')
        verify_protocol(pcfg, pt, ready)
        origin = read(parent['training_source.json'])
        require(origin['source_sha256'] == BASE_SOURCE and origin['controller_sha256'] == SOURCE_CONTROLLER
            and origin['scientific_config_sha256'] == pt['scientific_config_sha256'] and origin['world_size'] == 4
            and origin['model'] == model and origin['dataset'] == 'HEMIT', 'Original parent training lineage changed')
        gate_record = captures.get((PARENT, model), {}).get('gate_files', {}).get('smoke_receipt.json')
        require(gate_record and HEX.fullmatch(gate_record.get('sha256', '')) and isinstance(gate_record.get('data'), dict)
            and gate_record.get('path') == str(Path(pt['smoke_run']) / 'smoke_receipt.json'), 'Original four-GPU parent gate missing')
        parent_gate = gate_record['data']; profile['parent_gate'](parent_gate, pt, pcfg)
        require(all(parent_gate.get(k) is True for k in ('full_width', 'resume', 'actual_model_tensor_update'))
            and parent_gate.get('production_quality_result') is False
            and recipe_digest(parent_gate['recipe']) == pt['scientific_config_sha256']
            and all(HEX.fullmatch(parent_gate.get(k, '')) for k in ('first_leg_checkpoint_sha256', 'resumed_checkpoint_sha256'))
            and parent_gate['first_leg_checkpoint_sha256'] != parent_gate['resumed_checkpoint_sha256'], 'Original gate is not actual full-width learned/resumed inference')
        learned = parent_gate['native_learned_evidence']['generator' if model == 'bbdm' else 'online']
        require(learned['parameters'] == (138289923 if model == 'bbdm' else 552814083)
            and learned.get('parameter_states', 0) > 0, 'Original native diffusion capacity missing')
        if 'continuation_provenance.json' in child:
            provenance = read(child['continuation_provenance.json']); provenance_sha = sha(child['continuation_provenance.json'])
        else:
            require(captured_provenance and isinstance(captured_provenance.get('data'), dict)
                and HEX.fullmatch(captured_provenance.get('sha256', ''))
                and captured_provenance.get('path') == str(Path(nt['run_dir']) / 'continuation_provenance.json'),
                'Actual captured continuation/no-op provenance missing')
            provenance, provenance_sha = captured_provenance['data'], captured_provenance['sha256']
        if captured_provenance:
            require(captured_provenance['sha256'] == provenance_sha, 'Staged/captured native provenance disagrees')
        require(provenance['schema'] == 'native_schedule_continuation_migration_v1'
            and provenance['source_sha256'] == BASE_SOURCE and provenance['controller_sha256'] == NATIVE_CONTROLLER
            and provenance['scientific_config_sha256'] == nt['scientific_config_sha256']
            and provenance['parent_run_dir'] == pt['run_dir'] and provenance['minimum'] == nt['native_schedule_policy']
            and provenance.get('test_used_for_selection') is False and HEX.fullmatch(provenance['parent_checkpoint_sha256']),
            'Native continuation/no-op provenance changed')
        for name in needed_parent:
            require(provenance['parent_metadata'][name] == sha(parent[name]), 'Native provenance parent metadata changed: ' + name)
        parent_report = read(parent['final_evaluation.json'])
        require(provenance['parent_full_evaluation_sha256'] == sha(parent['final_evaluation.json'])
            and provenance['parent_best_sha256'] == parent_report['checkpoint_sha256'], 'Selected parent/full-evaluation binding changed')
        if model == 'bbdm':
            require(provenance['not_needed'] is True and provenance['parent_position'] == read(parent['status.json'])['step'],
                'BBDM parent is not an independently qualified reference-only no-op')
            files, cfg, task, report = parent, pcfg, pt, parent_report
            complete = None
        else:
            require(provenance['not_needed'] is False, 'I2SB native child must have actual migrated updates')
            files, task = child, nt; cfg = yaml.safe_load(child['config.yml'].read_text()); report = read(child['final_evaluation.json'])
            prepared = profile['native_plan_path'].parent / 'configs' / Path(nt['config']).name
            require(sha(prepared) == nt['config_sha256'] and recipe_digest(cfg) == nt['scientific_config_sha256'], 'Native I2SB recipe changed')
            verify_protocol(cfg, nt, ready)
            native_origin = read(child['training_source.json'])
            require(native_origin['source_sha256'] == BASE_SOURCE and native_origin['controller_sha256'] == NATIVE_CONTROLLER
                and native_origin['scientific_config_sha256'] == nt['scientific_config_sha256'] and native_origin['world_size'] == 4,
                'I2SB native child training lineage changed')
            parent_lines = parent['history.jsonl'].read_bytes()
            require(child['history.jsonl'].read_bytes().startswith(parent_lines), 'Native inherited validation history changed')
            proof = provenance.get('state_preservation', {})
            require(HEX.fullmatch(proof.get('preserved_payload_sha256', '')) and proof.get('all_original_component_sha256')
                and set(proof.get('explicit_counter_changes', {})) == {'early_stopping', 'complete'}
                and {'model', 'ema_model', 'training_model', 'optimizer', 'scheduler', 'global_step', 'world_size', 'rng_states',
                     'sampler_epoch', 'batch_offset', 'early_stopping'} <= set(proof['all_original_component_sha256'])
                and all(HEX.fullmatch(v) for v in proof['all_original_component_sha256'].values()), 'Native full typed state migration proof missing')
            native_gate = captures.get((NATIVE, model), {}).get('gate_files', {}).get('continuation_gate.json')
            require(native_gate and isinstance(native_gate.get('data'), dict) and HEX.fullmatch(native_gate.get('sha256', ''))
                and native_gate.get('path') == str(Path(nt['smoke_run']) / 'continuation_gate.json'), 'Real native I2SB GPU gate missing')
            env = profile['native_env']; env['sha'] = lambda path: provenance_sha if str(path) == str(Path(nt['run_dir']) / 'continuation_provenance.json') else sha(path)
            env['verify_saved_gate'](native_gate['data'], nt, cfg, provenance)
            complete = read(child['continuation_complete.json'])
            require(complete.get('complete') is True and complete['source_sha256'] == BASE_SOURCE
                and complete['scientific_config_sha256'] == nt['scientific_config_sha256']
                and complete['selected_checkpoint_sha256'] == report['checkpoint_sha256']
                and complete['final_report_sha256'] == sha(child['final_evaluation.json'])
                and complete.get('test_used_for_selection') is False, 'Native I2SB final completion/report binding changed')
        status = read(files['status.json']); rows = jsonl(files['history.jsonl'])
        adequacy = replay_original(cfg, model, rows, status, nt['native_schedule_policy'])
        binding = source(files['final_evaluation.json'], 'Original HEMIT selected-checkpoint full VAL630/TEST945 final')
        require(rid in runs, 'Original HEMIT run is not registered')
        for evaluation in original_evaluations(report, cfg, task, snapshot['captured_utc'], binding):
            previous = next((e for e in runs[rid].get('evaluations', []) if e['id'] == evaluation['id']), None)
            if previous:
                require({k: v for k, v in previous.items() if k not in {'as_of', 'evidence'}} == {k: v for k, v in evaluation.items() if k not in {'as_of', 'evidence'}}
                    and previous['evidence']['sha256'] == evaluation['evidence']['sha256'], 'Published original HEMIT evaluation changed')
                evaluation = copy.deepcopy(previous)
            result['evaluations'].append(dict(run_id=rid, evaluation=evaluation, new_evaluation=previous is None))
        compute = merge_allocations([files['allocation_time.jsonl']])
        result['run_updates'][rid] = dict(state='Evaluated', scheduler_status='Complete', training_complete=True,
            evaluation_complete=True, native_adequacy_verified=True, native_adequacy=adequacy,
            native_minimum=nt['native_schedule_policy'], checkpoint_sha256=report['checkpoint_sha256'], position=report['position'],
            selected_position_units='optimizer updates', curve_axis='step', last_step=status['step'], last_epoch=status.get('epoch'),
            training_hours=compute['training_hours'], gpu_hours=compute['gpu_hours'], allocation_segments=compute['allocation_segments'],
            time_definition=compute['definition'], compute_complete=True, evaluation_seconds=report['evaluation_seconds'],
            evaluation_source=binding, gate_passed=True, parent_best_reused=bool(complete and complete['parent_best_reused']),
            native_continuation_not_needed=model == 'bbdm', native_child_optimizer_updates_claimed=model != 'bbdm',
            native_child_optimizer_updates=0 if model == 'bbdm' else status['step'] - provenance['parent_position'],
            stop_reason='Parent independently completed100k native updates plus fresh15 full-validation checks; native child correctly skipped' if model == 'bbdm' else
                'Original80k native reference completed, followed by fresh8 full-validation checks in the migrated child',
            status_as_of=snapshot['captured_utc'], live_status=status,
            sources=runs[rid].get('sources', []) + shared_sources + [source(p, 'Original native final ' + n) for n, p in files.items()])
    result['policy'] = dict(schema='original-hemit-final-qualification-v1', qualified_models=len(result['run_updates']),
        new_ranked_evaluations=sum(r['new_evaluation'] for r in result['evaluations']),
        original_six_published_payloads_untouched=True, original_source_sha256=BASE_SOURCE,
        BBDM_parent_reference_only_no_op_is_not_failed_training=True,
        full_split_counts=dict(val=630, test=945), no_checkpoint_or_ML_loading=True,
        numerical_protocol=PROTOCOL, clinical_score_evaluation=False)
    return result
