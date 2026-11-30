"""Qualify expanded HEMIT finals from immutable text evidence only.

No model, checkpoint, Torch or training package is imported.  Frozen, reviewed
metadata-only gate checks are extracted by AST; full logs establish adequacy,
and only complete selected-checkpoint reports supply public numerical scores.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import re

from hemit_dataset_results import (
    CHANNELS, COUNTS, HEX, MARKER, MODELS, PROTOCOL, finite, jsonl,
    merge_allocations, numerical_metrics, read, require, sha,
)

ROOT = 'artifacts/hemit_expansion_20261127'
BASE_SOURCE = '5d949a2b5b2b33461c5d7bebdce69c37527e7da0a481ecb2dd5d1da7051331fc'
MUNIT_REPAIR_SOURCE = 'e7b4dd7edb8d7bc34b0f5810a49dc61e21934152a1addf2d270065d178b00a2d'
PROFILES = {
    MUNIT_REPAIR_SOURCE:
        ('source_snapshot_munit_numerical_fix/code', 'source_manifest_munit_numerical_fix.json',
         'review/independent_source_review_munit_fp64.json', 'catalog'),
    '818c76bb8f8edc26bd4eb13e70075b3c5412d44626ed7474d044d01fac9beb2f':
        ('source_snapshot_uframe_v2/code', 'uframe_preparation/source_freeze_v2.json',
         'uframe_preparation/independent_model_campaign_review_v2.json', 'uframe'),
    '4c8eaa9203309c284410f8b8535cdcf9c324203c5a6eb14f6d0bf87034a02c4d':
        ('source_snapshot/code', 'source_manifest_v1.json', 'review/independent_source_review.json', 'v1'),
    'f88be5f1c9b90493313f08bc7606c3b9cda65383710468bd0e0df67d3081c14e':
        ('source_snapshot_v2/code', 'source_manifest_v2.json', 'review/independent_source_review_v2.json', 'v2'),
    'd6a41bd8c37ed5cf49905f9f888b052851991170fee3c36ff3639b0971d09653':
        ('source_snapshot_catalog/code', 'source_manifest_catalog.json', 'review/independent_source_review_catalog.json', 'catalog'),
    '23740b16cbef1096daac77e156f3c68d10c27ffe022cfbb2ff84744c0732cb29':
        ('source_snapshot_cycle_fix/code', 'source_manifest_cycle_fix.json', 'review/independent_source_review_cycle_fix.json', 'v2'),
    '85a60ae8564b4c94179866d5203a52fbb68f4461d1842451176d0e17d0c38c31':
        ('registain_integration/snapshot_registain/code', 'registain_integration/source_freeze.json',
         'review/independent_source_review_registain.json', 'registain'),
}

REGISTAIN_COUNTS = dict(G=534606, D=118202, R=118202)
REGISTAIN_CAPACITY = dict(G=11909911, D=4095745, R=158242)


def registain_shapes():
    """Audited native topology expressed as metadata, without model imports."""
    result = {b: {} for b in REGISTAIN_CAPACITY}
    def conv(branch, name, cin, cout, kernel=3, bias=True):
        result[branch][name + '.weight'] = [cout, cin, kernel, kernel]
        if bias: result[branch][name + '.bias'] = [cout]
    def stack(prefix, cin, cout):
        for i in range(3):
            name = 'keras_layers.' + prefix + '_' + str(i)
            conv('G', name, cin, cout, bias=False)
            result['G'][name + '_bn.weight'] = [cout]
            result['G'][name + '_bn.bias'] = [cout]
            cin = cout
    cin = 3
    for i, cout in enumerate((32, 64, 128, 256, 512)):
        stack('model_G_down' + str(i) + ('_conv' if i else ''), cin, cout); cin = cout
    for i, cout in enumerate((256, 128, 64, 32)):
        prefix = 'model_G_up' + str(i)
        conv('G', 'keras_layers.' + prefix + '_att_theta_x', cout, cout // 2, 1)
        conv('G', 'keras_layers.' + prefix + '_att_phi_g', cin, cout // 2, 1)
        conv('G', 'keras_layers.' + prefix + '_att_psi_f', cout // 2, 1, 1)
        stack(prefix + '_conv_after_concat', cin + cout, cout); cin = cout
    conv('G', 'keras_layers.model_G_output', 32, 3, 1)
    conv('D', 'keras_layers.model_D_down0_0', 3, 32); cin = 32
    for i, cout in enumerate((64, 128, 256, 512), 1):
        conv('D', 'keras_layers.model_D_down' + str(i) + '_encode_stride_conv', cin, cout, 2)
        conv('D', 'keras_layers.model_D_down' + str(i) + '_conv_0', cout, cout); cin = cout
    result['D'].update({'keras_layers.dense_layer_1.weight': [512, 512], 'keras_layers.dense_layer_1.bias': [512],
                        'keras_layers.dense_layer_2.weight': [1, 512], 'keras_layers.dense_layer_2.bias': [1]})
    channels = []; cin = 6
    for cout in (8, 16, 16, 32, 32): channels.extend(((cin, cout), (cout, cout))); cin = cout
    channels.append((32, 32)); cin = 32
    for skip, cout in zip((32, 16, 16, 8, 6), (32, 32, 32, 32, 16)):
        channels.extend(((cin + skip, cout), (cout, cout))); cin = cout
    channels.extend(((16, 16), (16, 16)))
    for i, (cin, cout) in enumerate(channels): conv('R', 'conv_layers.' + str(i), cin, cout)
    conv('R', 'flow', 16, 2)
    require({b: sum(math.prod(s) for s in rows.values()) for b, rows in result.items()} == REGISTAIN_CAPACITY,
            'Audited native RegiStain topology count changed')
    return result


def verify_registain_gate(gate, task, cfg, source_sha, controller_sha):
    expected = dict(passed=True, source_sha256=source_sha, controller_sha256=controller_sha,
        scientific_config_sha256=recipe_digest(cfg), world_size=4, validation_tiles_recomputed=9,
        production_quality_result=False, full_width=True, actual_model_tensor_update=True,
        actual_learned_optimizer_resume=True, capacity=REGISTAIN_CAPACITY, actual_adam_counters=dict(G=2, D=2, R=2),
        rank_rng_states=4, rank_G_buffer_states=4, technical_only=True, production_initialization_authorized=False,
        resume=True, positive_learning_rate=True, exact_optimizer_and_rng_restore=True,
        positive_learning_rates=dict(G=1e-4, D=1e-5, R=1e-4))
    require(task['source_sha256'] == source_sha and gate.get('recipe') == cfg
            and all(gate.get(k) == v for k, v in expected.items()), 'RegiStain native gate/source/recipe proof differs')
    require(all(HEX.fullmatch(gate.get(k, '')) for k in
                ('checkpoint_sha256', 'first_leg_receipt_sha256', 'second_leg_receipt_sha256')), 'RegiStain gate lacks checkpoint/leg SHA256')
    for branch, params in registain_shapes().items():
        evidence = gate['native_learned_evidence'][branch]
        before, after = gate['parameter_proof_before'][branch], gate['parameter_proof_after'][branch]
        moments = gate['optimizer_proof'][branch]
        require(evidence['parameters'] == REGISTAIN_CAPACITY[branch] and evidence['actual_optimizer_steps'] == 2
                and evidence['learning_rate'] == expected['positive_learning_rates'][branch]
                and len(evidence['states']) == len(params) and set(before) == set(after) == set(moments) == set(params),
                'RegiStain full native branch ownership/capacity differs')
        for (name, shape), row in zip(params.items(), evidence['states']):
            require(row['name'] == name and row['shape'] == shape and row['step'] == 2 and row['finite'] is True
                    and row['moment_shapes'] == [shape, shape], 'RegiStain native named Adam shape/counter differs')
            require(before[name]['shape'] == after[name]['shape'] == shape
                    and HEX.fullmatch(before[name]['sha256']) and HEX.fullmatch(after[name]['sha256'])
                    and type(moments[name]['step']) is int and moments[name]['step'] == 2
                    and all(HEX.fullmatch(moments[name][k]) for k in ('exp_avg_sha256', 'exp_avg_sq_sha256')),
                    'RegiStain learned tensor/moment SHA256 proof differs')
        changed = [name for name in params if before[name]['sha256'] != after[name]['sha256']]
        require(changed and changed == gate['actual_changed_named_parameters'][branch], 'RegiStain branch did not actually update')


def _registain_prefix(round_number):
    return sum(max(int(6000 * .9 ** i), 500) for i in range(min(round_number, 24))) + max(round_number - 24, 0) * 500


def _registain_position(round_number, cycle):
    prefix = _registain_prefix(round_number); d = prefix + cycle
    g = sum(max(0, min(d - 4000 * k, 4000)) * (12 - k) for k in range(9)) + max(d - 36000, 0) * 3
    return dict(round=round_number, phase='GD', cycle=cycle, generator_substep=0, g_steps=g, d_steps=d, r_steps=prefix)


def _registain_next(previous):
    if previous is None: return _registain_position(0, 100)
    r = previous['round']; prefix = _registain_prefix(r)
    next_d = (previous['d_steps'] // 100 + 1) * 100
    return (_registain_position(r, next_d - prefix) if next_d < prefix + max(int(6000 * .9 ** r), 500)
            else _registain_position(r + 1, 0))


def replay_registain(cfg, history):
    require(cfg['model'] == dict(name='registain', in_channels=3, out_channels=3)
            and cfg['train']['max_steps'] == 771010 and cfg['train']['native_rounds'] == 150
            and cfg['train']['batch_size'] == 1 and cfg['train']['amp'] == 'fp32'
            and cfg['train']['schedule'] == 'constant' and cfg['train']['learning_rates'] == dict(G=1e-4, D=1e-5, R=1e-4)
            and cfg['train'].get('gradient_clip') is None and cfg['train'].get('grad_clip') is None
            and not cfg.get('initialization') and not cfg.get('ema', {}).get('enabled')
            and cfg['data'].get('unpaired') is False
            and cfg['registain_protocol']['source_normalization'] == 'full_field_scalar_zscore_eps1e-5_raw_uint8'
            and cfg['registain_protocol']['white_target_filter'] is False
            and cfg['registain_protocol']['native_update_counts'] == REGISTAIN_COUNTS
            and cfg['registain_protocol']['fresh_round_start'] == 0,
            'RegiStain full fresh native reference/task/normalization changed')
    require(cfg['loss'] == dict(name='native_registain', berhu_delta_std_ratio=.2, tv_weight=.02, gan_weight=50.,
                                ncc_window=20, ncc_epsilon=.001, flow_grad_l2_weight=1.)
            and cfg['validation']['early_stopping'] == dict(enabled=True, patience=8, min_delta=.0001, warmup_checks=0),
            'RegiStain original objectives/fresh patience changed')
    previous = None; fresh = bad = 0; stop_best = raw_best = math.inf; selected = 0; last_step = 0
    for row in history:
        require(bad < 8, 'RegiStain history continues after its declared terminal patience')
        position = row['native_schedule']; expected = _registain_next(previous)
        require(position == expected and all(type(v) is int for k, v in position.items() if k != 'phase'),
                'RegiStain full native alternating validation history has a gap/forged phase')
        last_step = sum(position[k + '_steps'] for k in ('g', 'd', 'r'))
        require(type(row['step']) is int and row['step'] == last_step and row['validation'].get('samples') == 630,
                'RegiStain update counters/full validation count changed')
        score = row['validation']['lpips']; require(finite(score), 'Nonfinite RegiStain full-validation LPIPS')
        if score < raw_best: raw_best, selected = score, last_step
        eligible = position['round'] >= 150 and all(position[b.lower() + '_steps'] >= n for b, n in REGISTAIN_COUNTS.items())
        require(row.get('native_reference_complete') is eligible, 'RegiStain native reference flag differs')
        if eligible:
            fresh += 1
            if score < stop_best - .0001: stop_best, bad = score, 0
            else: bad += 1
        require(row['post_native_validation_checks'] == fresh and row['bad_checks'] == bad,
                'RegiStain fresh patience counters do not replay')
        previous = position
    require(previous is not None and previous['round'] >= 150 and bad == 8, 'RegiStain150 native rounds plus fresh8 checks incomplete')
    return dict(adequate=True, minimum=dict(kind='alternating_rounds', horizon=150, patience=8, native_update_counts=REGISTAIN_COUNTS),
        last_full_validation_position=last_step, full_validation_checks=len(history), fresh_bad_checks_after_horizon=bad,
        post_native_validation_checks=fresh, native_schedule=previous, selected_best=raw_best, selected_best_step=selected,
        validation_field_count=630, independently_replayed_native_adequacy=True, test_used_for_selection=False)


def replay_uframe(cfg, history):
    """Native 40+40 epochs, then eight eligible full-VAL failures; no tensors."""
    train, early, native = cfg['train'], cfg['validation']['early_stopping'], cfg['uframe']
    require(cfg['model'] == dict(name='u_frame', in_channels=3, out_channels=3)
            and cfg['data'].get('unpaired') is False
            and cfg['data'].get('sampling') == 'uframe_native_region_weighted'
            and train['batch_size'] == 2 and train['amp'] == 'fp32'
            and train['lr'] == .0002 and train['betas'] == [.5, .999] and train['weight_decay'] == .0001
            and train['epochs'] == 80 and train['max_steps'] == 148640
            and train['reference_steps_per_epoch'] == train['validate_every'] == 1858
            and train['until_plateau'] is True and train['min_lr_ratio'] == .05
            and train['schedule'] == 'native_uframe_40_constant40_decay_then_positive_stage'
            and early == dict(enabled=True, patience=8, min_delta=.0001, warmup_checks=80),
            'U-Frame complete native schedule/Adam/fresh patience changed')
    expected = dict(input_dim=3, gamma=0., lr=.0002, n_epochs=40, n_epochs_decay=40,
                    input_size=256, overlap_size=64, tolerance=512, context_border=128,
                    region_count=3717, iterations_minimum=2000, original_batch_size=2, post_native_lr_ratio=.05)
    require(all(native.get(k) == v for k, v in expected.items())
            and not cfg.get('initialization') and not cfg.get('ema', {}).get('enabled')
            and not any(k.startswith('technical_') for k in train),
            'U-Frame region supervision/full topology or scientific initialization changed')
    stop_best = raw_best = math.inf; selected = bad = checks = 0
    for epoch, row in enumerate(history, 1):
        require(bad < 8, 'U-Frame history continues after terminal patience')
        require(type(row.get('completed_epoch')) is int and row['completed_epoch'] == epoch
                and type(row.get('epoch')) is int and row['epoch'] == epoch
                and type(row.get('step')) is int and row['step'] == epoch * 1858
                and row['validation'].get('samples') == 630
                and row.get('position_units') == 'completed_native_epochs_1based'
                and row.get('native_schedule_phase') == ('post_native_positive_refinement' if epoch >= 80
                                                        else 'native_40_constant_40_decay'),
                'Every ordered full1858-update/630-field completed U-Frame epoch is required')
        score = row['validation']['lpips']; require(finite(score), 'Nonfinite U-Frame full-validation LPIPS')
        if score < raw_best: raw_best, selected = score, row['step']
        if score < stop_best - .0001: stop_best, bad = score, 0
        elif epoch > 80: bad += 1
        require(row.get('best_lpips') == raw_best and row.get('best_step') == selected
                and row.get('bad_checks') == bad, 'U-Frame native selection/patience history does not replay')
        checks = epoch
    require(checks >= 88 and bad == 8, 'U-Frame80 native epochs plus fresh8 full-validation failures incomplete')
    return dict(adequate=True, minimum=dict(kind='epochs', horizon=80, patience=8, steps_per_native_epoch=1858),
        native_epochs=80, completed_full_epochs=checks, steps_per_native_epoch=1858,
        last_full_validation_position=checks, full_validation_checks=checks,
        fresh_bad_checks_after_horizon=bad, patience=8, selected_best=raw_best, selected_best_step=selected,
        validation_field_count=630, independently_replayed_native_adequacy=True, test_used_for_selection=False)


def recipe_digest(cfg):
    value = copy.deepcopy(cfg)
    value.pop('_config_path', None)
    value['train'].pop('max_seconds', None)
    value.get('paired_protocol', {}).pop('status', None)
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def declared_supersessions(workspace, registry, runs):
    """Bind isolated failed-run repairs without replacing a scored trial."""
    roots = {entry['remote_root']: entry for entry in registry['campaigns']}
    require(len(roots) == len(registry['campaigns']), 'Duplicate HEMIT campaign root')
    skipped = {}
    for entry in registry['campaigns']:
        declared = entry.get('superseded_models', {})
        require(isinstance(declared, dict), 'Superseded models need explicit per-model proof')
        skipped[entry['remote_root']] = set()
        for model, proof in declared.items():
            require(model in {'cyclegan','munit'} and isinstance(proof, dict), 'Unreviewed model supersession')
            old_plan = read(bound(workspace, entry, 'campaign', 'campaign_sha256'))
            replacement = roots.get(proof.get('replacement_remote_root'))
            require(replacement is not None and replacement is not entry, 'Superseded model has no declared active replacement')
            new_plan = read(bound(workspace, replacement, 'campaign', 'campaign_sha256'))
            require(sum(t['model'] == model for t in old_plan['tasks']) == 1
                    and [t['model'] for t in new_plan['tasks']] == [model], 'Replacement changes the reviewed method scope')
            failure = read(bound(workspace, proof['failure_receipt']))
            if model == 'cyclegan':
                require(old_plan['source_sha256'] == 'f88be5f1c9b90493313f08bc7606c3b9cda65383710468bd0e0df67d3081c14e'
                        and new_plan['source_sha256'] == '23740b16cbef1096daac77e156f3c68d10c27ffe022cfbb2ff84744c0732cb29',
                        'CycleGAN source replacement is unreviewed')
                require('1684012_0' in failure['file'] and 'TypeError' in failure['log'] and 'BFloat16' in failure['log']
                        and 'FAILED' in failure.get('accounting', ''),
                        'CycleGAN supersession is not bound to its actual BF16 evidence failure')
            else:
                task = new_plan['tasks'][0]
                require(old_plan['source_sha256'] == 'd6a41bd8c37ed5cf49905f9f888b052851991170fee3c36ff3639b0971d09653'
                        and new_plan['source_sha256'] == MUNIT_REPAIR_SOURCE
                        and new_plan.get('fresh_seed42_no_checkpoint_initialization') is True
                        and task.get('initialization_kind') == 'fresh_seed42'
                        and task.get('resume_from_existing_checkpoint') is False,
                        'MUNIT repair must start fresh from the exact reviewed numerical source')
                checkpoints = {r['label']: r for r in failure.get('checkpoints', [])}
                expected = {'best2000':'7d1cab8bb45a78b0fb5e05b2f68e5b0ac8bab7863c08f0ec83d020b907174b00',
                            'last13000':'98f4e4b04d1103b3aa1fa6cf95e0922f0f25d426d80871fe1237fa3a4b49c728'}
                require(failure.get('passed') is True and failure.get('inspection_job') == '1688546'
                        and set(checkpoints) == set(expected)
                        and all(checkpoints[k]['checkpoint']['sha256'] == digest
                            and checkpoints[k].get('checkpoint_unchanged') is True
                            and checkpoints[k].get('native_meta_mapping_unambiguous') is True
                            and checkpoints[k].get('total_positive_Infinity_second_moment_elements', 0) > 0
                            for k,digest in expected.items()),
                        'MUNIT replacement lacks exact saved-optimizer overflow evidence')
            rid = f'hemit_dataset__{model}_seed42'
            require(not any(e.get('rankable') and e.get('source_sha256') != new_plan['source_sha256']
                            for e in runs.get(rid, {}).get('evaluations', [])), 'A scored old trial cannot be silently superseded')
            skipped[entry['remote_root']].add(model)
    return skipped


def bound(workspace, record, path_key='path', hash_key='sha256'):
    path = (Path(workspace) / record[path_key]).resolve()
    require(path.is_relative_to(Path(workspace).resolve()) and not path.is_symlink()
            and sha(path) == record[hash_key], 'HEMIT final metadata binding changed: ' + str(path))
    return path


def _ast_without_registry(path):
    tree = ast.parse(Path(path).read_text())
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'MODELS' for t in node.targets))]
    return ast.dump(tree, include_attributes=False)


def _extract(path, namespace, names):
    """Execute only named, already hash-verified metadata functions/constants."""
    found = set()
    for node in ast.parse(Path(path).read_text()).body:
        name = node.name if isinstance(node, ast.FunctionDef) else (
            node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
        if name not in names:
            continue
        node = copy.deepcopy(node)
        # These imports name functions/constants supplied explicitly below.
        # Importing the original modules would unnecessarily load Torch.
        for parent in ast.walk(node):
            if hasattr(parent, 'body') and isinstance(parent.body, list):
                parent.body = [child for child in parent.body if not (
                    isinstance(child, ast.ImportFrom) and child.module in {
                        'virtual_staining.hemit_specialist_gate', 'run_hemit_expansion', 'run_hemit_uframe'})]
        require(not any(isinstance(child, (ast.Import, ast.ImportFrom)) for child in ast.walk(node)),
                'Unreviewed import in metadata-only gate checker')
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), namespace)
        found.add(name)
    require(found == set(names), 'Missing pinned metadata verification function/constant')


def load_profile(workspace, entry, plan):
    """Bind all code bytes and compare metric/geometry semantics with source5d."""
    workspace = Path(workspace)
    fingerprint = plan['source_sha256']
    require(fingerprint in PROFILES, 'Unreviewed HEMIT final source fingerprint')
    directory, manifest_name, review_name, kind = PROFILES[fingerprint]
    root = workspace / ROOT
    code = root / directory
    manifest_path = bound(workspace, entry['source_manifest'])
    review_path = bound(workspace, entry['independent_review'])
    require(manifest_path == (root / manifest_name).resolve() and review_path == (root / review_name).resolve(),
            'Source/review profile path changed')
    manifest, review = read(manifest_path), read(review_path)
    require(manifest['source_sha256'] == fingerprint and review.get('passed') is True
            and review['source_sha256'] == fingerprint and review['campaign_sha256'] == entry['campaign_sha256'],
            'Final source/campaign lacks exact independent review')
    for row in manifest['files']:
        path = code / row['path']
        require(path.resolve().is_relative_to(code.resolve()) and not path.is_symlink()
                and path.stat().st_size == row['bytes'] and sha(path) == row['sha256'],
                'Frozen source file changed: ' + row['path'])
    digest = hashlib.sha256()
    for folder in ('src', 'scripts', 'configs/priority_suite', 'hpc'):
        for path in sorted((code / folder).rglob('*')):
            if path.is_file() and path.suffix in {'.py', '.yml', '.slurm', '.sh'} and '__pycache__' not in path.parts:
                digest.update(str(path.relative_to(code)).encode()); digest.update(path.read_bytes())
    require(digest.hexdigest() == fingerprint, 'Native source fingerprint differs')
    baseline = workspace / 'artifacts/new_datasets_20261125/deployment'
    base_manifest = read(baseline / 'source_manifest.json')
    require(base_manifest['source_sha256'] == BASE_SOURCE, 'Original HEMIT metric source changed')
    base_files = {row['path']: row['sha256'] for row in base_manifest['files']}
    equal = ('metrics.py', 'paired_metrics.py', 'train.py', 'runtime.py')
    for filename in equal:
        rel = 'src/virtual_staining/' + filename
        require(sha(code / rel) == base_files[rel], 'Numerical metric/runtime semantics differ from source5d: ' + filename)
    data_rel = 'src/virtual_staining/paired_dataset.py'
    base_data = baseline / 'source_snapshot/code' / data_rel
    require(sha(base_data) == base_files[data_rel]
            and _ast_without_registry(base_data) == _ast_without_registry(code / data_rel),
            'Native256 numeric normalization/crop/identity semantics changed')
    controller = code / ('scripts/run_hemit_uframe.py' if kind == 'uframe' else 'scripts/run_hemit_expansion.py')
    require(review['controller_sha256'] == sha(controller), 'Final controller is not the independently reviewed controller')
    namespace = dict(math=math, re=re, json=json, copy=copy, hashlib=hashlib, Path=Path,
                     sha256=sha, __file__=str(controller))
    _extract(controller, namespace, {'MODEL_NAMES'})
    if kind == 'registain':
        namespace['verify_gate'] = lambda receipt, task, cfg: verify_registain_gate(
            receipt, task, cfg, fingerprint, sha(controller))
    elif kind == 'uframe':
        namespace['recipe_digest'] = recipe_digest
        _extract(code / 'src/virtual_staining/train_uframe.py', namespace, {'NATIVE_EPOCHS', 'native_phase'})
        checker = code / 'scripts/uframe_gate.py'
        namespace['__file__'] = str(checker)
        _extract(checker, namespace, {'CAPACITIES', 'hexsha', 'verify_gate'})
    elif kind == 'catalog':
        _extract(code / 'src/virtual_staining/native_translation.py', namespace,
                 {'MUNIT_GEN', 'MUNIT_DIS', 'RECIPES', 'LR_FLOORS', 'native_lr_factor'})
        namespace['recipe_digest'] = recipe_digest
        checker = code / 'scripts/native_translation_gate.py'
        namespace['__file__'] = str(checker)
        _extract(checker, namespace, {'CAPACITIES', 'verify_gate'})
    else:
        _extract(controller, namespace, {'NATIVE_CAPACITIES', 'uses_discriminator', 'verify_capacity', 'recipe_digest'})
        if kind == 'v2':
            _extract(controller, namespace, {'UNPAIRED_CAPACITIES'})
            _extract(code / 'src/virtual_staining/hemit_specialist_gate.py', namespace,
                     {'NAMES', '_expected_count', 'verify_specialist_saved_gate'})
        _extract(controller, namespace, {'verify_gate'})
    return dict(kind=kind, code=code, source_sha256=fingerprint, controller_sha256=sha(controller),
                verify_gate=namespace['verify_gate'], model_names=namespace['MODEL_NAMES'], source_paths=[manifest_path, review_path],
                metric_equivalence=('Source5d metrics, numeric metric factory, validate and runtime byte-identical; paired loader AST identical except allowed model registry.'
                    + (' RegiStain adds its reviewed whole-field scalar source z-score before the same native crop; target normalization/geometry remain canonical.'
                       if kind == 'registain' else
                       ' U-Frame uses separately reviewed native TRAIN region replacement/crops; full VAL/TEST retain the canonical fixed center256 geometry.'
                       if kind == 'uframe' else '')))


def verify_protocol(cfg, task, ready):
    data, protocol = cfg['data'], cfg['paired_protocol']
    require(ready.get('ready') is True and ready['dataset'] == 'HEMIT'
            and ready['split_counts'] == COUNTS and protocol['split_counts'] == COUNTS,
            'Original full HEMIT split required')
    require(data['task'] == protocol['task'] == 'he_to_mif' and data['dataset'] == 'HEMIT'
            and data['target_space'] == protocol['target_space'] == 'mif'
            and data['target_channels'] == protocol['target_channels'] == list(CHANNELS)
            and protocol['world_size'] == task['per_task_gpus'] == 4
            and data['crop_size'] == 256 and data['geometry'] == 'native_pixels'
            and data.get('target_mpp') is None and not any(data.get(k) is not None for k in
                ('max_train_samples', 'max_val_samples', 'max_test_samples')),
            'HEMIT native geometry/channel/full-cohort contract changed')
    require(protocol['manifest_sha256'] == ready['manifest_sha256']
            and {s: data[s + '_manifest'] for s in COUNTS} == ready['manifest_paths']
            and data['normalization'] == dict(path='normalization.json', sha256=ready['normalization_sha256'])
            and protocol.get('lpips_interpretation') == 'image_feature_distance_on_normalized_mif_channels',
            'HEMIT frozen normalization/manifest/feature-distance interpretation changed')
    require(cfg['validation'].get('selection_metric') == 'lpips'
            and cfg['validation'].get('selection_mode') == 'min'
            and cfg['validation'].get('lpips') is True and cfg['validation'].get('fp32') is True
            and cfg['validation'].get('unpadded') is True
            and cfg['train'].get('until_plateau') is True
            and finite(cfg['train'].get('min_lr_ratio')) and cfg['train']['min_lr_ratio'] > 0,
            'Complete native positive-LR validation selection required')
    require(not cfg['validation'].get('constraints', {}).get('delta_e76_max')
            and protocol.get('test_used_for_selection', False) is False,
            'Held-out TEST or colour constraints cannot select numerical mIF checkpoints')


def replay_adequacy(cfg, history, kind):
    """Independent site replay; never trust only marker/status bad counters."""
    if kind == 'registain': return replay_registain(cfg, history)
    if kind == 'uframe': return replay_uframe(cfg, history)
    tc, protocol = cfg['train'], cfg['paired_protocol']
    native = protocol['native_schedule_continuation']
    minimum = native.get('minimum')
    if kind == 'catalog':
        horizon = cfg['native_translation']['native_horizon']
        minimum = dict(kind='updates', horizon=horizon,
            patience=native['fresh_full_validation_patience'], guard_field='warmup_checks')
    require(isinstance(minimum, dict), 'Native minimum is missing')
    parent = minimum.get('early_stopping_parent', 'validation')
    early = cfg[parent]['early_stopping']
    horizon, patience = minimum['horizon'], minimum['patience']
    require(isinstance(horizon, int) and not isinstance(horizon, bool) and horizon > 0
            and isinstance(patience, int) and not isinstance(patience, bool) and patience > 0
            and patience == early['patience']
            and early.get('enabled') is True and finite(early['min_delta']) and early['min_delta'] >= 0,
            'Invalid original native horizon/patience')
    axis = minimum['kind']; guard = minimum.get('guard_field', 'warmup_steps')
    if axis == 'epochs':
        require(tc['epochs'] == horizon and early.get('warmup_epochs', 0) >= horizon
                and early.get('reset_during_warmup') is True, 'Native annealing epochs are unprotected')
    elif axis == 'updates':
        require(tc['max_steps'] == horizon, 'Native update horizon changed')
        if guard == 'warmup_steps':
            require(early.get(guard, 0) > horizon, 'Native reference updates must precede fresh patience')
        else:
            require(guard in {'warmup_checks', 'warmup_epochs'}
                    and early.get(guard, 0) >= math.ceil(horizon / tc['validate_every']),
                    'Native check-based horizon is unprotected')
            if guard == 'warmup_epochs':
                require(early.get('reset_during_warmup') is True, 'Native check warmup must reset patience')
    else:
        require(axis == 'stages' and minimum['stage_updates'] == tc['stage_steps']
                and horizon == sum(tc['stage_steps']), 'Native two-stage horizons changed')
    best, bad, previous, checks = math.inf, 0, 0, 0
    stage1, stage2, stage2_checks = 0, 0, 0
    for row in history:
        val = row['validation']; position = row.get('epoch') if axis == 'epochs' else row.get('step', row.get('global_step'))
        require(isinstance(position, int) and not isinstance(position, bool) and position > previous,
                'Native full history is unordered, duplicated or truncated')
        if checks == 0:
            require(position == (1 if axis == 'epochs' else tc['validate_every']), 'Native history does not start at its first full validation')
        elif axis == 'epochs':
            require(position == previous + 1, 'Native epoch validation history has a gap')
        else:
            expected = (previous // tc['validate_every'] + 1) * tc['validate_every']
            if previous < horizon < expected:
                expected = horizon
            require(position == expected, 'Native update validation history has a gap')
        require(val.get('samples') == 630 or (val.get('samples') is None and axis != 'epochs'
                and cfg['validation'].get('unpadded') is True), 'Native history contains partial validation')
        score = val['lpips']; require(finite(score), 'Nonfinite full-validation LPIPS')
        previous = position; checks += 1
        if axis == 'stages':
            require(row['stage'] in (1, 2), 'Invalid native stage')
            if row['stage'] == 1:
                require(stage2_checks == 0 and row['stage_step'] > stage1, 'Native stage order changed')
                stage1 = row['stage_step']; continue
            if stage2_checks == 0:
                best, bad = math.inf, 0
            require(row['stage_step'] > stage2, 'Native second-stage position changed')
            stage2 = row['stage_step']; stage2_checks += 1
            eligible = stage2_checks > math.ceil(minimum['stage_updates'][1] / tc['validate_every'])
        elif axis == 'epochs':
            eligible = position > horizon
        elif guard == 'warmup_steps':
            eligible = position >= early[guard]
        else:
            eligible = checks > early[guard]
        if score < best - early['min_delta']:
            best, bad = score, 0
        elif eligible:
            bad += 1
        elif axis == 'epochs' or guard == 'warmup_epochs':
            bad = 0
    adequate = previous >= horizon and bad >= patience
    if axis == 'stages':
        adequate = adequate and stage1 >= minimum['stage_updates'][0] and stage2 >= minimum['stage_updates'][1]
    require(adequate, 'Native horizon and fresh full-validation patience are not complete')
    return dict(adequate=True, minimum=minimum, last_full_validation_position=previous,
                full_validation_checks=checks, fresh_bad_checks_after_horizon=bad,
                validation_field_count=630, independently_replayed_native_adequacy=True,
                test_used_for_selection=False)


def qualify_final(task, cfg, files, gate, profile, ready, captured, source):
    """Validate one complete, staged final; return no history-derived scores."""
    verify_protocol(cfg, task, ready)
    require(task['source_sha256'] == profile['source_sha256']
            and profile['model_names'].get(task['model']) == cfg['model']['name'] and cfg.get('seed') == 42,
            'Native model/source/seed identity changed')
    require(recipe_digest(cfg) == task['scientific_config_sha256'], 'Current scientific configuration changed')
    profile['verify_gate'](gate, task, cfg)
    require(recipe_digest(gate['recipe']) == task['scientific_config_sha256'], 'Technical gate recipe differs from final recipe')
    completion = read(files['native_schedule_completion.json'] if profile['kind'] == 'registain' else files['training_complete.json'])
    report = read(files['final_evaluation.json'])
    status = read(files['status.json']); origin = read(files['training_source.json']); history = jsonl(files['history.jsonl'])
    fingerprint = task['source_sha256']
    require(origin.get('source_sha256') == completion.get('source_sha256') == report.get('source_sha256') == fingerprint
            and origin.get('scientific_config_sha256') == completion.get('scientific_config_sha256') == task['scientific_config_sha256']
            and origin.get('controller_sha256') == profile['controller_sha256']
            and origin.get('world_size') == 4 and origin.get('model') == task['model'] and origin.get('dataset') == 'HEMIT',
            'Final training/controller/scientific lineage changed')
    require((completion.get('passed') is True if profile['kind'] == 'registain' else completion.get('complete') is True)
            and completion.get('test_used_for_selection') is False and status.get('complete') is True
            and (status.get('native_reference_complete') is True if profile['kind'] == 'registain' else status.get('early_stop') is True)
            and status.get('budget_pause') is False,
            'Budget-stopped or insufficiently trained run cannot be final')
    require(completion.get('final_report_sha256') == sha(files['final_evaluation.json'])
            and completion.get('history_sha256') == sha(files['history.jsonl'])
            and HEX.fullmatch(report.get('checkpoint_sha256', ''))
            and completion.get('selected_checkpoint_sha256') == report['checkpoint_sha256']
            and report.get('checkpoint') == str(Path(task['run_dir']) / 'best.pt'),
            'Selected final checkpoint/report/full-history binding changed')
    adequacy = replay_adequacy(cfg, history, profile['kind'])
    marker = completion.get('adequacy', {})
    if profile['kind'] == 'registain':
        require(completion.get('adequate') is True and completion.get('native_schedule') == adequacy['native_schedule']
                and completion.get('global_step') == adequacy['last_full_validation_position']
                and completion.get('native_rounds') == adequacy['native_schedule']['round']
                and completion.get('post_native_validation_checks') == adequacy['post_native_validation_checks']
                and completion.get('bad_checks') == 8 and completion.get('patience') == 8
                and completion.get('selected_best') == adequacy['selected_best']
                and completion.get('selected_best_step') == report['position'].get('global_step') == adequacy['selected_best_step']
                and completion.get('final_status_sha256') == sha(files['status.json'])
                and completion.get('training_source_sha256') == sha(files['training_source.json']),
                'RegiStain completion/selection/full-state metadata disagrees with independent replay')
        for key, expected in dict(step=adequacy['last_full_validation_position'], native_schedule=adequacy['native_schedule'],
                post_native_validation_checks=adequacy['post_native_validation_checks'], bad_rounds=8,
                best_metric=adequacy['selected_best'], best_step=adequacy['selected_best_step'], world_size=4).items():
            require(status.get(key) == expected, 'RegiStain terminal status differs: ' + key)
    elif profile['kind'] == 'uframe':
        for key in ('adequate', 'native_epochs', 'completed_full_epochs', 'steps_per_native_epoch',
                    'full_validation_checks', 'fresh_bad_checks_after_horizon', 'patience',
                    'selected_best', 'selected_best_step', 'test_used_for_selection'):
            require(marker.get(key) == adequacy[key], 'U-Frame native completion replay differs: ' + key)
        epoch = adequacy['completed_full_epochs']; selected_epoch = adequacy['selected_best_step'] // 1858
        for key, expected in dict(step=epoch * 1858, global_step=epoch * 1858, completed_epochs=epoch,
                sampler_epoch=epoch, batch_offset=0, native_schedule_phase='post_native_positive_refinement',
                native_epochs=80, best_metric=adequacy['selected_best'], best_step=adequacy['selected_best_step'],
                best_epoch=selected_epoch, bad_rounds=8, validation_checks=epoch, world_size=4).items():
            require(status.get(key) == expected, 'U-Frame terminal native state differs: ' + key)
        require(report['position'].get('global_step') == adequacy['selected_best_step']
                and report['position'].get('epoch') == selected_epoch,
                'U-Frame selected checkpoint is not the raw full-validation minimum at its completed epoch')
    else:
        require(marker.get('adequate') is True and marker.get('last_full_validation_position') == adequacy['last_full_validation_position']
            and marker.get('full_validation_checks') == adequacy['full_validation_checks']
            and marker.get('fresh_bad_checks_after_horizon') == adequacy['fresh_bad_checks_after_horizon']
            and marker.get('original_patience') == adequacy['minimum']['patience']
            and marker.get('test_used_for_selection') is False,
            'Completion marker disagrees with independently replayed native history')
    if profile['kind'] == 'catalog':
        require(marker.get('native_horizon') == adequacy['minimum']['horizon'], 'Catalogue native horizon marker changed')
    elif profile['kind'] not in {'registain', 'uframe'}:
        require(marker.get('minimum') == adequacy['minimum'] and marker.get('validation_field_count') == 630,
                'Native reference/validation scope marker changed')
    require(report.get('protocol') == cfg['paired_protocol'] and report.get('clinical_score_evaluation') is False
            and report.get('metric_protocol') == cfg['paired_protocol']['metric_protocol']
            and report.get('partial', False) is False
            and report.get('full_split_counts') == dict(val=630, test=945)
            and set(report.get('full_splits', {})) == {'val', 'test'}, 'Final numerical HEMIT report protocol changed')
    binding = source(files['final_evaluation.json'], 'Complete selected-checkpoint numerical HEMIT VAL630/TEST945 report')
    rid = f'hemit_dataset__{task["model"]}_seed42'
    evaluations = []
    for split, record in report['full_splits'].items():
        require(record.get('partial', False) is False and record.get('n') == COUNTS[split] and record.get('manifest_sha256') == ready['manifest_sha256'][split]
                and set(record.get('per_dataset', {})) == {'HEMIT'}
                and record['per_dataset']['HEMIT'].get('n') == COUNTS[split]
                and 'dab' not in record['per_dataset']['HEMIT']
                and 'delta_e76' not in record['per_dataset']['HEMIT']['metrics'],
                'Final report is partial or applies RGB clinical metrics to mIF')
        for channel in CHANNELS:
            row = record['per_dataset']['HEMIT']['fluorescence_channels'][channel]
            n = row['pcc_defined_tiles']; pcc = row['pcc_mean_defined_tiles']
            require(isinstance(n, int) and not isinstance(n, bool)
                    and ((n == 0 and pcc is None) or (n > 0 and finite(pcc) and -1 <= pcc <= 1)),
                    'Undefined channel PCC must retain explicit missing value and coverage')
            raw = record['per_dataset']['HEMIT']['metrics']
            fraction = raw['pcc_valid_fraction_' + channel]; total_mean = raw['pcc_sum_per_tile_' + channel]
            require(finite(fraction) and finite(total_mean) and 0 <= fraction <= 1
                    and math.isclose(fraction * COUNTS[split], n, abs_tol=1e-8)
                    and (math.isclose(total_mean, 0., abs_tol=1e-12) if n == 0 else
                         math.isclose(total_mean / fraction, pcc, abs_tol=1e-8, rel_tol=1e-8)),
                    'Conditional channel PCC disagrees with total-denominator sum/defined coverage')
        values, coverage, channels = numerical_metrics(record)
        require(all(finite(v) for v in values.values()), 'Nonfinite public numerical metric')
        eid = hashlib.sha256(f'{rid}|{split}|{PROTOCOL}'.encode()).hexdigest()[:12]
        evaluations.append(dict(id=eid, dataset='hemit_dataset', marker=MARKER, split=split, n=COUNTS[split],
            protocol=PROTOCOL, comparison_protocol=PROTOCOL, metrics=values, coverage=coverage,
            fluorescence_channels=channels, rankable=True, partial=False, target_space='mif',
            target_channels=list(CHANNELS), crop_size=256, checkpoint_sha256=report['checkpoint_sha256'],
            manifest_sha256=record['manifest_sha256'], source_sha256=fingerprint, metric_protocol=report['metric_protocol'],
            evidence=dict(file=binding['file'], sha256=binding['sha256']), as_of=captured,
            evaluation_scope='in_domain_frozen_author_field_split', clinical_score_evaluation=False))
    axis = 'epoch' if adequacy['minimum']['kind'] == 'epochs' else 'step'
    terminal_position = status.get('completed_epochs') if profile['kind'] == 'uframe' else (status.get('epoch') if axis == 'epoch' else status.get('step'))
    require(terminal_position >= adequacy['last_full_validation_position'],
            'Terminal status predates its full-validation history')
    updates = dict(state='Evaluated', scheduler_status='Complete', training_complete=True, evaluation_complete=True,
        checkpoint_sha256=report['checkpoint_sha256'], position=report['position'], gate_passed=True,
        native_adequacy_verified=True, native_adequacy=adequacy, native_minimum=adequacy['minimum'],
        compute_complete='allocation_time.jsonl' in files,
        selected_position_units=('native outer training iterations' if profile['kind'] == 'catalog' else
            'completed native epochs (one-based)' if profile['kind'] == 'uframe' else
            'checkpoint epoch is zero-based; history uses completed one-based epochs' if axis == 'epoch' else 'optimizer updates'),
        curve_axis='iteration' if profile['kind'] == 'catalog' else axis,
        selected_completed_epoch=(report['position'].get('epoch') if profile['kind'] == 'uframe' else
                                  report['position'].get('epoch', -1) + 1) if axis == 'epoch' else None,
        stop_reason='Full native reference horizon, followed by fresh full-validation patience; all native branches retained',
        evaluation_seconds=report['evaluation_seconds'], evaluation_source=binding,
        status_as_of=captured, last_step=status.get('step'),
        last_epoch=status.get('completed_epochs') if profile['kind'] == 'uframe' else status.get('epoch'))
    if 'allocation_time.jsonl' in files:
        compute = merge_allocations([files['allocation_time.jsonl']])
        updates.update(training_hours=compute['training_hours'], gpu_hours=compute['gpu_hours'],
                       allocation_segments=compute['allocation_segments'], time_definition=compute['definition'])
    return dict(run_id=rid, evaluations=evaluations, run_update=updates, adequacy=adequacy)


def integrate_final(workspace, runs, source, *, evidence=None):
    """Return additive run updates/evaluations; caller owns export and rendering.

    Existing evaluation payloads are returned verbatim on repeat refresh. Any
    changed scientific payload for an existing ID raises instead of replacing
    a published result. The original eight models remain their importer's scope.
    """
    workspace = Path(workspace); root = workspace / ROOT
    if evidence is None:
        pointer = root / 'site_evidence/latest.json'
        if not pointer.exists():
            return dict(run_updates={}, evaluations=[], pending=[], sources=[], policy=dict(qualified_models=0))
        evidence = read(bound(workspace, read(pointer), 'manifest'))
    snapshot_path = bound(workspace, evidence, 'progress_snapshot', 'progress_sha256')
    snapshot = read(snapshot_path); captured = snapshot['captured_utc']
    staged, staged_records = {}, {}
    for row in evidence['files']:
        key = (row['campaign'], row['model'], row['name'])
        require(key not in staged, 'Duplicate final metadata staging key')
        staged[key] = bound(workspace, row, 'local_path')
        staged_records[key] = row
    registry = read(root / 'campaign_registry.json')
    superseded = declared_supersessions(workspace, registry, runs)
    ready_path = workspace / 'artifacts/new_datasets_20261125/hemit/final_receipts/readiness.json'
    ready = read(ready_path)
    require(sha(ready_path) == 'c595304eaa56c01e1d1861d954a27f4186f94468b33d8f26ff1293d794101a8d',
            'Original HEMIT readiness receipt changed')
    records = {}
    for campaign in snapshot['campaigns']:
        for task in campaign.get('tasks', []):
            records[(Path(campaign['root']).name, task['model'])] = task
    result = dict(run_updates={}, evaluations=[], pending=[], sources=[], policy={})
    result['sources'].extend([source(snapshot_path, 'Hash-bound fresh HEMIT completion and native GPU-gate capture'),
                              source(ready_path, 'Original frozen HEMIT3717/630/945 normalization and author-field protocol')])
    seen = set()
    for entry in registry['campaigns']:
        plan_path = bound(workspace, entry, 'campaign', 'campaign_sha256'); plan = read(plan_path)
        profile = load_profile(workspace, entry, plan)
        profile_bindings = [source(plan_path, 'Frozen expanded HEMIT scientific campaign')]
        profile_bindings.extend(source(path, 'Independent native source/metric/geometry verification') for path in profile['source_paths'])
        result['sources'].extend(profile_bindings)
        campaign = Path(entry['remote_root']).name
        for task in plan['tasks']:
            model = task['model']
            if model in superseded[entry['remote_root']]:
                continue
            require(model not in seen and model not in MODELS, 'Duplicated original or expansion HEMIT model')
            seen.add(model); rid = f'hemit_dataset__{model}_seed42'
            files = {name: path for (c, m, name), path in staged.items() if (c, m) == (campaign, model)}
            marker_name = 'native_schedule_completion.json' if profile['kind'] == 'registain' else 'training_complete.json'
            required = {marker_name, 'final_evaluation.json', 'status.json', 'history.jsonl', 'training_source.json', 'config.yml'}
            if not required <= set(files):
                result['pending'].append(dict(run_id=rid, model=model, reason='Final native completion/evaluation evidence not captured', missing=sorted(required - set(files))))
                continue
            for name in required:
                require(staged_records[(campaign, model, name)].get('remote_path') == str(Path(task['run_dir']) / name),
                        'Final metadata is not from the exact production run')
            import yaml
            cfg = yaml.safe_load(files['config.yml'].read_text())
            prepared = plan_path.parent / 'configs' / Path(task['config']).name
            require(sha(prepared) == task['config_sha256'] and recipe_digest(yaml.safe_load(prepared.read_text())) == task['scientific_config_sha256'],
                    'Prepared native final recipe changed')
            gate_path = files.get('smoke_receipt.json') or files.get('gate/smoke_receipt.json')
            if gate_path:
                gate_name = 'smoke_receipt.json' if 'smoke_receipt.json' in files else 'gate/smoke_receipt.json'
                require(staged_records[(campaign, model, gate_name)].get('remote_path') == str(Path(task['smoke_run']) / 'smoke_receipt.json'),
                        'Staged GPU gate belongs to another technical run')
                gate = read(gate_path); gate_binding = source(gate_path, 'Actual four-H200 native learned update/resume and independent9-field gate')
            else:
                record = records.get((campaign, model), {}).get('gate_files', {}).get('smoke_receipt.json')
                require(record and HEX.fullmatch(record.get('sha256', '')) and isinstance(record.get('data'), dict)
                        and record.get('path') == str(Path(task['smoke_run']) / 'smoke_receipt.json'),
                        'Actual native GPU gate receipt is not captured from this task')
                gate = record['data']; gate_binding = source(snapshot_path, 'Read-only actual native gate receipt capture; remote SHA ' + record['sha256'])
            qualified = qualify_final(task, cfg, files, gate, profile, ready, captured, source)
            require(rid in runs, 'Execution overlay must register the submitted HEMIT model before final scoring')
            old = {e['id']: e for e in runs[rid].get('evaluations', [])}
            for evaluation in qualified['evaluations']:
                previous = old.get(evaluation['id'])
                if previous:
                    comparable = {k: v for k, v in evaluation.items() if k not in {'as_of', 'evidence'}}
                    require(comparable == {k: v for k, v in previous.items() if k not in {'as_of', 'evidence'}}
                            and previous['evidence']['sha256'] == evaluation['evidence']['sha256'],
                            'Previously published HEMIT evaluation changed')
                    evaluation = copy.deepcopy(previous)
                result['evaluations'].append(dict(run_id=rid, evaluation=evaluation, new_evaluation=previous is None))
            qualified['run_update']['sources'] = runs[rid].get('sources', []) + [gate_binding] + [
                source(path, 'Native HEMIT final ' + name) for name, path in files.items() if name in required] + profile_bindings
            result['run_updates'][rid] = qualified['run_update']
    result['policy'] = dict(schema='hemit-expanded-final-policy-v1', captured_utc=captured,
        qualified_models=len(result['run_updates']), new_ranked_evaluations=sum(row['new_evaluation'] for row in result['evaluations']),
        only_selected_final_reports_supply_metrics=True, logs_supply_only_adequacy_and_curves=True,
        numerical_protocol=PROTOCOL, original_eight_authority_unchanged=True,
        full_split_counts=dict(val=630, test=945), actual_four_GPU_native_gate_required=True,
        source_metric_geometry_equivalence_required=True, clinical_score_evaluation=False)
    return result
