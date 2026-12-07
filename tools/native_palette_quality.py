"""Append source-verified legacy ORION Palette VAL quality examples only.

No score objects, training curves, original gallery fields, or global dataset
gallery identities are rewritten. The public fixture is independent of private
weights and float32 arrays; this adapter imports no model code.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Any, TypedDict

ROOT = Path('artifacts/evaluation_only_audit_20261207/orion_diffusion')
FIXTURE = Path(__file__).parent / 'immutable_publication_inputs/native_palette_quality_20261207.json'
FIXTURE_SHA256 = 'a928e5b1dda8cf42a299d3496cd24e8ae68669dd09ef2633d74db85e304d637d'
PACKET_SHA256 = '8229d4b76acd1668f8188aca829d606b0b357127e6d357ae7e60005a85184bfa'
PEER_SHA256 = '1eafa81cb058c982fd55e28e2199706d9cc39fc983a67ecc54bc1fe13ed61abb'
PAIR_SHA256 = 'fe52512aa708d9489f98058481a306ba8736126a8498b774febe625139e17f5c'
PREFIX = Path('assets/native_palette_quality')
EXPECTED = {
    'palette_all17_job1375955': dict(checkpoint='a77204126c354cc89105a519c3b3a49e0df9aa797bd9bb71eba7018d0e4879dc',
        source='d7f53a6eedaf1ec71e78167d6c85243a3737c40c61b39a6fda7cd051e336a89b', crop=256, n=8, branch='ema', sampler='ddim', nfe=50, step=40000),
    'palette_reference_job1376952': dict(checkpoint='276b5912f396aafbbd0112e13de6feae9589f66976fe06d43adc4b148668c53b',
        source='c418d20ac10a642671d5e42f17a7a0d20364a5cb98878d2e26d0ec0d7b533dcb', crop=224, n=4, branch='online', sampler='ddpm', nfe=2000, step=30000),
}


class AssetRecord(TypedDict):
    sha256: str
    bytes: int


class Integration(TypedDict):
    run_updates: dict[str, dict[str, Any]]
    public_audit: dict[str, Any]
    evaluations: list[Any]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_fixture(workspace=None):
    require(FIXTURE.is_file() and not FIXTURE.is_symlink() and sha(FIXTURE) == FIXTURE_SHA256,
            'Exact reviewed native Palette quality fixture required')
    value = json.loads(FIXTURE.read_text())
    require(value['schema'] == 'reviewed_native_ORION_Palette_quality_publication_v1'
            and value['quality_packet_sha256'] == PACKET_SHA256
            and value['independent_review_sha256'] == PEER_SHA256
            and value['actual_pair_verification_sha256'] == PAIR_SHA256,
            'Only the reviewed two legacy ORION quality diagnostics are authorized')
    rows = value['quality_packet']['runs']
    require({row['run_id'] for row in rows} == set(EXPECTED) and len(rows) == 2,
            'No additional model or dataset may inherit this quality finding')
    for row in rows:
        expected = EXPECTED[row['run_id']]
        require(row['dataset'] == 'ORION' and row['method'] == 'Palette'
                and row['split'] == 'val' and row['pilot_only'] is True
                and row['benchmark_score_import'] is False
                and row['existing_learning_curves_and_scores_changed'] is False
                and row['status'] == 'quality_failed', 'VAL quality evidence cannot become benchmark scores')
        require(row['checkpoint_sha256'] == expected['checkpoint'] and row['model_source_sha256'] == expected['source']
                and row['selected_branch'] == expected['branch'] and row['selected_step'] == expected['step']
                and row['native_crop'] == expected['crop'] and row['pilot_n'] == expected['n']
                and row['actual_NFE_per_batch'] == expected['nfe']
                and row['native_sampling']['sampler'] == expected['sampler']
                and row['native_sampling']['sampling_steps'] == expected['nfe']
                and row['native_sampling']['sampling_seed'] == 1042, 'Native selected recipe changed')
        require(len(row['examples']) == expected['n']
                and [item['dataset_index'] for item in row['examples']] == [4*i for i in range(expected['n'])]
                and all(item['split'] == 'val' and item['native_crop'] == expected['crop'] for item in row['examples']),
                'Actual prespecified native rank0 validation field identities changed')
    for name, row in value['assets'].items():
        path = Path(name)
        require(not path.is_absolute() and '..' not in path.parts
                and re.fullmatch(r'[a-z0-9_/-]+\.(?:png|json)', name)
                and re.fullmatch(r'[a-f0-9]{64}', row['sha256']) and row['bytes'] > 0,
                'Unsafe or unverified public quality asset')
    require(len(value['assets']) == 39, 'Expected36 native crop PNGs,2 original contact sheets,1 public packet')
    require(not re.search(r'/home/|/sofia/|143\.129|registered\.ome|\.jpeg', json.dumps(value), re.I),
            'Private source locations or field names must not enter this fixture')
    if workspace is not None:
        base = Path(workspace) / ROOT
        proofs = {
            'public_quality/quality_packet.json': PACKET_SHA256,
            'independent_palette_public_quality_review.private.json': PEER_SHA256,
            'public_quality_actual_pair_verification.private.json': PAIR_SHA256,
            'public_palette_quality_export_receipt.private.json': value['pixel_export_receipt_sha256'],
        }
        for name, expected in proofs.items():
            path = base / name
            if path.exists():
                require(path.is_file() and not path.is_symlink() and sha(path) == expected,
                        'Private quality evidence differs from the sealed public fixture: ' + name)
        packet = base / 'public_quality/quality_packet.json'
        if packet.exists():
            require(json.loads(packet.read_text()) == value['quality_packet'], 'Native public packet content changed')
    return value


def install_assets(site, workspace, value):
    dist = Path(site) / 'dist'
    for relative, row in value['assets'].items():
        target = dist / PREFIX / relative
        if target.exists():
            require(target.is_file() and not target.is_symlink() and target.stat().st_size == row['bytes']
                    and sha(target) == row['sha256'], 'Existing native quality asset changed')
        else:
            source = Path(workspace) / ROOT / 'public_quality' / relative
            require(source.is_file() and not source.is_symlink() and source.stat().st_size == row['bytes']
                    and sha(source) == row['sha256'], 'Exact CPU-exported native quality asset required')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


def gallery_entries(row):
    entries = []
    for example in row['examples']:
        index = example['dataset_index']
        entries.append(dict(id=f'native_palette_VAL_quality__{row["run_id"]}__{index:04d}',
            gt=str(PREFIX / example['target']), pred=str(PREFIX / example['prediction']),
            input=str(PREFIX / example['input']), label=f'Native VAL quality pilot · dataset row {index} · {row["native_crop"]}px',
            step=row['selected_step'], split='val', kind='native_validation_quality_pilot', illustrative_only=True,
            checkpoint=f'Original selected {row["selected_branch"].upper()} checkpoint, step {row["selected_step"]:,}',
            checkpoint_sha256=row['checkpoint_sha256'], dataset_index=index, crop_size=row['native_crop'],
            source_sha256=row['model_source_sha256'], selected_branch=row['selected_branch'],
            actual_NFE_per_batch=row['actual_NFE_per_batch'], native_sampling=copy.deepcopy(row['native_sampling']),
            input_display=example['input_display'],
            illustrative_note=f'Prespecified VAL quality pilot ({row["pilot_n"]} fields total), dataset row {index}; '
                f'{row["native_crop"]}px, {row["actual_NFE_per_batch"]}-step {row["native_sampling"]["sampler"].upper()}, '
                f'{row["selected_branch"].upper()} weights. Illustrative quality evidence, not a new benchmark score. '
                'Pixels are preserved from the native saved prediction and its matching chemical reference.'))
    return entries


def integrate(site, workspace, runs) -> Integration:
    value = load_fixture(workspace)
    updates = {}; audit_rows = []
    for row in value['quality_packet']['runs']:
        rid = row['run_id']
        require(rid in runs and runs[rid]['model'] == 'palette' and runs[rid]['datasets'] == ['orion']
                and runs[rid]['marker'] == 'H&E' and runs[rid]['task'] == 'mif', 'Exact existing legacy ORION recipe required')
        current = runs[rid]; original = value['original_galleries'][rid]; additions = gallery_entries(row)
        require(current.get('gallery') in [original, original + additions],
                'An original gallery field changed, or a different diagnostic was mixed in')
        for key, expected in value['protected_fields_sha256'][rid].items():
            require(digest(current[key]) == expected, 'Existing scored objects or scalar histories changed: ' + rid + '/' + key)
        result = copy.deepcopy(current); result['gallery'] = copy.deepcopy(original + additions)
        result['image_count'] = len(result['gallery']); result['quality_warning'] = row['quality_warning']
        result['quality_failure'] = dict(kind='native_validation_quality_pilot', status='quality_failed',
            scope='Two legacy ORION recipes only', split='val', pilot_n=row['pilot_n'],
            native_crop=row['native_crop'], actual_NFE_per_batch=row['actual_NFE_per_batch'],
            selected_branch=row['selected_branch'], selected_step=row['selected_step'],
            checkpoint_sha256=row['checkpoint_sha256'], model_source_sha256=row['model_source_sha256'],
            first_gallery_index=len(original), gallery_examples=len(additions),
            diagnostic_download=str(PREFIX / 'quality_packet.json'),
            contact_sheet=str(PREFIX / row['contact_sheet']),
            full_pass_status='held_after_quality_failure', approximate_full_TEST_hours=row['approx_full_TEST_hours'],
            approximate_full_VAL_plus_TEST_hours=row['approx_full_VAL_plus_TEST_hours'],
            quality_packet_sha256=PACKET_SHA256, actual_pair_review_sha256=PAIR_SHA256,
            independent_review_sha256=PEER_SHA256, benchmark_scores_added=0)
        sources = copy.deepcopy(current.get('sources', [])); binding = dict(
            file='benchmark-site/tools/immutable_publication_inputs/native_palette_quality_20261207.json',
            sha256=FIXTURE_SHA256, label='Native VAL quality examples only; selected-checkpoint fingerprints, not new benchmark scores')
        if binding not in sources:
            sources.append(binding)
        result['sources'] = sources
        allowed = {'gallery', 'image_count', 'quality_warning', 'quality_failure', 'sources'}
        require({k:v for k,v in current.items() if k not in allowed} == {k:v for k,v in result.items() if k not in allowed},
                'Quality import changed an unrelated run field')
        updates[rid] = result
        audit_rows.append(dict(run_id=rid, status='quality_failed', split='val', illustrative_fields=len(additions),
            native_crop=row['native_crop'], selected_branch=row['selected_branch'], actual_NFE_per_batch=row['actual_NFE_per_batch'],
            checkpoint_sha256=row['checkpoint_sha256'], benchmark_scores_added=0, existing_scores_curves_gallery_preserved=True))
    install_assets(site, workspace, value)
    return dict(run_updates=updates, evaluations=[], public_audit=dict(
        schema='native_ORION_Palette_quality_illustrations_v1', captured_utc=value['quality_packet']['captured_utc'],
        run_ids=sorted(EXPECTED), runs=audit_rows, illustrative_VAL_pairs=12, new_benchmark_evaluations=0,
        existing_learning_curves_and_scores_changed=False, public_fixture_sha256=FIXTURE_SHA256,
        native_quality_packet_sha256=PACKET_SHA256, actual_pair_verification_sha256=PAIR_SHA256,
        independent_review_sha256=PEER_SHA256, assets=39, asset_prefix=str(PREFIX),
        diagnostic_download=str(PREFIX / 'quality_packet.json')))
