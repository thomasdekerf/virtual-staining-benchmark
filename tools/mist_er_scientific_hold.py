"""Keep mixed-direction MIST ER measurements visible, outside comparisons.

Historical evaluation objects remain immutable. The hold is a separately
reviewed, source-bound validity layer for one dataset, marker and manifest.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

INPUT = Path(__file__).with_name('immutable_publication_inputs') / 'mist_er_scientific_hold.json'
INPUT_SHA = '173c60ad1d33b15954e97dcd6784f1b4c215633840ff77ffc45801763b591ac1'
CODE = 'mist_er_mixed_direction_v1'
AUDIT_SHA = 'dc38d286aa23649176415347a17cb2226f26a4b1b1ee58fcd6c1848a715f5c52'
MANIFESTS = {
    'train': '3d3941bf30eb2f07dc26cc76e12dc74beb9a13a740d49e43c7fc2534ad330021',
    'val': '195bacb783197b2f028ff880a031f399234982b267e9356d7b9003ffcf75ab92',
    'test': '65e412bfc1f5fd841964ef44d09074ab373f66ac22647d7604f360f1479a6b07',
}


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def load_input():
    require(INPUT.is_file() and not INPUT.is_symlink(), 'Reviewed MIST ER validity evidence is required')
    require(hashlib.sha256(INPUT.read_bytes()).hexdigest() == INPUT_SHA,
            'MIST ER validity evidence differs from its reviewed bytes')
    value = json.loads(INPUT.read_text())
    require(value['schema'] == 'reviewed_mist_er_scientific_hold_v1'
            and value['code'] == CODE and value['proof_sha256'] == AUDIT_SHA
            and value['manifest_sha256'] == MANIFESTS,
            'Exact mixed-direction MIST ER source and manifests are required')
    require(value['scopes'] == [{'dataset': 'MIST', 'marker': 'ER'}]
            and value['historical_evaluation_objects_modified'] is False,
            'Validity hold must not relabel or replace historical scores')
    return value


def evaluation_held(run, evaluation):
    """Use explicit endpoint scope; clean endpoints of pooled runs stay usable."""
    hold = run.get('scientific_hold') or {}
    return bool(hold.get('active') is True and hold.get('code') == CODE
                and hold.get('proof_sha256') == AUDIT_SHA
                and evaluation.get('id') in hold.get('evaluation_ids', [])
                and evaluation.get('dataset') == 'MIST'
                and evaluation.get('marker', run.get('marker')) == 'ER'
                and evaluation.get('manifest_sha256') in MANIFESTS.values())


def effective_rankable(run, evaluation):
    return bool(evaluation.get('rankable') and not evaluation_held(run, evaluation))


def integrate(site, workspace, runs):
    """Return metadata updates only, for the exact archived source lineage."""
    value = load_input()
    for rid, run in runs.items():
        if rid not in value['runs']:
            require(not any(e.get('dataset') == 'MIST' and e.get('marker') == 'ER'
                            and e.get('manifest_sha256') in MANIFESTS.values()
                            for e in run.get('evaluations', [])),
                    'Additional MIST ER endpoint uses the held original manifest; review its validity before publication: ' + rid)
    updates = {}
    for rid, binding in value['runs'].items():
        if rid not in runs:
            continue  # Some source refresh stages have not admitted every record yet.
        original = runs[rid]
        require(all(original.get(k) == binding[k] for k in ('id', 'model', 'datasets', 'marker', 'source_sha256')),
                'MIST ER validity hold cannot attach to another training source: ' + rid)
        require(digest(original.get('evaluations', [])) == binding['original_evaluations_sha256'],
                'Original MIST ER scientific objects changed; a new validity review is required: ' + rid)
        actual = [e['id'] for e in original.get('evaluations', [])
                  if e.get('dataset') == 'MIST' and e.get('marker') == 'ER']
        require(actual == binding['evaluation_ids'], 'MIST ER held endpoint inventory changed')
        for e in original.get('evaluations', []):
            if e['id'] in actual:
                require(e.get('manifest_sha256') in MANIFESTS.values(),
                        'MIST ER hold requires its original frozen manifest')
        run = copy.deepcopy(original)
        run['scientific_hold'] = dict(
            active=True, code=CODE, proof_sha256=AUDIT_SHA, fixture_sha256=INPUT_SHA,
            scopes=copy.deepcopy(value['scopes']), evaluation_ids=actual,
            reason=value['reason'], branch_counts=copy.deepcopy(value['branch_counts']),
            historical_values_retained=True, new_training=False,
            clean_other_dataset_endpoints_remain_eligible=True,
        )
        run['training_data_warning'] = value['reason']
        require(run['evaluations'] == original['evaluations'], 'Validity metadata cannot edit scientific evaluations')
        updates[rid] = run
    held = sum(evaluation_held(run, e) for run in updates.values() for e in run.get('evaluations', []))
    public = {k: copy.deepcopy(value[k]) for k in (
        'code', 'proof_sha256', 'scopes', 'reason', 'branch_counts',
        'cross_marker_identity_counts', 'manifest_sha256', 'primary_sources',
    )}
    public.update(active=True, fixture_sha256=INPUT_SHA, affected_run_records=len(updates),
                  affected_run_ids=sorted(updates),
                  held_evaluation_records=held, historical_evaluation_objects_modified=False,
                  corrected_training_started=False)
    return {'run_updates': updates, 'public_audit': public, 'evaluations': []}


def apply(data, runs):
    result = integrate(None, None, runs)
    runs.update(result['run_updates'])
    data['scientific_holds'] = {CODE: result['public_audit']}
    data['mist_er_scientific_hold'] = copy.deepcopy(result['public_audit'])
    return result['public_audit']


def validate_public_hold(data, runs):
    """Fail if an exact source-bound hold or any held endpoint was dropped."""
    require(set(load_input()['runs']) <= set(runs), 'Previously delivered MIST ER run records must remain visible')
    expected = integrate(None, None, runs)
    require(data.get('scientific_holds', {}).get(CODE) == expected['public_audit'],
            'Reviewed MIST ER validity audit is missing or changed')
    require(data.get('mist_er_scientific_hold') == expected['public_audit'],
            'Public MIST ER validity summary is missing or changed')
    for rid, row in expected['run_updates'].items():
        require(runs[rid].get('scientific_hold') == row['scientific_hold'],
                'Reviewed MIST ER scientific hold is missing: ' + rid)
    return expected['public_audit']
