"""Portable publication of independently qualified HEMIT2 and Finland BBDM.

Only the exact immutable three-run fixture can supply new scores. Original
private text evidence is replayed when present; normal CI needs no checkpoints.
"""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path

IDS = {'hemit_added49_native__m2plgan_seed42', 'hemit_added49_native__pixrestore_seed42',
       'continuation__bbdm_finland_HE_20261125'}
HEMIT_IDS = {rid for rid in IDS if rid.startswith('hemit_added49_native__')}
FIN_ID = 'continuation__bbdm_finland_HE_20261125'
HEMIT_CONFIGS = {
    'hemit_added49_native__m2plgan_seed42': 'bdd55c10ccef4c10f78d46c493743dcb53e96d418338676dfbf359c9d8991e86',
    'hemit_added49_native__pixrestore_seed42': 'f0283eb1313d4d80c7ce871efe4f486575eba69afc13a2361302eafd9997f9fa',
}
INPUT = Path(__file__).parent / 'immutable_publication_inputs/completed_nontraining_finals_20261207.json'
INPUT_SHA = 'e23890b796add57fbbd24ec2a8e4eec0e06c840b2f5745d83601dfddf534a7ab'
QUALIFIER = 'artifacts/evaluation_only_audit_20261207/qualify_completed_nontraining.py'
QUALIFIER_SHA = 'a23916fb645db7dd444f699345ec0d2030153674737e4caf6079f503f234bafb'
PRIVATE_REVIEW = 'artifacts/evaluation_only_audit_20261207/completed_nontraining_independent_review.json'
REVIEW_SHA = '8cf12edef4160d9b6c9a6924b94270e36271ec2fc80fd6443f427cab29a39922'
INPUTS_SHA = '21ae76389d5949a38ada5fecc1f84352dd458c37ad28ff9dfb7179c41f6c491d'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
def require(value, message):
    if not value: raise ValueError(message)


def load_input():
    require(INPUT_SHA is not None and QUALIFIER_SHA is not None and REVIEW_SHA is not None,
            'Completed finals await independent qualification')
    require(INPUT.is_file() and not INPUT.is_symlink() and sha(INPUT) == INPUT_SHA,
            'Exact independently reviewed three-final public fixture required')
    value = json.loads(INPUT.read_text())
    require(value['schema'] == 'reviewed_completed_nontraining_finals_v1'
            and value['public_scores_authorized'] is True and value['qualifier_sha256'] == QUALIFIER_SHA
            and value['independent_review_sha256'] == REVIEW_SHA and value['inputs_manifest_sha256'] == INPUTS_SHA
            and set(value['results']) == IDS and digest(value['results']) == value['qualified_results_sha256'],
            'Independent exact three-result authorization differs')
    for rid, row in value['results'].items():
        require(row['run_id'] == rid and len(row['evaluations']) == 2
                and {e['split'] for e in row['evaluations']} == {'val', 'test'}
                and len({e['id'] for e in row['evaluations']}) == 2, 'Exactly full VAL/TEST required per qualified final')
        dataset = 'finland' if rid == FIN_ID else 'hemit_dataset'
        require(row['dataset'] == dataset and row['updates']['training_complete'] is True
                and row['updates']['evaluation_complete'] is True
                and row['updates']['checkpoint_sha256'] == row['checkpoint_sha256'], 'Qualified final identity differs')
        for e in row['evaluations']:
            n = ({'val': 5979, 'test': 5179} if rid == FIN_ID else {'val': 630, 'test': 945})[e['split']]
            require(e['dataset'] == dataset and e['n'] == n and e['rankable'] is True and e['partial'] is False
                    and e['checkpoint_sha256'] == row['checkpoint_sha256'] and e['source_sha256'] == row['source_sha256']
                    and all(type(v) in (float, int) and math.isfinite(v) for v in e['metrics'].values()),
                    'Qualified full-split scientific object differs')
        require(row['updates']['native_adequacy_verified'] is (rid != FIN_ID),
                'Historical continuation must not claim the modern native gate')
    return value


def reviewed_input(workspace=None):
    value = load_input()
    if workspace is not None:
        root = Path(workspace); path = root / PRIVATE_REVIEW
        if path.exists():
            qualifier = root / QUALIFIER
            require(not path.is_symlink() and sha(path) == REVIEW_SHA and qualifier.is_file()
                    and not qualifier.is_symlink() and sha(qualifier) == QUALIFIER_SHA,
                    'Private independent completed-result proof changed')
            spec = importlib.util.spec_from_file_location('_reviewed_nontraining_qualification', qualifier)
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            results, _ = module.reviewed_results(root)
            require(results == value['results'], 'Private raw qualification and portable scientific objects differ')
    return value


def _identity(run, row):
    require(run.get('id') == row['run_id'] and run.get('model') == row['model']
            and run.get('datasets') == [row['dataset']], 'Only the exact existing method/dataset identity may receive these finals')
    if row['run_id'] in HEMIT_IDS:
        require(run.get('task') == 'he_to_mif' and run.get('marker') == 'DAPI / CD3 / panCK'
                and run.get('source_sha256') == row['source_sha256']
                and run.get('scientific_config_sha256') == HEMIT_CONFIGS[row['run_id']],
                'Exact existing numerical HEMIT source and scientific recipe required')
    else:
        require(run.get('parent_run') == 'balance__bbdm_finland_HE' and run.get('source_sha256') == row['source_sha256'],
                'Original Finland source and parent lineage must remain explicit')


def validate_public_final(run, public_audit=None):
    """Strict default guard for old producers and the public-data validator."""
    value = load_input(); rid = run.get('id')
    require(rid in IDS, 'No foreign final may bypass the status-only producer')
    row = value['results'][rid]; _identity(run, row)
    require(run.get('evaluations') == row['evaluations'], 'Whole qualified scientific objects must remain unchanged')
    for key in ('checkpoint_sha256', 'training_complete', 'evaluation_complete', 'native_adequacy_verified',
                'last_step', 'max_steps', 'training_hours', 'gpu_hours', 'time_definition'):
        require(run.get(key) == row['updates'][key], 'Qualified final projection differs: ' + key)
    require(run.get('completed_nontraining_final_review_sha256') == REVIEW_SHA
            and run.get('completed_nontraining_public_input_sha256') == INPUT_SHA,
            'Qualified final requires exact independent public bindings')
    if public_audit is not None:
        require(public_audit.get('public_input_sha256') == INPUT_SHA and public_audit.get('independent_review_sha256') == REVIEW_SHA
                and set(public_audit.get('qualified_run_ids', [])) == IDS,
                'Public completed-result audit differs')
    return True


def integrate(workspace, runs, source=None):
    value = reviewed_input(workspace)
    result = dict(run_updates={}, evaluations=[], pending=[], sources=[], policy={})
    for rid, row in value['results'].items():
        require(rid in runs, 'Completed final must already be registered')
        current = runs[rid]; _identity(current, row)
        require(not current.get('evaluations') or current['evaluations'] == row['evaluations'],
                'Previously published entire selected-checkpoint scientific objects changed')
        update = copy.deepcopy(row['updates'])
        update['curve_counts'] = {key: len(points) for key, points in update['curves'].items()}
        update['sources'] = copy.deepcopy(current.get('sources', []))
        evidence = dict(file='benchmark-site/tools/immutable_publication_inputs/' + INPUT.name, sha256=INPUT_SHA,
            label='Independently qualified complete HEMIT numerical finals and newer Finland BBDM checkpoint')
        if evidence not in update['sources']: update['sources'].append(evidence)
        update.update(completed_nontraining_final_review_sha256=REVIEW_SHA,
                      completed_nontraining_public_input_sha256=INPUT_SHA)
        result['run_updates'][rid] = update
        for evaluation in row['evaluations']:
            result['evaluations'].append(dict(run_id=rid, evaluation=copy.deepcopy(evaluation),
                                              new_evaluation=not current.get('evaluations')))
    result['policy'] = dict(schema='completed_nontraining_final_publication_v1', public_input_sha256=INPUT_SHA,
        qualifier_sha256=QUALIFIER_SHA, independent_review_sha256=REVIEW_SHA, inputs_manifest_sha256=INPUTS_SHA,
        qualified_run_ids=sorted(IDS), qualified_models=3, ranked_evaluations=6,
        selected_checkpoint_sha256={rid: row['checkpoint_sha256'] for rid, row in value['results'].items()},
        modern_four_rank_native_gate_models=2, historical_four_rank_continuation_models=1,
        no_new_inference=True, parent_scientific_results_preserved=True)
    return result


def admitted_policy(policy, qualification):
    load_input()
    require(set(qualification['run_updates']) == IDS, 'Only the independently qualified three owners may be admitted')
    out = copy.deepcopy(policy)
    require(IDS <= set(out['eligible_run_ids']) and not IDS & set(out.get('excluded_runs', {})),
            'Qualified final collector cannot create paper eligibility or override exclusions')
    out['status_only_run_ids'] = [rid for rid in out.get('status_only_run_ids', []) if rid not in IDS]
    out['completed_nontraining_qualified_run_ids'] = sorted(IDS)
    return out
