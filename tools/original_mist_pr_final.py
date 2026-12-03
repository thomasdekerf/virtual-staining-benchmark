"""One reviewed original M2PL MIST/PR result; no qualification on import."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

RID = 'architecture__m2plgan_MIST_PR_20261129'
SOURCE = '16670497c605f09627369e45b50188ecd04951f9cb5f3fc2fa67ce611056c56d'
QUALIFIER_SHA = '0cd1e249b334f29463270fed8fc6400f1630177fa883ae11c4559657a195b3ca'
REVIEW_SHA = '0759a87ea853fe2382b3d7eb69dbd77de5f8cbbaef2091b180a12a2f21eded30'
PACKAGE = 'artifacts/breast_expansion_20261203/current_completion'


def load_reviewed(workspace, review_path):
    workspace = Path(workspace)
    path = workspace / PACKAGE / 'qualify_mist_pr.py'
    review_path = Path(review_path)
    for file, digest in [(path, QUALIFIER_SHA), (review_path, REVIEW_SHA)]:
        if file.is_symlink() or not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError('Exact independently reviewed original MIST/PR qualification required')
    spec = importlib.util.spec_from_file_location('reviewed_original_mist_pr_qualifier', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    review = json.loads(review_path.read_text())
    if review.get('passed') is not True or review.get('public_run_id') != RID or review.get('source_sha256') != SOURCE:
        raise ValueError('Only the original source1667 MIST/PR final is authorized')
    return module, review


def integrate(run, policy, workspace, review_path):
    module, review = load_reviewed(workspace, review_path)
    result = module.import_run(run, review, workspace)
    result['native_gate_evidence'] = gate_projection(module, workspace)
    result['time_definition'] = ('Recorded training wall time from the original run; final evaluation excluded. '
                               'GPU hours equal this wall time multiplied by four.')
    return result, module.admit_policy(policy, review, workspace)


def gate_projection(module, workspace):
    """Project the actual already-qualified gate into the website schema."""
    profile = module.profile()
    capture = profile['actual_raw_capture']
    raw = (Path(workspace) / capture['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != capture['sha256']:
        raise ValueError('Exact qualified raw capture required for native gate projection')
    row = json.loads(raw)['files']['gate/smoke_receipt.json']
    digest = hashlib.sha256(row['text'].encode()).hexdigest()
    if digest != row['sha256'] or digest != profile['files']['gate/smoke_receipt.json']['sha256']:
        raise ValueError('Exact qualified native gate bytes required')
    gate = json.loads(row['text'])
    if (gate['source_sha256'] != SOURCE or type(gate['world_size']) is not int or gate['world_size'] != 4
            or gate['passed'] is not True or gate['resume'] is not True or gate['full_width'] is not True
            or gate['actual_model_tensor_update'] is not True or gate['positive_learning_rate'] is not True
            or gate['first_leg_model_tensor_sha256'] == gate['resumed_model_tensor_sha256']):
        raise ValueError('Actual native four-rank learned positive-LR resume gate required')
    return dict(world_size=gate['world_size'], actual_tensor_update=gate['actual_model_tensor_update'],
                positive_learning_rate=gate['positive_learning_rate'], sha256=digest, source_sha256=SOURCE,
                file=capture['path'], record='files.gate/smoke_receipt.json')


def status_view(runs, workspace, review_path):
    """Let the frozen execution adapter revisit exactly one qualified record.

    Its status input cannot contain scored rows. First verify the complete
    previously published scientific objects against the immutable raw evidence,
    then omit those objects only in a copied input view. The final strict hook
    restores both objects before any public write or preservation check.
    """
    run = runs.get(RID)
    if run is None or not any(e.get('rankable') for e in run.get('evaluations', [])):
        return runs
    module, review = load_reviewed(workspace, review_path)
    verified = module.import_run(run, review, workspace)
    verified_rows = [e for e in verified['evaluations'] if e.get('rankable')]
    existing_rows = [e for e in run['evaluations'] if e.get('rankable')]
    expected = {e['id']: e for e in verified_rows}
    existing = {e['id']: e for e in existing_rows}
    if (len(verified_rows) != 2 or len(existing_rows) != 2 or len(expected) != 2 or len(existing) != 2
            or any(e.get('rankable') is not True or e.get('partial') is not False or type(e.get('n')) is not int for e in existing_rows)
            or {e['split']: e['n'] for e in expected.values()} != {'val': 704, 'test': 700}
            or existing != expected):
        raise ValueError('Only the two exactly requalified original MIST/PR results may enter the status view')
    result = dict(runs)
    result[RID] = copy.deepcopy(run)
    result[RID]['evaluations'] = [e for e in result[RID]['evaluations'] if not e.get('rankable')]
    return result
